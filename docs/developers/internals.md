# Implementation notes

How some features work inside, for people changing them. The user-facing pages describe what they do,
and [Architecture — Shared core versus backend specializations](architecture.md#shared-core-versus-backend-specializations)
gives the algorithm-by-backend specialization coverage table.

## Per-robot parameters

See [Per-robot parameters](../guides/parameters.md) for the API.

The batched algorithms read inertias through one stride, `robot * stride + body`: zero while all robots
share the model's values, and the number of bodies after an upload. They read the ten numbers of a
`CompactInertia` and rebuild the inertia or its 6x6 matrix where it is used, which costs far less than
reading 392 bytes per body from memory. There is one exception: CUDA's plain ABA has a second kernel
that reads the model's precomputed arrays while no inertias are uploaded, because the compact read makes
it about 10% slower in `double` at large batches, for a reason we have not found.

A batch without uploads allocates nothing. Uploads and storage are robot-major, one robot's bodies being
contiguous (`inertias[robot * num_bodies + body]`). A tree-layout workspace or batch of a
mimic model reads the arrays of its owner, since it has the same bodies. Tail lanes of the last SIMD pack
keep the model's values, so they never look singular.

The SIMD dynamics algorithms run a pack's transforms and its recursion in one job, on one block of scratch
per worker thread. A pack's scratch is then still in cache when it is read back, batches do not go through
memory, and the thread pool wakes once per call. The kinematics queries keep their per-robot state,
and dynamics leaves none to query: it invalidates the workspace's body state, as it always has.

Those jobs also keep the pack's input and output coordinates in a small block per worker
(`detail::PackBlock`), and the recursion reads and updates that block. Loading a pack gathers its robots'
blocks of the caller's robot-major arrays into the lanes (a register transpose), and storing scatters them
back, so the reverse passes, which update their outputs many times, only ever touch the block; large
outputs (dense matrices, Jacobians) go through a per-worker tile with the same transposing flush.

Frame kinematics (`frame_kinematics`, `_jvp`, `_vjp`) reuse the same recursions. Their velocity and acceleration parts are
RNEA's JVP forward passes and VJP reverse passes, seeded at the frames instead of from the force recursion. A pose's
tangent is the frame's local twist, which follows the velocity recursion with `v = dq` and no dependence on `q`, and its
adjoint is one reduction from the frames to the root. `center_of_mass_vjp` is the torques of a uniform acceleration at
the root, since each body's mass sees that through its own Jacobian. None of them needs a dense Jacobian.
`frame_jacobian_jvp`, `body_jacobian_jvp`, `center_of_mass_jacobian_jvp` and their `_vjp` counterparts differentiate the Jacobians themselves without a second-order
tensor: a frame's or a body's in one walk along its chain, and `J_com(q)` in one pass from the root and one back.

`nonlinear_effects`, `generalized_gravity`, the energies and the Coriolis and centroidal products go through one entry point,
`algorithm_core::run_dynamics_product`, selected by the `DynamicsProduct` enumeration, so each backend has one pass per
array layout rather than one per algorithm. They read their velocity fields as pointers, since a product may need
several at once, and borrow `articulated_bias` next to the JVP or VJP arrays. Each CUDA product is its own kernel
instantiation with its own occupancy cache. `coriolis_matrix` runs on the world-frame scratch of `rnea_derivatives`, and
`centroidal_map_columns` on `articulated_inertia` and `crba_composite_inertia`, which holds the nine numbers of an inertia's
rate. `centroidal_dynamics_derivatives` uses the same arrays, plus RNEA's, in one forward and one backward pass. The dense
derivatives of `C`, `A_G` and `dA_G` (`algorithm_core::dense_jvp` and `dense_vjp`) share `coriolis_matrix`'s forward pass
(`dense_world_forward`) and its world-frame scratch, which also holds the tangents of each body's inertia and `B` for the
JVPs; the VJPs keep their adjoints in the composites' slots. A mimic model runs them on its tree layout, with the
cotangents lifted and the results projected. The derivations are in [articulus_implementation.pdf](../articulus_implementation.pdf).

A workspace built with an `ExternalThreadTeam` runs these jobs on someone else's threads and starts none of its own.
The team's `parallel` has the signature of OpenMP's `GOMP_parallel`, which is how `articulus.torch` shares PyTorch's
threads instead of competing with them. The whole team is asked for even when the batch has fewer packs than threads,
because OpenMP destroys the threads of a team that shrinks and the framework's next parallel region would have to
start them again; threads beyond the workspace's count take no job, since they have no scratch.

## Multi-regime CUDA scheduling

See [CUDA — Launch configuration](../guides/cuda.md#launch-configuration) for the user-facing
controls (`LaunchConfig::regime` and `ARTICULUS_CUDA_REGIME`) and [Architecture](architecture.md#rationale-behind-each-specialization)
for the high-level design.

- **Single-source `Exec` abstraction.** Every multi-regime algorithm in
  `include/articulus/algorithm/detail/core/` is parameterized on `class Exec = SerialExec`
  (`include/articulus/algorithm/detail/exec.hpp`). The shared concept provides `is_serial`,
  `is_leader`, `sync`, `any_true`, `par_for`, `dag_fwd`, `dag_fwd_from_level1`, `dag_bwd_levels`,
  `dag_bwd_colored`, and `dag_bwd_checked`. `SerialExec` compiles down to plain loops with
  `is_serial = true`. On CUDA, `WarpExec` (32 lanes per robot, 1–4 robots per block) and
  `BlockExec` (64 or 128 threads per robot) in `src/cuda/detail/exec_policy.hpp` additionally
  expose parallel-only helpers (`for_each_level_fwd`/`bwd`, `stride`, `env_index`,
  `robot_in_block`, `robots_per_block`) used only under `if constexpr (!Exec::is_serial)`.
- **Precomputed tree schedule (`TreeScheduleView`).** `DeviceModel` builds a static
  `TreeSchedule` once at upload time (`include/articulus/algorithm/detail/tree_schedule.hpp`):
  BFS depth levels (`level_offsets`, `level_nodes`) for forward sweeps, conflict-free child
  color groups (`bwd_color_offsets`, `bwd_color_nodes`) so sibling writes to `parent` never race
  in backward reductions, and flat `(body, ancestor)` worklists for CRBA / `Minv`. Within each
  level, `level_nodes` is emitted in color order so color 0 is an exact prefix of the level —
  each lane runs `level_fn` and color-0 `scatter_fn` on the exact same bodies without needing an
  extra barrier between the two loops.
  Crucially, `TreeScheduleView` is **not** embedded in `ModelView<T>` (which is copied by value
  on every host/SIMD call and into CUDA `CONSTANT[0]` on every kernel); instead it is passed as
  an 8-byte device pointer `BatchWorkspaceView::tree_schedule`. Inside `exec_policy.hpp`, each
  sweep hoists only the 3 schedule fields it needs (`num_levels`, `offsets`, `nodes`) into local
  `const` registers so NVCC neither reloads them across writes nor copies the full struct.
- **Host lambda early-inlining (`ARTICULUS_HOST_LAMBDA_INLINE`).** On GCC, `always_inline` on
  `SerialExec::par_for` / `dag_fwd` does not force early-inlining of the passed lambda's
  `operator()(int)`. Annotating `Exec` lambdas with `ARTICULUS_HOST_LAMBDA_INLINE`
  (`__attribute__((always_inline))` on GCC/Clang, empty under `__CUDACC__`, defined in
  `include/articulus/config.hpp`) recovers exact serial codegen on CPU and SIMD without
  duplicating loops under `if constexpr (Exec::is_serial)`.
- **When `if constexpr (Exec::is_serial)` is justified.** Only branch on `Exec::is_serial` when
  the serial and parallel algorithms have a genuine data-structure or cache-locality difference:
  for example, fusing `write_body` + `accumulate_parent` in `coriolis_matrix` /
  `rnea_derivatives_backward` / `joint_torque_regressor_core` keeps `inertia6`/`coriolis6` hot
  in CPU/SIMD L1d (~9–14% faster on `talos`/`g1` SIMD `RNEA-deriv`), whereas GPU must split
  them (`dag_bwd_colored` then `par_for`) so all `njoints` matrix writes run in parallel.
- **Hardware- and topology-driven regime selection and contact rules.** Instead of a
  hand-tuned per-operator lookup table, `detail::select_regime`
  (`src/cuda/detail/exec_policy.hpp`) computes the cooperative-to-thread crossover multiplier
  `mult` via `detail::adaptive_regime_multiplier` from three algorithmic work classes
  (`WorkClass`: `tree_sweep`, `parallel_sweep`, `dense_matrix`) and cached hardware/topology
  properties:
  1. *Cached kernel attributes (`KernelExecAttrs`):* queried once per `(device, kernel)` via
     `cudaFuncGetAttributes` and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — measuring
     each cooperative and `ThreadPerItem` kernel's active warps per SM, static shared memory,
     and local-memory stack spills (`localSizeBytes`, which automatically captures heavy
     floating-base `HasMultiDof` register/stack pressure without any manual flag).
  2. *Kinematic tree width:* `tree_width = count / tree_num_levels` (using the single integer
     `ModelView::tree_num_levels` populated from `TreeSchedule::num_levels`), separating
     serial chains (`tree_width ≈ 1`) from wide branched trees (`tree_width ≈ 2.8–3.8`).
  3. *Device FP64 ratio:* `DeviceExecInfo` queries
     `cudaDevAttrSingleToDoublePrecisionPerfRatio` so datacenter GPUs (ratio `<= 4`, e.g.
     A100/H100) keep the wider `float32` cooperative range in `float64`, while consumer GPUs
     (ratio `>= 16`) switch `float64` to `ThreadPerItem` earlier.
  `detail::effective_block_threads` picks `64` or `128` threads for `BlockPerItem` from
  `WorkClass` and `count` (`count > 32` for `dense_matrix`, `count > 64` otherwise) unless
  overridden. `detail::select_regime` honors per-`Batch` `LaunchConfig` (`regime`,
  `cooperative_batch_limit`, `cooperative_block_threads`) first, then the process-wide atomic
  `default_regime_config()` (exposed via `articulus::cuda::set_default_regime_config`,
  `articulus.cuda.set_regime_config`, `articulus.torch.set_cuda_regime`, and
  `articulus.jax.set_cuda_regime`), then `ARTICULUS_CUDA_REGIME`, with `block_scratch = false`
  opting out of cooperative regimes. In automatic mode, `detail::prefer_warp_cooperative` chooses
  between `WarpPerItem` and `BlockPerItem` purely from measured hardware occupancy
  (`active_warps_per_sm`, `max_smem_per_sm`, `max_blocks_per_sm`, `smem_per_robot`), `WorkClass`,
  and tree dimensions (`num_bodies`, `tree_num_levels`)—optimizing single-robot latency for
  `batch_size <= 2 * sm_count` and SM robot throughput (`warp_robots_per_sm >= block_robots_per_sm * speedup_1r`)
  once throughput-bound—and dispatches that cooperative regime while
  `batch_size < batch_limit` (`sm_count * mult` by default) and
  `smem_per_robot + static_smem <= max_smem_per_block`, falling back to `ThreadPerItem` otherwise. Per-device
  attributes use `std::once_flag` and kernel attributes / dynamic shared-memory limits
  (`cudaFuncSetAttribute`) are cached per `(device, kernel)`. When contacts are attached
  (`has_contacts`), RNEA/ABA and their JVP/VJP cap `mult <= 24` (leader-only contact hooks over
  global memory), while RNEA/ABA derivatives force `ThreadPerItem`. RNEA also supports multi-regime
  execution for mimic models (with leader-only `project_mimic_torques`), while other mimic kernels
  stay on `ThreadPerItem`.

## Mimic joints on the backends

See [Mimic joints](../concepts/mimic.md) for the algorithms.

Every algorithm supports mimic joints on the scalar CPU, SIMD, and CUDA
backends, with the same public layout (mimic joints add no coordinates):

- The kinematics, Jacobian, RNEA, ABA, and Minv code is shared: the mimic branches sit in
  the backend contexts (`KinematicsContext`, `DynamicsContext`, `JacobianContext`) and the
  cluster algorithms in `core/aba_mimic.hpp` and `core/inverse_mass_matrix_mimic.hpp` reach
  the cluster tables and per-robot scratch through a small accessor interface
  (`mimic_view()`, `mimic_ub()`, ...). SIMD keeps the scratch per worker slot in
  `Workspace::mimic_storage()`; CUDA keeps one contiguous region per environment
  (`Batch::ensure_mimic_cluster_storage()`), with the cluster tables replicated in
  `DeviceModel`. A failing pivot is recorded per lane (SIMD) or poisons the robot (CUDA),
  like the other ABA checks.
- CRBA and the derivatives run the plain algorithm on the *tree layout* and project the
  dense result onto the independent coordinates. `Model::independent_copy()` builds that
  layout as an ordinary model, so the SIMD workspace and the CUDA batch each own a nested
  workspace / batch for it (`Workspace::tree_workspace()`, `Batch::mimic_tree_batch()`); the
  public state is expanded into it and the result projected back with one thread per
  environment.
- The scalar and SIMD backends select the mimic branches at compile time (`HasMimic`), so a
  model without mimic joints runs code that never tests for them. CUDA does the same,
  uniformly across algorithm families: the ABA, Minv, RNEA, forward-kinematics/velocities/
  accelerations, Jacobian, center-of-mass, and Jacobian-time-derivative kernels each
  runtime-select between two compiled `HasMimic` instantiations (`model.nmimic > 0` chooses
  the kernel/instantiation once per launch, uniform across a warp), so a mimic-free model
  never pays the per-body mimic check. CRBA is the one exception by design (see above): it
  always runs the plain algorithm on the tree layout regardless of `nmimic`, since that is a
  different mechanism entirely, not a `HasMimic`-templated kernel.

## Layout of the Python bindings

See [Python bindings](../guides/python.md) for the conventions.

`python/src/` holds the nanobind sources of three extension modules. `_core` is defined in `module.cpp` (the enums and
settings types) and built from `common.hpp` (the model wrapper, array helpers and `out=` handling), `model.cpp`
(joints, inertia, `Model`, `Workspace`), `urdf.cpp` (URDF/MJCF loaders), `scalar.cpp` (the scalar algorithms, instantiated for both
precisions by one template), `simd.cpp` (`articulus.batch`), `manifold.cpp` (`articulus.manifold`, the model-free
SE(3) pose algebra behind `articulus.torch`), and `jax_ffi_cpu*.cpp` (CPU XLA FFI capsules for `articulus.jax`). The optional `_cuda` extension is defined in `cuda_batch.cpp` (the
`DeviceModel` and `Batch` types, including `regime`) and built from `cuda_common.hpp` (the shared CUDA array and launch helpers),
`cuda_dynamics.cpp`, `cuda_contacts.cpp`, `cuda_kinematics.cpp` (kinematics and configuration operations),
`cuda_manifold.cpp`, and `jax_ffi_cuda*.cpp` (CUDA XLA FFI capsules for `articulus.jax`). `viz.cpp` is the optional viewer module `_viz`. To expose a new algorithm, add it to
`bind_precision<T>` in `scalar.cpp` (and `bind_batch_precision<T>` in `simd.cpp`, to the
`bind_cuda_*_precision<T>` of the matching `cuda_*.cpp` when the algorithm has a CUDA backend, and to the PyTorch/JAX wrappers under `python/articulus/{torch,jax}/` and `jax_ffi_*.cpp` where applicable), then add a test that
checks an identity or a finite difference in `python/tests`. Type stubs are generated recursively at build time via
`nanobind_add_stub` into the `_core/` stub package (`_core/__init__.pyi`, `_core/batch.pyi`,
`_core/manifold.pyi`), plus `_viz.pyi` and `_cuda.pyi` when those extensions are built.
