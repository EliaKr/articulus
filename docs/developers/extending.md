# Extending Articulus

## Adding a new joint

A new joint is a model-level feature, not only a new `struct`. Use this order.

### Step 1: define the mathematical contract

Write down:

* configuration dimension and flat layout;
* tangent/velocity dimension and flat layout;
* pose $\boldsymbol{X}_J(\boldsymbol{q})$;
* motion $\boldsymbol{\mathcal{S}}(\boldsymbol{q})\,\boldsymbol{v}$ or constant subspace columns;
* neutral/identity representation;
* integration convention $\boldsymbol{q}\,\exp(\boldsymbol{v}\,dt)$ for group joints;
* difference convention $\log(\boldsymbol{q}_{\mathrm{from}}^{-1}\boldsymbol{q}_{\mathrm{to}})$;
* validity rules and any branch cuts; and
* whether joint limits are Euclidean metadata or manifold-aware.

Do this before coding. Most difficult bugs in a new joint are convention bugs,
not arithmetic bugs.

### Step 2: implement the joint value type

Add the joint to `model/joint.hpp` with the same host/device annotations as the
other built-ins. Implement `nq`, `nv`, `pose`, `motion`,
`motion_subspace`, `integrate`, `difference`, `neutral_configuration`, and
`cast<U>()`. Keep the methods small and allocation-free.

If the joint has a multi-coordinate configuration, make the flat array layout
explicit in a Doxygen comment directly above the type. If it has a branch cut,
document the representative returned by `difference` and validity checks.

### Step 3: add it to the variant and visitors

Add the type to `JointVariant<T>`. Check every visitor in the same file. Most
visitors are generic, but random configuration and validity logic use
`if constexpr` for manifold-specific behavior. Update those branches and the
joint table in [State layout](../concepts/frames.md#one-robot) and this guide.

### Step 4: add model and backend tests

At minimum test:

* model insertion and `q_index`/`v_index` offsets;
* neutral, zero, integration, difference, and round trips;
* pose and subspace against hand-computed values;
* scalar versus SIMD and CUDA (when available);
* finite-difference derivatives if the joint participates in derivatives; and
* invalid configurations and limits.

Use the existing model comparison and manifold tests as templates. A joint is
not complete when scalar FK works; it is complete when every backend sees the
same layout and mathematical convention.

### Step 5: optimize only after the generic path is correct

Only add an `AxisKind`-style specialization when the structure is exact and
the test suite compares it with the generic path. Record the arithmetic reason
for the specialization in a code comment. Never make the fast path a second
mathematical convention.

## Adding a new scalar algorithm

Use this pattern for a new algorithm that should share all backends.

1. Put the equation-level recursion in a new or existing
   `include/articulus/algorithm/detail/core/*.hpp` file. Make it a template
   over the smallest context interface it needs and accept a trailing
   `class Exec = SerialExec` (`const Exec& exec = {}`) from
   `include/articulus/algorithm/detail/exec.hpp`. Express body loops through
   `exec.par_for`, `exec.dag_fwd`, and `exec.dag_bwd_colored` with
   `ARTICULUS_HOST_LAMBDA_INLINE` on each lambda so GCC early-inlines the
   `SerialExec` path with zero host/SIMD overhead while CUDA can instantiate
   the exact same recursion under `WarpExec` and `BlockExec`. Only branch on
   `if constexpr (Exec::is_serial)` when there is a genuine algorithmic or
   cache-locality difference (see
   [Multi-regime CUDA scheduling](internals.md#multi-regime-cuda-scheduling)).
2. Add the required storage to `Workspace<T>` only if it is reusable scratch
   and cannot be derived cheaply. If the scratch is expensive and optional,
   follow `DerivativeWorkspace<T>` or the SIMD lazy-storage pattern.
3. Extend the context with accessors/pointers. Keep pointer ownership in the
   backend workspace; the context should be a short-lived view.
4. Add a public wrapper in `include/articulus/algorithm/`. The owning `Model`
   overload performs model-identity and buffer checks when validation is on;
   the `ModelView` overload remains usable by host/device-compatible adapters.
5. Define cache invalidation and validity flags. Any algorithm consuming a
   changed `q`, `v`, or `a` must invalidate dependent workspace state before
   writing.
6. Add scalar tests, allocation tests, and a numerical reference test. If the
   result is exposed by SIMD/CUDA, add backend-equivalence tests before
   optimizing.
7. Add a short user-facing section to the relevant page under `docs/guides/` (and
   `docs/differentiation/` or `docs/tutorials/` where applicable) and a deeper
   derivation or tradeoff section in the guides.

The public wrapper should have the shape `model, workspace, inputs, outputs`.
Do not hide workspace ownership in a temporary object: that makes allocation
and cache reuse invisible to callers.

## Adding SIMD support

SIMD is a batch of independent robots, not a vectorized single robot. The
model topology is shared; state varies by environment. `simd::Workspace<T,
Width>` packs the scalar fields and runs jobs over groups of `Width` robots.

For a new algorithm:

1. make the core recursion operate on the context's `value_type`, which may be
   `Pack<T, Width>`;
2. add packed storage and accessors to the SIMD workspace/context;
3. provide workspace, owning `Batch`, and non-owning `BatchView` overloads when
   the algorithm has a natural batch result;
4. read and write the caller's arrays robot-major, through the pack's block;
5. document whether an output is written into the batch or downloaded into a
   host vector, including the exact stride; and
6. test widths explicitly as well as `native_width_v<T>` where practical.

The SIMD workspace can use a thread pool over packed robot groups. The body
recursion remains inside each job because tree dependencies are sequential;
parallelizing bodies without a level schedule would be incorrect and would
usually destroy locality. A workspace is not safe for overlapping operations.

Avoid putting scalar-only standard-library operations into core code. Use the
math wrappers in `math/detail/functions.hpp`, which select scalar, SIMD, or
device-compatible operations. If a transcendental is missing from the packed
backend, add it to the private bridge or provide a documented fallback.

## Adding CUDA support

CUDA uses a host `Model<T>` copied into a `cuda::DeviceModel<T>`. The device
model owns device copies of all static arrays required by the core, including
precomputed ancestor/subtree lists. `cuda::Batch<T>` owns device state and
workspace, or uses caller-owned arrays bound to it (`Batch::bind`); operations are
asynchronous with respect to the supplied `cudaStream_t` unless the caller
synchronizes. A new CUDA algorithm reads and writes the batch's arrays only through
its accessors (`q_data()`, `mass_matrix_device()`, ...), never a cached copy of a
pointer, so that a bound array is honored; a new output the Python layer should be
able to write in place gets a `cuda::BatchArray` entry.

For a new CUDA algorithm:

1. add only the thin public declaration/wrapper in `algorithm/cuda/*.hpp`;
2. add the implementation and explicit `float`/`double` instantiations in
   `src/cuda/*.cu`;
3. ensure the device context has every pointer it needs and no host-only type;
4. reuse the core recursion instead of copying equations into the `.cu` file;
   for tree/matrix algorithms that benefit from intra-robot parallelism at
   small/medium batch sizes, instantiate a `template <class T, class Exec>`
   cooperative kernel carving per-robot shared memory and dispatch via
   `detail::select_regime` (`WarpExec` / `BlockExec`, falling back to the
   `ThreadPerItem` kernel for large batches or mimic models). Pure `O(nv)`
   elementwise operations (like configuration-manifold ops) can stay
   `ThreadPerItem`-only while still accepting `Exec = SerialExec` in their
   `algorithm_core` signature for API consistency;
5. define where results live and add download/device-pointer accessors to the
   batch API; and
6. check stream ordering, launch configuration, zero-size models, failure
   propagation, and all three CUDA regimes (`ARTICULUS_CUDA_REGIME={auto,thread,warp,block}`).

Do not call host allocation, exceptions, iostreams, or non-device math from a
device path. Host wrappers may throw after checking CUDA status, but kernels
must leave an unambiguous result for the wrapper to report.

CUDA batch dimensions follow the same state layout as SIMD. This is a feature:
an application can choose a backend without rewriting its model or coordinate
packing code.

## Supporting mimic joints in a new algorithm

Mimic bodies stay in the topological body list (`parent[child] < child`) and in
kinematics, but own no public `q`/`v`/`tau` coordinates (`q_index == v_index == -1`).
When adding an algorithm:

* **Never assume every body owns coordinates:** test `is_mimic` and read implied
  positions/rates from the source joint (`mimic_position` / `mimic_rate`).
* **Dispatch with `HasMimic`:** contexts default to `HasMimic = false` and public
  wrappers dispatch once on `model.nmimic > 0`, so mimic-free models pay zero
  overhead. Either fuse mimic handling into the recursion (like kinematics, RNEA,
  Jacobians, and cluster ABA/$\boldsymbol{M}^{-1}$) or run on `Model::independent_copy()`
  and project back with $\boldsymbol{G}$ (like CRBA and dense derivatives).
* **Test parity:** compare against `independent_copy()` in `tests/core/mimic_tests.cpp`
  and add a `mimic<...>` case in the algorithm's SIMD and CUDA test suites using the
  shared fixtures (`tests/support/simd_mimic_model.hpp`, `tests/support/cuda_mimic_batch.hpp`).

## Adding Python, PyTorch, and JAX bindings

The nanobind bindings in `python/src/` wrap the public scalar, SIMD, and CUDA C++ APIs
(never `algorithm/detail/core`) and add no new mathematics:

* **Core & SIMD (`articulus._core`):** normalizes NumPy dtype/layout and calls the C++
  API directly, reading robot-major `(batch, dims)` arrays in place and returning views
  of output buffers. Core bindings intentionally omit per-call shape/index validation so
  the fast path stays fast (the optional viewer binding `_viz` may validate at its API
  boundary).
* **CUDA (`articulus._cuda`):** built as a separate extension so base installs never
  require CUDA. It shares `Model` with `_core` via nanobind's type registry and links
  `articulus_cuda` directly; any private C++ types registered in `_core` and `_cuda`
  must have distinct names.
* **PyTorch (`articulus.torch`):** operates on `(batch, dims)` tensors in place—directly
  on CPU memory, and via `Batch.bind` (`cuda::BatchArray`) on CUDA.
* **JAX (`articulus.jax`):** exposes XLA FFI capsules (`python/src/jax_ffi_{cpu,cuda}_*.cpp`)
  with custom JVP/VJP rules that reuse saved forward state when available.
* **Tests:** expose every new C++ algorithm in Python (and PyTorch/JAX where applicable)
  together with a `pytest` identity or finite-difference check in the same change. See
  [Python bindings](../guides/python.md), [PyTorch](../guides/pytorch.md), and
  [JAX](../guides/jax.md).
