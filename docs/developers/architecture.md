# Architecture

The data flow is deliberately narrow:

```text
                     build once
    URDF / MJCF / application -----------> Model<T>
                                             |
                         +-------------------+-------------------+
                         |                   |                   |
                   Workspace<T>       simd::Batch<T>       cuda::DeviceModel<T>
                   one robot          host state +         static model on device
                         |             packed workspace             |
                         |                   |               cuda::Batch<T>
                         +-------------------+-------------------+
                                             |
                              algorithm/detail/core recursion
                                             |
                   poses / motions / forces / Jacobians / matrices
```

There are four important boundaries.

## Static model versus dynamic state

`Model<T>` is immutable by convention after construction. It owns:

* the body tree and parent indices;
* one `JointModelView<T>` per body;
* `Xtree`, the fixed transform at the joint's zero configuration;
* physical spatial inertias;
* `q_index` and `v_index` offsets;
* joint metadata, limits, and gravity;
* fixed frames attached to bodies; and
* precomputed data such as motion subspaces, subspace classifications,
  ancestor-coordinate lists, and ABA tolerances.

`Workspace<T>` is mutable and belongs to exactly one `Model<T>`. It owns all
ordinary per-evaluation scratch: transforms, body state, frame state,
Jacobian columns, articulated-body quantities, CRBA storage, inverse-mass
storage, and derivative support. Constructing it with another model is a
programming error; validation builds detect that when runtime validation is
enabled.

The separation is important for both correctness and speed. A model can be
shared by several workspaces, but a workspace must not be used concurrently by
two evaluations. If concurrent scalar evaluations are needed, make one
workspace per concurrent evaluation.

## One model view, several execution contexts

`ModelView<T>` is a non-owning, trivially copyable collection of pointers and
dimensions. It is the representation consumed by the shared core and is also
what can be copied into a CUDA `DeviceModel<T>`. It must not outlive the owning
model or any of the model's vectors.

The core algorithms are templates over small context interfaces:

| Context | Main responsibility |
| --- | --- |
| `KinematicsContext` | `Xup`, body poses, and registered frame poses |
| `DynamicsContext` | body motion, force, articulated-body, and output access |
| `JacobianContext` | joint subspace columns and target Jacobian assembly |
| `JacobianDerivativeContext` | the above plus cached body velocities (Jacobian time derivatives) |
| `CenterOfMassContext` | link masses, cached accelerations, subtree mass/moment scratch (center of mass) |
| `ConfigurationContext` | joint-wise manifold operations and layouts |

The context is intentionally more primitive than the public API. It supplies
indexed values and storage; it does not decide whether a launch is a CUDA
kernel, a packed SIMD job, or a scalar loop. That keeps equations such as
$$
{}^{i}\!\boldsymbol{\mathcal{A}}_i = {}^{i}\!\boldsymbol{X}_{p(i)}\,{}^{p(i)}\!\boldsymbol{\mathcal{A}}_{p(i)}
  + \boldsymbol{\mathcal{S}}_i(d\boldsymbol{q}_i/dt) + \boldsymbol{c}_i.
$$
in one place.

The scalar adapter uses ordinary `T` values. The SIMD adapter uses
`Pack<T, Width>` values, so one core invocation evaluates `Width` independent
robots in lockstep. The CUDA adapter addresses one environment in device
arrays and runs the same recursion inside a kernel. The backend entry points
are responsible for copying state, selecting work, checking launch choices,
and marking caches valid.

In implementation-facing names, `Xup[i]` is simply the workspace slot for the
mathematical local transform ${}^{i}\!\boldsymbol{X}_{p(i)}$; it is not a separate frame
convention.

## Host API versus optional dependencies

The core target is interface/header-only and does not require Eigen, Boost,
TinyXML2, Pinocchio, or SLEEF. TinyXML2 is confined to the optional I/O (URDF/MJCF)
translation unit. Pinocchio is confined to comparison tests and benchmarks.
SLEEF is used only through a private SIMD math bridge when available.

Keep this boundary intact. A convenient dependency in a public header increases
compile time, leaks a representation into downstream applications, and makes
CUDA/device compilation harder. If a dependency is needed for an optional
feature, put the feature behind its existing target and document the build
choice in [Building from source](building.md).

## Optional browser viewer

The viewer is deliberately outside the core execution path. `ViewerScene` owns copied model instances and static
shape descriptions; each model has a reusable `Workspace` and body-pose buffer. The server binds strictly to
`127.0.0.1` (accepting only `127.0.0.1:<port>` and `localhost:<port>` `Host` headers) and embeds the HTML frontend
together with vendored Three.js 0.160.0 (MIT) so no network access is required. It sends one static scene
message and the latest dynamic frame when a WebSocket tab connects, then replaces the tab's pending frame with the
newest model and object poses. Each tab has its own readiness token, so `loaded_clients()` cannot inherit stale
readiness from a previous tab. This keeps simulation code from blocking behind a slow browser.

Mesh assets are resolved below the common asset root, with each original asset directory retained as an allowlist so
multiple robot packages can share one scene without exposing unrelated files. Primary mesh URLs include the file size
and modification time and carry immutable cache headers; dependent resources without a version query are served with
`no-cache` so a changed texture or buffer is revalidated. If the resolver or scene protocol changes, update the Python
viewer documentation, the raw WebSocket/cache tests, and the bundled frontend together.

## Why the implementation is shaped this way

This section records the alternatives that are tempting but intentionally not
used in the hot path.

### Precompute structure instead of rediscovering it

**Naive approach:** walk parent pointers, rebuild coordinate offsets, classify
subspaces, and discover sparsity on every call.

**Articulus choice:** compute all of this while building `Model`. Every hot
loop receives integer offsets and arrays with stable lengths. This costs a
small amount of model memory and makes the per-call work proportional to the
actual recursion rather than to repeated metadata work.

### Use a variant visitor instead of a public joint enum

**Naive approach:** expose a joint-type enum and keep a large switch statement
in every algorithm.

**Articulus choice:** `JointModel<T>` owns a closed `std::variant`; a visitor
implements pose, motion, subspace, integration, and difference. The public API
does not need a type switch, and adding a built-in joint produces compile-time
errors at the visitor sites that need updating. The tradeoff is that the set of
built-in joints is closed and template compilation is heavier.

### Cache only the state that is reused

**Naive approach:** materialize every possible body/frame/Jacobian matrix for
every request, or recompute all bodies for a target-frame query.

**Articulus choice:** `Workspace` tracks validity of body poses, velocities,
accelerations, and joint Jacobian columns. Target-specific Jacobian and frame
queries can compute only a support path. `compute_jacobians` stores one compact
world-expressed subspace block per joint and assembles a target column path on
demand. This avoids a full $n_{bodies}\times 6\times n_v$ cache when an application only
needs a few targets.

The cache is deliberately explicit. A function that consumes a previous result
has a workspace-only overload; a function that receives `q` recomputes what it
needs. Public wrappers invalidate dependent flags when input state changes.

### Keep spatial rotations as matrices in the hot path

**Naive approach:** carry quaternions through every spatial-vector action.

**Articulus choice:** compact configuration stores quaternions for SO(3)/SE(3),
then the joint/pose boundary produces `Mat3` rotations. Matrix-vector actions
are predictable and avoid normalization/product overhead in the repeated body
recursion. The representation is redundant but the operations are cheap; the
configuration representation remains compact where it matters.

### Specialize structural zeros

**Naive approach:** use the generic axis-angle and full spatial-matrix path for
every one-DoF joint and every subspace dot product.

**Articulus choice:** model construction records `AxisKind` and
`SubspaceKind`. Exact principal-axis rotations use structural-zero formulas,
and purely angular or purely linear subspaces skip the zero half of products.
The condition is exact by design: approximate axes stay on the generic path so
the specialization cannot silently change the model.

### Use a small joint solve rather than a general dense solve

**Naive approach:** assemble $\boldsymbol{M}(\boldsymbol{q})$ and call a general-purpose matrix solver
for ABA every step.

**Articulus choice:** articulated-body elimination keeps the solve local to
each joint. The largest built-in joint has six tangent coordinates, so a fixed
small block and a Cholesky factor are enough. This removes an $n_v\times n_v$ matrix
allocation and turns a global solve into a tree recursion. It also gives the
inverse mass matrix a direct structured recursion.

### Layout for the consumer that is actually fast

Jacobians are column-major because a column is a spatial motion and target
assembly writes/reads one joint coordinate at a time. Dense matrices are
row-major because callers commonly use them as ordinary `M[row * nv + column]`
arrays and the derivative kernels write dense rows. Every batch array a caller
sees is robot-major: environment `e`'s block is the single-robot array, at `e`
times its size,

$$
\mathrm{state}[e\,n+c],
\qquad 0\le c<n,\quad 0\le e<B,
$$

the `(batch, dims)` layout of NumPy and framework tensors. The internal
workspaces keep the layouts that suit their loops: SIMD packs hold one
coordinate of `Width` robots in a register (loads and stores transpose a pack's
blocks), and CUDA scratch is environment-fastest so that neighbouring threads
access contiguous memory.

### Share equations, specialize scheduling

**Naive approach:** maintain independent scalar, SIMD, and CUDA copies of each
algorithm.

**Articulus choice:** put the recursion in `algorithm/detail/core` and adapt
access through contexts. This is more template-heavy, but it makes numerical
conventions and fixes propagate across backends. Backend-specific code should
be limited to storage movement, launch/worker scheduling, validation, and
operations that genuinely require a backend primitive or a different
mathematical formulation to run fast on that hardware.

The exact boundary between the shared core and deliberate backend
specializations is tracked in the next section. When a piece of
backend-specific code looks like accidental duplication, check whether it is
one of those documented carve-outs before merging it: real duplication should
still be merged into the shared core.

## Shared core versus backend specializations

By default, every algorithm in Articulus is written **once** in
`include/articulus/algorithm/detail/core/*.hpp` and parameterized only over
lightweight backend contexts (`KinematicsContext`, `DynamicsContext`,
`JacobianContext`, `JacobianDerivativeContext`, `CenterOfMassContext`,
`ConfigurationContext`):

* **Scalar CPU** instantiates the core with `T` (`float` or `double`) and reads
  or writes a single robot's contiguous arrays directly.
* **SIMD CPU** instantiates the same core with `Pack<T, Width>` (one SIMD
  register holding `Width` independent robots), transposing caller robot-major
  buffers through per-worker `detail::PackBlock` and `detail::OutputTile`
  staging (`algorithm/simd/detail/packed_io.hpp`, `output_tile.hpp`) so the
  recursions stay register- and L1-resident.
* **CUDA** instantiates the same core with `T` at one thread per robot, storing
  per-body intermediates in environment-fastest coalesced `BatchWorkspaceView`
  arrays.

Specializations on top of that single-source core fall into four categories:

1. **Reference frame & mathematical formulation** — whether a recursion runs in
   local body frames (`Xup`) or in the shifted world-aligned frame
   (`core/world_frame.hpp`), and the one algorithm (`CRBA`) that chooses a
   different formulation per backend.
2. **Traversal & contraction primitives** — small hot loops whose optimal
   structure depends on the backend (stackless path traversal on CUDA, the
   3-way vector-axis split of `negated_sparse_products`, and batched `step`
   fusion).
3. **CUDA kernel & memory specializations** — compile-time kernel variants
   selected once per launch (`BlockScratch` shared-memory scratch,
   `PrecomputedInertia`, `HasMimic`, `HasMultiDof`) while still calling the
   shared `algorithm_core::` recursions inside the kernel.
4. **SIMD packing & scheduling specializations** — AVX2 `Width × Width`
   register transposes in `PackBlock`/`OutputTile`, single-job fusion of
   `compute_transforms` with dynamics (and `step` integration), and
   `ExternalThreadTeam` execution (detailed in
   [Implementation notes](internals.md)).

### Algorithm-by-backend coverage table

In the table below, **"Shared context"** means the backend calls the same
`algorithm_core::` function with no algorithmic divergence beyond its standard
context, staging (`PackBlock`/`OutputTile` on SIMD, coalesced scratch on CUDA),
and uniform `HasMimic` compile-time dispatch.

| Algorithm family | Shared core (`detail/core/`) | Frame | Scalar CPU | SIMD CPU | CUDA |
|---|---|---|---|---|---|
| Forward kinematics & frame updates | `kinematics.hpp` (`forward_kinematics`, `_velocities`, `_accelerations`, `update_frame*`) | Local (`Xup`) | Shared context | Shared context | Shared context |
| Path-only kinematics & single-target Jacobians | `kinematics.hpp`, `jacobian.hpp` | Local (`Xup`) | Recursive `forward_kinematics_path` | Recursive `forward_kinematics_path` | Iterative `forward_kinematics_path_iterative` (avoids device recursion) |
| Full Jacobians & time derivatives | `jacobian.hpp`, `jacobian_time_derivative.hpp` | Local (`Xup`) | Shared context | Shared context + `OutputTile` | Shared context |
| Frame kinematics (+ JVP, VJP, Jacobian JVP/VJP) | `frame_kinematics*.hpp` | Local (`Xup`) | Shared context | Shared context | Shared context |
| Center of mass (+ Jacobian, JVP, VJP) | `center_of_mass*.hpp` | Local (`Xup`) | Shared context | Shared context + `OutputTile` | Shared context |
| Configuration manifold ops (+ JVP, VJP, derivs) | `configuration*.hpp` | Joint manifold | Shared context | Shared context | Shared context |
| RNEA (+ JVP, VJP, saved-state VJP) | `rnea*.hpp` | Local (`Xup`) | Shared context | Shared context | Shared context (`rnea_state.cu` for saved-state VJP) |
| ABA (+ JVP, VJP, kept-factor VJP) | `aba.hpp`, `aba_mimic.hpp`, `aba_{jvp,vjp}*.hpp` | Local (`Xup`) | Shared context (`HasMultiDof` in joint-space helper) | Shared context (`HasMultiDof` in joint-space helper) | Shared core + `BlockScratch` shared memory, `HasMultiDof` kernel dispatch, and `PrecomputedInertia` on plain `aba` / `aba_factors` |
| CRBA (`M`) | `crba.hpp` (`crba_world` & `crba_rigid`) | **World (CPU/SIMD/CUDA multi-regime) vs. Local (CUDA `ThreadPerItem`)** | **`crba_world`** (`world_frame`); mimic via tree projection | **`crba_world`** (`world_frame`) + `OutputTile`; mimic via tree projection | **`crba_world`** (shared-memory `WarpPerItem`/`BlockPerItem`) or **`crba_rigid`** (`ThreadPerItem`); mimic via tree projection |
| Inverse mass matrix (`Minv`) | `inverse_mass_matrix.hpp`, `inverse_mass_matrix_mimic.hpp` | World (`world_frame`) | Shared context | Shared context | Shared core + `HasMultiDof` kernel dispatch |
| Mass & inverse-mass matvecs (+ JVP, VJP) | `mass_matvec.hpp`, `aba*.hpp`, `rnea*.hpp` | Local (`Xup`) | Shared context | Shared context | Shared core + `BlockScratch` / `HasMultiDof` on `Minv`-matvec JVP |
| Dynamics products (gravity, `C(q,v)v`, energy, `C·w`, `A_G·v`, `dA_G·v` + JVP/VJP) | `dynamics_products.hpp`, `energy*.hpp`, `{coriolis,centroidal}_{jvp,vjp}.hpp` | Local (`Xup`) | Shared context (`run_dynamics_product`) | Shared context (`run_dynamics_product`) | Shared core, one kernel instantiation & occupancy cache per `DynamicsProduct` |
| RNEA derivatives (`d tau / d(q, v)`) | `rnea_derivatives.hpp` | World (`world_frame`) | Shared context; mimic via tree projection | Shared context + `OutputTile`; mimic via tree projection | Shared context; mimic via tree projection |
| ABA derivatives (`d a / d(q, v, tau)`) | `aba_derivatives.hpp` | World (`world_frame`) | Shared RNEA-deriv/`Minv` + **AVX2/FMA** `negated_sparse_products` (row axis) | Shared RNEA-deriv/`Minv` + **register-blocked** `negated_sparse_products_in_place` | Shared RNEA-deriv/`Minv` + **`#pragma unroll`** `negated_sparse_products` + `HasMultiDof` |
| Coriolis matrix `C`, centroidal `A_G`/`dA_G` & dense derivatives | `coriolis.hpp`, `centroidal*.hpp`, `dense_derivatives.hpp` | World (`world_frame`) | Shared context; mimic via tree projection | Shared context + `OutputTile`; mimic via tree projection | Shared context; mimic via tree projection |
| Contacts (`J_c`, `a_c`, `J_c^T f` + JVP/VJP) | `contacts*.hpp`, `contact_kinematics*.hpp` | Local (`Xup`) (world derivs via `contacts_derivatives.hpp`) | Shared context | Shared context | Shared context (`contacts.cu`) |
| Constrained ABA & impulses (`Recursive` & `Direct`, + JVP/VJP/derivs) | `constrained_aba*.hpp` (Recursive), `detail/constraint_dense.hpp` (Direct) | Local (`Xup`) + contact frames | Shared `Recursive` & `Direct` | Shared `Recursive` in packs; `Direct` unpacks per robot for scalar `ConstraintDirect` | Shared `Recursive` & `Direct` inside `recursive_kernel` / `direct_kernel` with device stall/projection flags |
| Semi-implicit Euler `step` & `constrained_step` (+ JVP/VJP/derivs) | `step*.hpp`, `aba*.hpp`, `constrained_aba*.hpp`, joint `integrate*` | Local (`Xup`) | Dedicated scalar `step*` / `constrained_step*` (ABA / constrained ABA + manifold `integrate`) | **Fused pack loop**: ABA + vectorized `step_integrate_pack` in one `PackBlock` pass | **Multi-kernel**: ABA / constrained-ABA kernel + lightweight `step_update*` kernels |
| Parameter regressor & parameter derivatives (`Y`, `d tau/d psi`, Log-Cholesky) | `parameter_regressor.hpp`, `parameter_hooks.hpp` | Local (`Xup`) / World (`world_frame` for placements) | Shared context (`parameter_regressor.hpp`, `parameter_derivatives.hpp`) | Shared context (`simd/parameter_regressor.hpp` + `OutputTile`) | Shared context (`cuda/parameter_regressor.hpp`, `parameter_regressor.cu`) |

### Rationale behind each specialization

* **World-aligned frame vs. local body frames (`core/world_frame.hpp`):**
  Single-pass vector recursions (kinematics, RNEA, ABA, matvecs, JVPs, VJPs)
  stay in local body frames so each link only applies its parent transform
  `Xup`. Dense matrix and derivative algorithms (`Minv`, `rnea_derivatives`,
  `aba_derivatives`, `coriolis_matrix`, `centroidal_map_columns`,
  `centroidal_dynamics_derivatives`, `dense_jvp`/`dense_vjp`,
  `contacts_derivatives`) instead call `compute_world_frame` once to express
  all joint motion subspaces in a common world-aligned basis shifted to the
  first actuated body's world position. The common basis eliminates repeated
  parent-child frame transforms during $O(n_v^2)$ cross-body contractions, and
  the origin shift keeps translations $O(\text{link length})$ so `float`
  precision does not degrade when a floating-base robot moves far from
  $(0, 0, 0)$. This choice is shared across all three backends.
* **CRBA (`crba_world` vs. `crba_rigid`):**
  Both `algorithm_core::crba_world` (world-aligned frame) and
  `algorithm_core::crba_rigid` (local-frame ancestor walk) live in
  `algorithm/detail/core/crba.hpp`. Scalar CPU, SIMD, and CUDA's cooperative
  multi-regime kernels (`WarpPerItem`/`BlockPerItem`, using shared memory and
  subtree pair worklists) call `crba_world`; CUDA's `ThreadPerItem` kernel
  calls `crba_rigid` because the local-frame ancestor walk uses less
  per-thread scratch at large batches.
* **Sparse chain-rule contraction (`negated_sparse_products`):**
  The $-\boldsymbol{M}^{-1}\frac{d\boldsymbol{\tau}}{d\boldsymbol{x}}$ step
  in `aba_derivatives` (`algorithm/aba_derivatives.hpp`,
  `algorithm/simd/aba_derivatives.hpp`, `src/cuda/derivatives.cu`) shares the
  exact ancestor/subtree sparsity pattern across all three backends, but each
  backend spends its vector width on a different axis: scalar has a free row
  axis and uses explicit AVX2/FMA intrinsics (`__AVX2__`) for `float` and
  `double`; SIMD has already spent its register width across `Width` robots in
  `Pack<T, Width>`, so `negated_sparse_products_in_place` uses scalar register
  blocking instead; CUDA has neither axis and unrolls with `#pragma unroll`
  over batch-strided accessors. Each site's comments cross-reference the other
  two so the split stays synchronized.
* **Stackless path traversal on CUDA (`forward_kinematics_path_iterative`):**
  Scalar and SIMD traverse a single body's ancestor chain recursively in
  `algorithm_core::forward_kinematics_path`. CUDA (`src/cuda/jacobian.cu`)
  calls `algorithm_core::forward_kinematics_path_iterative` to avoid device
  stack frames and dynamic recursion overhead.
* **Multi-regime CUDA execution (`Exec` policy):**
  To expose intra-robot parallelism at small and medium batch sizes without
  forking algorithm equations, `algorithm_core::` functions accept a trailing
  `const Exec& exec = {}` policy (`include/articulus/algorithm/detail/exec.hpp`).
  Scalar CPU, CPU SIMD, and CUDA `ThreadPerItem` use the default `SerialExec`
  (zero-overhead serial loops); CUDA cooperative kernels instantiate the exact
  same `algorithm_core::` functions with `WarpExec` (1 warp per robot,
  `__syncwarp`) or `BlockExec` (1 block per robot, `__syncthreads`) defined in
  `src/cuda/detail/exec_policy.hpp`, backed by per-robot shared-memory scratch.
  `detail::select_regime` chooses `BlockPerItem`, `WarpPerItem`, or
  `ThreadPerItem` from batch size, joint count, SM count, and shared-memory
  capacity (overridable via `ARTICULUS_CUDA_REGIME`). See
  [Multi-regime CUDA scheduling](internals.md#multi-regime-cuda-scheduling) for
  the tree schedule layout, lambda inlining, and crossover rules.
* **CUDA shared-memory `BlockScratch`, `PrecomputedInertia`, and `HasMultiDof`:**
  On GPU, ABA and its JVP/VJP/kept-factor kernels (`src/cuda/aba.cu`,
  `aba_factors.cu`, `jvp.cu`, `vjp.cu`) instantiate a `BlockScratch = true`
  variant (`src/cuda/detail/block_scratch.hpp`) that carves dynamic shared
  memory with disjoint-lifetime overlays (`v`/`a` aliased onto spent
  `articulated_inertia_sym`, post-primal tangents/cotangents overlaid onto
  spent primal ABA arrays) whenever SM occupancy meets the precision-specific
  threshold. Plain `aba` and `aba_factors` also retain a
  `PrecomputedInertia = true` variant when no per-robot inertias are uploaded
  (see [Per-robot parameters](internals.md#per-robot-parameters)), and the
  ABA/`Minv`/derivative kernels dispatch on `HasMultiDof` to omit multi-DoF
  Cholesky factors on 1-DoF-only models. All of these are template parameters
  on the CUDA context and kernel launcher; the equations executed inside remain
  the shared `algorithm_core::` functions.
* **Mimic joints (inline `HasMimic` + cluster core vs. tree projection):**
  Across all three backends, kinematics, Jacobians, RNEA, ABA, `Minv`, and
  matvecs handle mimic joints directly through `HasMimic`-specialized contexts
  and shared cluster recursions (`core/aba_mimic.hpp`,
  `core/inverse_mass_matrix_mimic.hpp`), while CRBA and dense derivatives
  expand into `Model::independent_copy()` and project back
  (`algorithm/detail/mimic_tree.hpp`, `src/cuda/detail/mimic_tree.hpp`). See
  [Mimic joints on the backends](internals.md#mimic-joints-on-the-backends).
* **Fused SIMD `step` vs. multi-kernel CUDA `step`:**
  On CPU SIMD (`algorithm/simd/step.hpp`), fusing `aba`/`aba_clustered` with
  vectorized `step_integrate_pack` inside one `PackBlock` job keeps `q`, `v`,
  and `a` in L1/registers and avoids a second thread-pool wake. On CUDA
  (`src/cuda/step.cu`), keeping integration in a separate lightweight kernel
  preserves ABA's tight register count and `BlockScratch` occupancy, while
  adding negligible launch overhead (especially under CUDA graphs).

## Storage and workspace rules

### What belongs in `Model`

Put data in `Model` when it is constant for every evaluation of that model:

* topology and offsets;
* fixed transforms and physical inertias;
* joint subspaces and classifications;
* limits and descriptive metadata;
* frame descriptors; and
* sparsity/index tables.

Do not put current `q`, `v`, `a`, or algorithm outputs in the model. That would
prevent safe reuse across environments and make model sharing surprising.

### What belongs in `Workspace`

Put data in `Workspace` when it changes per call but is reused across calls:

* `Xup`, body poses, motions, accelerations, forces;
* frame outputs and compact Jacobian columns;
* center-of-mass subtree scratch (mass, moment, moment rate);
* articulated-body factors and biases;
* CRBA subtree storage; or
* derivative/inverse-mass scratch.

If a feature is optional and its memory is substantial, allocate it lazily or
use a separate workspace object. Document the first-call allocation behavior;
the default scalar algorithms are expected to be allocation-free after their
workspace is constructed.

### Validity flags

The dependency direction is:

```text
body poses -> body velocities -> body accelerations -> joint Jacobian cache
```

The center-of-mass and Jacobian-derivative routines are consumers of this chain: the COM Jacobian
needs the poses, every derivative needs the velocities, and the scalar/SIMD cached overloads
check exactly that (`std::logic_error` otherwise). The optional cache of joint-column rates
(`compute_jacobians_time_derivative`) sits next to the joint Jacobian cache in this chain and is
invalidated with it (`invalidate_jacobians`), so it can only be valid for the current poses and
velocities. The CUDA `Batch` additionally stores their
results and a validity flag each: new poses invalidate all of them, new velocities the
velocity-dependent ones, a new state everything.

Changing `q` invalidates all body state and Jacobians. Recomputing velocities
invalidates accelerations. Algorithms that use only local `Xup` transforms
(RNEA, ABA, CRBA) should not pretend to populate world pose caches. Tests
should check both numerical results and the intended cache behavior.

### Aliasing and ownership

Public raw pointers are deliberately lightweight. Unless an API explicitly
says otherwise, do not pass an output pointer that aliases an input buffer.
When runtime validation is disabled, capacity and aliasing cannot be checked;
trusted callers are responsible for satisfying the documented lengths.

Owning batch classes own their state and workspace. `BatchView` borrows state
buffers and may either own a workspace or borrow one supplied by the caller.
CUDA `DeviceModel` and `Batch` manage every device allocation with RAII (`detail::DeviceBuffer`) and are
non-copyable: partial construction or reallocation cleans up cleanly on out-of-memory errors, and binding a
caller's device pointer keeps the batch's own backing allocation intact for `unbind`. Keep those ownership
rules visible in constructors and comments.
