# Architecture

Articulus keeps its data flow deliberately narrow: one immutable model definition feeds all three execution backends, which all call into the same single-source algorithmic core.

```mermaid
flowchart TD
    src["URDF / MJCF / C++ API"] -->|"build once"| model["Model&lt;T&gt;<br/>(immutable topology, inertias, offsets)"]

    model --> scalar["Workspace&lt;T&gt;<br/>Scalar CPU (1 robot)"]
    model --> simd["simd::Batch&lt;T&gt;<br/>SIMD CPU (W robots / pack)"]
    model --> dmodel["cuda::DeviceModel&lt;T&gt;<br/>Static model + TreeSchedule"]
    dmodel --> cbatch["cuda::Batch&lt;T&gt;<br/>CUDA (thread / warp / block)"]

    scalar --> core["algorithm/detail/core<br/>Single-source templates over Context + Exec"]
    simd --> core
    cbatch --> core

    core --> out["Poses · Motions · Forces · Jacobians · Matrices · Derivatives"]
```

Four architectural boundaries govern the codebase:

1. **Static model vs. dynamic state** (`Model<T>` vs. `Workspace<T>` / `Batch<T>`).
2. **Equations vs. storage & scheduling** (`algorithm/detail/core` parameterized on `Context` and `Exec`).
3. **Zero-dependency core vs. optional targets** (I/O, viewer, Pinocchio, SLEEF).
4. **Shared single-source core vs. measured backend specializations**.

---

## Static model versus dynamic state

Separating immutable model constants from mutable per-evaluation scratch keeps models shareable across threads and environments while keeping per-call work allocation-free.

| Aspect | `Model<T>` (immutable after build) | `Workspace<T>` (mutable per evaluation) |
| --- | --- | --- |
| **Contents** | Body tree & parent indices, `JointModelView<T>`, `Xtree`, physical spatial inertias, `q_index` / `v_index` offsets, limits & gravity, fixed frames, precomputed motion subspaces, `AxisKind` / `SubspaceKind`, ancestor lists, ABA tolerances | Per-call `Xup`, body & frame poses/velocities/accelerations, forces, compact Jacobian columns, ABA factors, CRBA / $\boldsymbol{M}^{-1}$ scratch, COM subtree scratch, derivative & AD staging |
| **Ownership** | Shared across any number of workspaces or batches | Bound to exactly one `Model<T>` (mismatch caught when runtime validation is on) |
| **Concurrency** | Safe to share read-only across threads | **Not** thread-safe; allocate one workspace per concurrent scalar evaluation |

---

## One model view, two orthogonal axes (`Context` and `Exec`)

`ModelView<T>` is a non-owning, trivially copyable bundle of pointers and dimensions. It is consumed by the shared core on CPU/SIMD and copied by value into CUDA kernels via `DeviceModel<T>`. It must not outlive its owning model.

Every template in `include/articulus/algorithm/detail/core/` is parameterized along two compile-time axes:

### 1. Storage and representation: `Context`

A context supplies direct indexed accessors for model data and scratch without virtual dispatch:

| Context | Main responsibility |
| --- | --- |
| `KinematicsContext` | `Xup`, body poses, and registered frame poses |
| `DynamicsContext` | Body motions, forces, articulated-body factors, and output access |
| `JacobianContext` | Joint subspace columns and target Jacobian assembly |
| `JacobianDerivativeContext` | The above plus cached body velocities (Jacobian time derivatives) |
| `CenterOfMassContext` | Link masses, cached accelerations, and subtree mass/moment scratch |
| `ConfigurationContext` | Joint-wise manifold operations and coordinate layouts |

Each backend binds these accessors to its native value type:

* **Scalar CPU:** ordinary `T` (`float` / `double`) over contiguous single-robot vectors.
* **SIMD CPU:** `Pack<T, Width>` so one core invocation evaluates `Width` independent robots in lockstep.
* **CUDA:** `T` indexed by environment `env`, backed by coalesced environment-fastest global scratch (`ThreadPerItem`) or per-robot shared memory (`WarpPerItem` / `BlockPerItem`).

### 2. Traversal and scheduling: `Exec`

Orthogonal to storage, `const Exec& exec = {}` (`include/articulus/algorithm/detail/exec.hpp`) abstracts loop and tree-sweep scheduling:

| `Exec` primitive | Semantics | `SerialExec` (CPU, SIMD, CUDA thread) | `WarpExec` / `BlockExec` (CUDA cooperative) |
| --- | --- | --- | --- |
| `par_for(n, fn)` | Independent iterations $0 \dots n-1$ | Plain `for` loop | Strided warp / block loop |
| `dag_fwd(ctx, fn)` | Parents before children | Forward body loop $0 \dots N_b-1$ | Level-synchronous BFS sweep (`TreeSchedule`) |
| `dag_bwd_colored(ctx, self, parent)` | Children before parents, conflict-free accumulation | Reverse loop calling `self(b)` then `parent(b)` | Disjoint `self` + colored sibling reduction (zero atomics) |
| `dag_bwd_levels` / `dag_bwd_checked` | Reverse level sweep (+ collective failure check) | Reverse loop with early return | Level-synchronous reverse sweep + `any_true` |
| `is_serial`, `is_leader`, `sync`, `any_true` | Serial flag, leader guard, barrier, collective OR | `true`, `true`, no-op, identity | `false`, `lane == 0`, `__syncwarp` / `__syncthreads`, warp/block OR |

Together, `Context` and `Exec` keep every rigid-body equation—such as the spatial acceleration recursion

$$
{}^{i}\!\boldsymbol{\mathcal{A}}_i
  = {}^{i}\!\boldsymbol{X}_{p(i)}\,{}^{p(i)}\!\boldsymbol{\mathcal{A}}_{p(i)}
  + \boldsymbol{\mathcal{S}}_i\,\dot{\boldsymbol{v}}_i
  + \boldsymbol{c}_i
$$

in one place, while backend wrappers handle validation, packing, memory movement, launch selection, and cache invalidation.

!!! note "Naming note: `Xup[i]`"
    In implementation code, `Xup[i]` is simply the workspace slot storing the mathematical parent-to-child transform ${}^{i}\!\boldsymbol{X}_{p(i)}$; it is not a separate frame convention.

---

## Dependencies and optional components

### Zero-dependency core

The core library target is header-only and requires **no** Eigen, Boost, TinyXML2, Pinocchio, or SLEEF:

* **TinyXML2** is isolated to the optional URDF/MJCF I/O translation unit.
* **Pinocchio** is confined to comparison tests and benchmarks.
* **SLEEF** is accessed only through a private SIMD math bridge when present.

Keeping this boundary intact avoids leaking third-party types into public headers, keeps compile times down, and guarantees clean CUDA device compilation. See [Building from source](building.md) for optional build flags.

### Optional browser viewer

The viewer sits completely outside the core execution path so simulation code never blocks behind a slow browser:

* `ViewerScene` owns copied model instances and static shape descriptions, with one reusable `Workspace` and pose buffer per model.
* The server binds strictly to `127.0.0.1` (accepting only `127.0.0.1:<port>` and `localhost:<port>` `Host` headers) and embeds the HTML frontend with vendored Three.js 0.160.0 (MIT)—no network access required.
* Each WebSocket tab receives one static scene message and the latest dynamic frame (replacing any pending frame with the newest poses) and tracks its own readiness token so `loaded_clients()` cannot inherit stale readiness.
* Mesh assets resolve below the common asset root against an allowlist of original asset directories. Primary mesh URLs carry size/mtime query strings with immutable cache headers; unversioned dependent resources use `no-cache` for revalidation.

---

## Why the implementation is shaped this way

Many tempting shortcuts hurt either performance, portability, or numerical predictability. The table below summarizes the key structural choices in the hot path:

| Design area | Avoided alternative | Articulus choice |
| --- | --- | --- |
| **Tree metadata** | Walk parents, rebuild offsets, and rediscover sparsity per call | Precompute offsets, `AxisKind`, `SubspaceKind`, ancestor lists, and sparsity tables once during `Model` construction. |
| **Joint dispatch** | Public joint-type enum + large `switch` in every algorithm | Closed `std::variant` inside `JointModel<T>` visited by compile-time visitors; adding a joint flags every visitor at compile time. |
| **Intermediate caching** | Materialize full $N_b \times 6 \times n_v$ caches or recompute all bodies for one target | Explicit validity flags in `Workspace` + compact per-joint subspace cache (`compute_jacobians`) + support-path target queries. |
| **Hot-path rotations** | Carry quaternions through every spatial-vector action | Compact quaternions in $\boldsymbol{q}$ for $\mathrm{SO}(3)/\mathrm{SE}(3)$; convert to `Mat3` at the joint/pose boundary for predictable matrix-vector products. |
| **Structural zeros** | Generic axis-angle and full $6 \times 6$ products everywhere | Exact `AxisKind` and `SubspaceKind` specializations skip provably zero halves; approximate axes stay on the generic path. |
| **Forward dynamics** | Assemble $\boldsymbol{M}(\boldsymbol{q})$ and run a dense $n_v \times n_v$ solve per step | Local articulated-body elimination (at most $6 \times 6$ per joint) removes dense allocations and yields an $O(N_b)$ structured $\boldsymbol{M}^{-1}$ recursion. |
| **Code sharing** | Separate scalar, SIMD, and CUDA copies of every recursion | Single-source `algorithm/detail/core` parameterized on `Context` and `Exec`; backend code is restricted to staging, scheduling, and measured specializations. |

### Memory layouts for fast consumers

* **Jacobians** are **column-major** because each column is a spatial motion and target assembly reads/writes one joint coordinate at a time.
* **Dense matrices** ($\boldsymbol{M}$, $\boldsymbol{M}^{-1}$, $\boldsymbol{C}$, derivatives) are **row-major** (`M[row * nv + col]`), matching callers and dense-row derivative writes.
* **Caller-facing batches** are always **robot-major**—environment $e$'s block is the single-robot array at offset $e \cdot n$:

$$
\mathrm{state}[e\,n + c], \qquad 0 \le c < n, \quad 0 \le e < B,
$$

matching the `(batch, dims)` layout of NumPy, PyTorch, and JAX tensors for zero-copy bindings. Internal workspaces use whatever layout suits their loops: SIMD packs hold one coordinate of `Width` robots per register (transposing at the pack boundary), and CUDA scratch uses environment-fastest global arrays or per-robot shared memory.

---

## Shared core versus backend specializations

By default, every algorithm is written **once** in `include/articulus/algorithm/detail/core/*.hpp`. Deliberate specializations on top of that core fall into four categories:

1. **Reference frame & formulation** — local body frames (`Xup`) vs. shifted world-aligned frame (`core/world_frame.hpp`), plus `CRBA` selecting `crba_world` vs. `crba_rigid` by backend/regime.
2. **Traversal & contraction primitives** — stackless path traversal on CUDA, the 3-way vector-axis split of `negated_sparse_products`, and batched `step` fusion.
3. **CUDA kernel & memory specializations** — compile-time kernel variants (`WarpExec`/`BlockExec` shared-memory regimes, `BlockScratch`, `PrecomputedInertia`, `HasMimic`, `HasMultiDof`) still calling shared `algorithm_core::` functions inside.
4. **SIMD packing & scheduling** — AVX2 `Width × Width` register transposes (`PackBlock`/`OutputTile`), fused transform + dynamics/step jobs, and `ExternalThreadTeam` execution (see [Implementation notes](internals.md)).

### Algorithm-by-backend coverage

**"Shared"** below means the backend calls the exact same `algorithm_core::` function with no algorithmic divergence beyond its standard `Context`/`Exec`, staging (`PackBlock`/`OutputTile` on SIMD, coalesced/shared scratch on CUDA), and `HasMimic` dispatch.

| Algorithm family | Core header (`detail/core/`) | Frame | Scalar / SIMD | CUDA |
| --- | --- | --- | --- | --- |
| **FK & frame updates** | `kinematics.hpp`, `frame_kinematics*.hpp` | Local | Shared | Shared (multi-regime FK & `frame_kinematics`) |
| **Path FK & target Jacobians** | `kinematics.hpp`, `jacobian.hpp` | Local | Recursive `forward_kinematics_path` | Iterative `forward_kinematics_path_iterative` (stackless) |
| **Full Jacobians & $\dot{\boldsymbol{J}}$** | `jacobian.hpp`, `jacobian_time_derivative.hpp` | Local | Shared (+ `OutputTile` on SIMD) | Shared (multi-regime) |
| **Center of mass (+ $\boldsymbol{J}_{\text{com}}$, $\dot{\boldsymbol{J}}_{\text{com}}$, AD)** | `center_of_mass*.hpp` | Local | Shared (+ `OutputTile` on SIMD) | Shared (multi-regime) |
| **Configuration manifold (+ AD)** | `configuration*.hpp` | Joint manifold | Shared | Shared (`ThreadPerItem`) |
| **RNEA (+ JVP, VJP, saved-state VJP)** | `rnea*.hpp` | Local | Shared | Shared (multi-regime, incl. mimic; `rnea_state.cu`) |
| **ABA (+ JVP, VJP, kept-factor VJP)** | `aba*.hpp`, `aba_mimic.hpp` | Local | Shared (`HasMultiDof` helper) | Shared (multi-regime + `BlockScratch`, `HasMultiDof`, `PrecomputedInertia`) |
| **CRBA ($\boldsymbol{M}$)** | `crba.hpp` | **World vs. Local** | `crba_world` (+ `OutputTile` on SIMD) | `crba_world` (`Warp`/`Block`) or `crba_rigid` (`Thread`) |
| **Inverse mass matrix ($\boldsymbol{M}^{-1}$)** | `inverse_mass_matrix*.hpp` | World | Shared | Shared (multi-regime + `HasMultiDof`) |
| **$\boldsymbol{M}$ & $\boldsymbol{M}^{-1}$ matvecs (+ JVP, VJP)** | `mass_matvec.hpp`, `aba*.hpp`, `rnea*.hpp` | Local | Shared | Shared (multi-regime + `BlockScratch` / `HasMultiDof`) |
| **Dynamics products** ($g$, $\boldsymbol{C}\boldsymbol{v}$, energy, $\boldsymbol{C}\boldsymbol{w}$, $\boldsymbol{A}_G\boldsymbol{v}$, $\dot{\boldsymbol{A}}_G\boldsymbol{v}$ + AD) | `dynamics_products.hpp`, `energy*.hpp`, `{coriolis,centroidal}_{jvp,vjp}.hpp` | Local | Shared (`run_dynamics_product`) | Shared (multi-regime NLE; per-product kernel & occupancy cache) |
| **RNEA derivatives** ($\partial\boldsymbol{\tau}/\partial(\boldsymbol{q},\boldsymbol{v})$) | `rnea_derivatives.hpp` | World | Shared (+ `OutputTile` on SIMD) | Shared (multi-regime, non-contact; `ThreadPerItem` with contacts) |
| **ABA derivatives** ($\partial\boldsymbol{a}/\partial(\boldsymbol{q},\boldsymbol{v},\boldsymbol{\tau})$) | `aba_derivatives.hpp` | World | Shared + AVX2 (scalar) / reg-blocked (SIMD) `negated_sparse_products` | Shared (multi-regime, non-contact) + `#pragma unroll` + `HasMultiDof` |
| **Coriolis $\boldsymbol{C}$, centroidal $\boldsymbol{A}_G/\dot{\boldsymbol{A}}_G$, dense AD** | `coriolis.hpp`, `centroidal*.hpp`, `dense_derivatives.hpp` | World | Shared (+ `OutputTile` on SIMD) | Shared (multi-regime for $\boldsymbol{C}$ & $\boldsymbol{A}_G$) |
| **Contacts** ($\boldsymbol{J}_c$, $\boldsymbol{a}_c$, $\boldsymbol{J}_c^\top \boldsymbol{\lambda}$ + AD) | `contacts*.hpp`, `contact_kinematics*.hpp` | Local (World derivs) | Shared | Shared (`contacts.cu`) |
| **Constrained ABA & impulses** (`Recursive` & `Direct` + AD) | `constrained_aba*.hpp`, `detail/constraint_dense.hpp` | Local + contact frames | Shared `Recursive`; `Direct` unpacks per robot on SIMD | Shared (multi-regime `Recursive`; `ThreadPerItem` `Direct`) |
| **Semi-implicit Euler `step` (+ constrained, AD)** | `step*.hpp`, `aba*.hpp`, `integrate*` | Local | Dedicated scalar; **fused** `PackBlock` loop on SIMD | **Multi-kernel**: ABA / constrained-ABA + `step_update*` |
| **Parameter regressor & derivatives** ($\boldsymbol{Y}$, $\partial\boldsymbol{\tau}/\partial\boldsymbol{\psi}$) | `parameter_regressor.hpp`, `parameter_hooks.hpp` | Local / World | Shared (+ `OutputTile` on SIMD) | Shared (multi-regime `parameter_regressor.cu`) |

### Rationale behind each specialization

* **World-aligned frame vs. local body frames (`core/world_frame.hpp`):**
  Single-pass vector recursions stay in local body frames so each link only applies `Xup`. Dense matrix and derivative algorithms instead call `compute_world_frame` once to express all joint subspaces in a common world-aligned basis shifted to the first actuated body's position—eliminating repeated frame transforms during $O(n_v^2)$ cross-body contractions while keeping translations $O(\text{link length})$ so `float` precision does not degrade far from $(0, 0, 0)$.
* **CRBA (`crba_world` vs. `crba_rigid`):**
  Both live in `core/crba.hpp`. Scalar CPU, SIMD, and CUDA's cooperative regimes (`WarpPerItem`/`BlockPerItem`, using shared memory and subtree pair worklists) call `crba_world`; CUDA's large-batch `ThreadPerItem` kernel calls `crba_rigid` because the local-frame walk needs far less per-thread scratch.
* **Sparse chain-rule contraction (`negated_sparse_products`):**
  The $-\boldsymbol{M}^{-1}\frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{x}}$ contraction in `aba_derivatives` shares the same ancestor/subtree sparsity across all backends, but spends vector width on different axes: scalar uses explicit AVX2/FMA intrinsics along rows; SIMD already spends register width across `Width` robots in `Pack<T, Width>` and uses scalar register blocking; CUDA uses `#pragma unroll` over batch-strided accessors.
* **Stackless path traversal on CUDA (`forward_kinematics_path_iterative`):**
  Scalar and SIMD walk a single body's ancestor chain recursively; CUDA (`src/cuda/jacobian.cu`) uses the iterative variant to avoid device stack frames.
* **Multi-regime CUDA execution (`Exec` policy):**
  CUDA instantiates the same `algorithm_core::` functions with `SerialExec`, `WarpExec` (1 warp/robot, `__syncwarp`), or `BlockExec` (1 block/robot, `__syncthreads`) from `src/cuda/detail/exec_policy.hpp`. `detail::select_regime` derives the cooperative-to-thread crossover automatically from cached kernel occupancy and local-memory stack spills, kinematic tree width (`n / tree_num_levels`), GPU SM count and FP64 ratio, and shared-memory capacity (overridable via `LaunchConfig`, `set_default_regime_config`, or `ARTICULUS_CUDA_REGIME`). See [Multi-regime CUDA scheduling](internals.md#multi-regime-cuda-scheduling).
* **CUDA `BlockScratch`, `PrecomputedInertia`, and `HasMultiDof`:**
  On GPU, ABA and its AD kernels instantiate a `BlockScratch = true` variant (`src/cuda/detail/block_scratch.hpp`) with disjoint-lifetime shared-memory overlays whenever SM occupancy meets the precision-specific threshold. Plain `aba` / `aba_factors` also keep a `PrecomputedInertia = true` variant when no per-robot inertias are uploaded (see [Per-robot parameters](internals.md#per-robot-parameters)), and ABA/`Minv`/derivative kernels dispatch on `HasMultiDof` to omit multi-DoF Cholesky factors on 1-DoF models.
* **Mimic joints (inline `HasMimic` + cluster core vs. tree projection):**
  Kinematics, Jacobians, RNEA, ABA, $\boldsymbol{M}^{-1}$, and matvecs handle mimic joints inline via `HasMimic`-specialized contexts and shared cluster recursions (`core/aba_mimic.hpp`, `core/inverse_mass_matrix_mimic.hpp`); CRBA and dense derivatives expand into `Model::independent_copy()` and project back. See [Mimic joints on the backends](internals.md#mimic-joints-on-the-backends).
* **Fused SIMD `step` vs. multi-kernel CUDA `step`:**
  SIMD fuses ABA + `step_integrate_pack` inside one `PackBlock` job to keep state in L1/registers and avoid a second thread-pool wake; CUDA keeps integration in a separate lightweight kernel to preserve ABA's register budget and `BlockScratch` occupancy.

---

## Storage, cache validity, and ownership rules

### Cache validity chain

Every workspace tracks validity flags along a strict dependency chain:

```mermaid
flowchart LR
    pos["Body poses<br/>(depends on q)"] --> vel["Body velocities<br/>(depends on q, v)"]
    vel --> acc["Body accelerations<br/>(depends on q, v, a)"]
    pos --> jac["Joint Jacobian cache"]
    pos --> com["COM &amp; COM Jacobian"]
    vel --> jdot["Joint column rates (Jdot)<br/>&amp; COM Jacobian dot"]
    jac --> jdot
```

* Changing $\boldsymbol{q}$ invalidates all body state, Jacobians, and COM caches; recomputing velocities invalidates accelerations and velocity-dependent derivatives.
* Scalar and SIMD cached overloads enforce these preconditions (`std::logic_error` if missing); CUDA `Batch` maintains per-cache validity flags and invalidates downstream caches automatically.
* Algorithms that use only local `Xup` transforms (RNEA, ABA, CRBA) do **not** claim to populate world pose caches.

### Aliasing and ownership

* **No output/input aliasing:** public raw pointers are lightweight; unless an API explicitly allows it, output buffers must not alias input buffers (trusted callers are responsible for capacities when runtime validation is disabled).
* **Workspace allocation:** default scalar algorithms are allocation-free once `Workspace<T>` is constructed; large optional features (derivatives, AD) allocate lazily and document first-call allocation behavior.
* **Batch ownership & RAII:** owning batch classes manage their own state and workspace; `BatchView` borrows caller state buffers and may own or borrow a workspace. CUDA `DeviceModel` and `Batch` manage every device buffer with RAII (`detail::DeviceBuffer`) and are non-copyable: out-of-memory failures clean up cleanly, and `Batch::bind` keeps the batch's backing buffer intact for `unbind`.
