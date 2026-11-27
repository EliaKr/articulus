# Architecture

The data flow is deliberately narrow:

```text
                     build once
    URDF / application ------------------> Model<T>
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
TinyXML2, Pinocchio, or SLEEF. TinyXML2 is confined to the optional URDF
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
operations that genuinely require a backend primitive.

Two hot-path exceptions are deliberately outside `algorithm/detail/core`,
because they are exactly the "operations that genuinely require a backend
primitive" carve-out above:

* CRBA's ancestor-walk-versus-world-frame choice ([Benchmarks — CRBA](../benchmarks/algorithms.md#crba)):
  the scalar/SIMD and CUDA recursions use different mathematical formulations
  of the same result, chosen per backend because the faster one measured
  differently on each.
* `negated_sparse_products` (the $\frac{d\boldsymbol{a}}{d\boldsymbol{x}} = -\boldsymbol{M}^{-1}\frac{d\boldsymbol{\tau}}{d\boldsymbol{x}}$ sparse chain-rule
  step of `aba_derivatives`/`simd::aba_derivatives`/`cuda::aba_derivatives`,
  in `algorithm/aba_derivatives.hpp`, `algorithm/simd/aba_derivatives.hpp`,
  and `src/cuda/derivatives.cu`): the loop nest and the ancestor/subtree
  sparsity pattern are identical on all three backends, but each spends its
  available vector width on a different axis (scalar has a free row axis and
  uses raw AVX2/FMA intrinsics for both `float` and `double`; SIMD's
  `Pack<T, Width>` has already spent that width on packing robots, so its
  blocking is register budgeting, not SIMD width; CUDA has neither axis and
  unrolls with `#pragma unroll` over a batch-strided accessor instead). None
  of the three forms generalizes to the others without losing the
  optimization it exists for; each site's comment cross-references the other
  two so this reads as intentional, not as drift.

When a piece of backend-specific code looks like accidental duplication,
check whether it is actually this kind of case before merging it: real
duplication should still be merged into the shared core.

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
