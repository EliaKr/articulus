# Articulus developer guide

This document is for people changing Articulus itself. It explains the
invariants that the public API exposes, the algorithmic choices behind the
implementation, and the workflow for adding a joint, an algorithm, or a new
execution backend.

It is intentionally complementary to the other documents:

* [usage.md](usage.md) is the application-facing, runnable API guide.
* [core.md](core.md) is the compact contract for layouts, frames, workspaces,
  and current limits.
* [errors.md](errors.md) defines invalid-input and exception behavior.
* [articulus_math.pdf](articulus_math.pdf) (with the bibliography of scientific and software references in
  `references.bib`) gives the mathematical derivations and notation, and
  [articulus_implementation.pdf](articulus_implementation.pdf) explains how the code realises them.
* [benchmarks.md](benchmarks.md) records performance methodology and measured
  tradeoffs.

When these documents disagree with an implementation, treat the tests and
the public-header behavior as the immediate truth, then update the contract
documents as part of the same change. A convention that is only present in a
developer's memory is not a maintainable convention.

## 1. What the project is optimizing for

Articulus is a rigid-body kinematics and dynamics library for workloads where
the same robot model is evaluated repeatedly:

* a control loop evaluating one robot on the CPU;
* a small-to-medium set of independent robots evaluated with CPU SIMD; or
* a large set of independent robots evaluated on a CUDA device.

The central performance assumptions are therefore:

1. the model is static during evaluation;
2. topology, coordinate offsets, sparsity, and constant joint data are known
   before the hot loop;
3. a workspace can be allocated once and reused;
4. each evaluation has no intentional heap allocation;
5. independent robots do not exchange information inside a kinematics or
   dynamics call; and
6. callers who need runtime input checking can enable it, while trusted
   release builds do not pay for repeated checks.

These assumptions explain much of the API. `Model` owns static structure,
`Workspace` owns mutable scratch for one robot, `simd::Batch` packs independent
robots, and `cuda::Batch` keeps the equivalent state and scratch on the
device. The algorithms are expressed once in `algorithm/detail/core`; public
backend wrappers adapt storage, validation, and scheduling.

## 2. Repository map

The useful navigation path is:

```text
include/articulus/
  math/                 fixed-size vectors, matrices, numerical policy
  manifold/             SO(2), SO(3), SE(2), SE(3), quaternion operations
  spatial/               motion, force, transform, inertia, references
  model/                 joints, bodies, frames, topology, limits
  algorithm/             scalar public algorithms and reusable workspaces
    detail/core/         equation-level, backend-independent recursions
    detail/              scalar context and storage adapters
    simd/                packed CPU public entry points and contexts
    cuda/                CUDA public entry points
  batch/                 shared batch state and SIMD/CUDA containers
  io/                    optional URDF interface
  viz/                   optional viewer interface

src/
  urdf.cpp               optional TinyXML2 implementation
  simd/math.cpp          optional private SLEEF bridge
  cuda/*.cu              CUDA kernels and explicit template instantiations
  viz/                   optional viewer implementation

tests/
  core/                   scalar contracts, numerical checks, allocations
  simd/                   packed-layout and backend-equivalence checks
  cuda/                   device/backend checks when CUDA is enabled
  structural/             topology and model invariants
  urdf/                   loader behavior and fixture models
  pinocchio/              optional reference comparisons

docs/
  usage.md                user workflow
  core.md                 public implementation contract
  developers.md           this guide
  errors.md               invalid-input contract
  articulus_math.tex            mathematics and algorithms (chapters in math/)
  articulus_implementation.tex  implementation guide (chapters in implementation/)
```

The `detail` namespace is not a second public API. It is where the public
functions assemble contexts and where the shared recursions live. A change to
an internal context should normally be made together with all three adapters
(scalar, SIMD, and CUDA), unless the change is explicitly backend-specific.

## 3. Architecture at a glance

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

### 3.1 Static model versus dynamic state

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

### 3.2 One model view, several execution contexts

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
```math
{}^{i}\!A_i = {}^{i}\!X_{p(i)}\,{}^{p(i)}\!A_{p(i)}
  + S_i(dq_i/dt) + c_i.
```
in one place.

The scalar adapter uses ordinary `T` values. The SIMD adapter uses
`Pack<T, Width>` values, so one core invocation evaluates `Width` independent
robots in lockstep. The CUDA adapter addresses one environment in device
arrays and runs the same recursion inside a kernel. The backend entry points
are responsible for copying state, selecting work, checking launch choices,
and marking caches valid.

In implementation-facing names, `Xup[i]` is simply the workspace slot for the
mathematical local transform ${}^{i}\!X_{p(i)}$; it is not a separate frame
convention.

### 3.3 Host API versus optional dependencies

The core target is interface/header-only and does not require Eigen, Boost,
TinyXML2, Pinocchio, or SLEEF. TinyXML2 is confined to the optional URDF
translation unit. Pinocchio is confined to comparison tests and benchmarks.
SLEEF is used only through a private SIMD math bridge when available.

Keep this boundary intact. A convenient dependency in a public header increases
compile time, leaks a representation into downstream applications, and makes
CUDA/device compilation harder. If a dependency is needed for an optional
feature, put the feature behind its existing target and document the build
choice in `README.md`.

### 3.4 Optional browser viewer

The viewer is deliberately outside the core execution path. `ViewerScene` owns copied model instances and static
shape descriptions; each model has a reusable `Workspace` and body-pose buffer. The server sends one static scene
message and the latest dynamic frame when a WebSocket tab connects, then replaces the tab's pending frame with the
newest model and object poses. Each tab has its own readiness token, so `loaded_clients()` cannot inherit stale
readiness from a previous tab. This keeps simulation code from blocking behind a slow browser.

Mesh assets are resolved below the common asset root, with each original asset directory retained as an allowlist so
multiple robot packages can share one scene without exposing unrelated files. Primary mesh URLs include the file size
and modification time and carry immutable cache headers; dependent resources without a version query are served with
`no-cache` so a changed texture or buffer is revalidated. If the resolver or scene protocol changes, update the Python
viewer documentation, the raw WebSocket/cache tests, and the bundled frontend together.

## 4. Model invariants and coordinate layouts

### 4.1 Body numbering

Body zero is the fixed universe. `Model::add_root()` creates it. A free-floating
model still has body zero and adds its physical SE(3) base at body one through
`Model::add_free_floating_base()`.

Bodies are appended in topological order: a parent must already exist when a
child is added, so `parent[child] < child`. This removes a topological sort
from every algorithm and makes forward and reverse sweeps simple integer
loops. Do not add an API that silently reorders bodies without also updating
every body-aligned array, frame parent, and external-force convention.

### 4.2 `q`, `v`, `a`, and `tau`

Each joint contributes a configuration dimension $n_q$ and a tangent
dimension $n_v$. The model concatenates those dimensions in body insertion
order. The configuration offset is `q_index[body]`; the tangent offset is
`v_index[body]`. Fixed joints have offset `-1`. Acceleration uses exactly the
tangent layout, and generalized force/torque uses the same $n_v$ ordering.

The built-in layouts are:

| Joint | $q$ | $v$ / $a$ | $(n_q, n_v)$ |
| --- | --- | --- | --- |
| fixed | — | — | `(0, 0)` |
| revolute / hinge | unwrapped angle | angular rate | `(1, 1)` |
| continuous rotation / SO(2) | principal angle | angular rate | `(1, 1)` |
| prismatic | distance | linear rate | `(1, 1)` |
| translation3 | `x,y,z` | `x,y,z` | `(3, 3)` |
| screw | angle-like scalar | screw rate | `(1, 1)` |
| cylindrical | rotation, distance | angular, linear | `(2, 2)` |
| SO(3) / spherical | quaternion `w,x,y,z` | angular `x,y,z` | `(4, 3)` |
| SE(2) / planar | angle, `x,y` | angular-z, linear `x,y` | `(3, 3)` |
| SE(3) / free | quaternion, translation | angular, linear | `(7, 6)` |

$n_q \ne n_v$ is intentional. A quaternion is a four-scalar representation
of a three-dimensional tangent, not four independent coordinates. New code
must use the model's offsets rather than assuming $q$ and $v$ have matching
indices.

### 4.3 Frames are not bodies

`Model::add_frame()` registers a fixed frame attached to a body. A frame adds
no coordinates, no inertia, and no recursion node. It exists to name a useful
pose, velocity, acceleration, or Jacobian target. Its transform is applied
after body propagation. This is why a robot with many sensor/contact frames
does not become a larger articulated system.

### 4.4 Metadata is descriptive

Joint limits, damping, friction, and effort limits are stored as model
metadata. The current kinematics and dynamics algorithms do not apply damping,
friction, limits, or contact constraints automatically. (Mimic joints are the
exception: they are a structural constraint, see section 4.5.) A
controller or simulation layer must apply those effects explicitly. If a new
algorithm changes this policy, it needs a new documented API rather than
silently changing RNEA or ABA.

### 4.5 Mimic joints

A mimic joint follows a source joint, $q_m=\kappa q_s+\beta$,
$v_m=\kappa v_s$, $a_m=\kappa a_s$. Mimic bodies stay in the body list and in
kinematics, but own no public `q`/`v`/`tau` coordinates: `nq()`, `nv()`, and
every public state array exclude them. They are added with
`Model::add_mimic_body` (source must be a scalar joint with a smaller body
index; chains are resolved at build time). `mimic_positions/velocities/
accelerations` expand public state to the mimic coordinates.

Rules for algorithm authors:

- **Never assume a body owns coordinates.** Test `is_mimic` and take the
  position/rate from `mimic_position`/`mimic_rate` on the source.
- **Structure is data, dispatch is a template flag.** Contexts carry
  `HasMimic` (default `false`). Public wrappers are `_impl<HasMimic>` with one
  runtime `model.nmimic > 0` test, so mimic-free models compile to the same
  code as before; every scalar and SIMD algorithm follows this shape
  uniformly, including ABA, CRBA, and Minv, even though their `HasMimic =
  true` instantiation calls a genuinely different core recursion (constraint
  embedding for ABA/Minv, the tree-model projection for CRBA) rather than the
  same recursion the `HasMimic = false` instantiation uses. On CUDA this
  dispatch reaches every kernel family this way (`nmimic` selects the kernel
  instantiation at launch time, uniform across a warp, and only the mimic
  instantiation pays for it): ABA, Minv, RNEA, forward-kinematics/velocities/
  accelerations, Jacobian, center-of-mass, and Jacobian time derivatives.
  CRBA is the one exception, running the plain algorithm on the tree layout
  regardless of `nmimic` (see "Backends" in `docs/core.md`).
- **Reduced dynamics.** Kinematics, RNEA and Jacobians evaluate the mimic body
  at implied $(q,v,a)$ and project torque with $\tau_s \mathrel{+}= \kappa s_m^\top f_m$. ABA and $M^{-1}$
  use constraint embedding (cluster =
  source + followers, open variable carried to the LCA). CRBA and the
  derivatives run on the independent-joint *tree* model
  (`Model::independent_copy`, `tree_coordinate_map`) and project with $G$.
- **Extending.** A new algorithm needs a mimic story: fuse it into the
  recursion, or run on the tree model and project. Add a parity test against
  `independent_copy` (see `tests/core/mimic_tests.cpp`), and a `mimic<...>` case
  in the algorithm's SIMD/CUDA family on the shared mimic model
  (`tests/support/simd_mimic_model.hpp`, `tests/support/cuda_mimic_batch.hpp`).

Full derivations, backend table, and cost measurements are in the Articulus
Guide (developer guide, "Mimic joints") and `docs/core.md`.

## 5. Mathematical and representation conventions

### 5.1 Poses and frames

`SE3` stores the pose ${}^{P}\!T_C$ mapping a point from child frame $C$ to
parent frame $P$:

```math
{}^{P}\!\mathbf{x} = {}^{P}\!R_C\,{}^{C}\!\mathbf{x}
  + {}^{P}\!\mathbf{t}_C.
```

Here $P$ and $C$ are explicit parent and child frame labels. A vector
superscript identifies the frame in which it is expressed. Thus
${}^{C}\!\boldsymbol{\omega}={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}$ maps
parent-expressed angular velocity components into child components.

Body poses in the workspace use the world/universe as the parent of body zero.
`SpatialTransform` stores the corresponding motion transform
${}^{C}\!X_P$, with ${}^{C}\!R_P=({}^{P}\!R_C)^T$ and
${}^{P}\!r_C={}^{P}\!t_C$. It maps a parent-expressed spatial
motion to child coordinates:

```math
{}^{C}\!\boldsymbol{\omega}
  = {}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}, \qquad
{}^{C}\!\mathbf{v}
  = {}^{C}\!R_P
    \left({}^{P}\!\mathbf{v}
      - {}^{P}\!r_C\times{}^{P}\!\boldsymbol{\omega}\right).
```

The inverse operation and the dual force mapping are implemented alongside the
transform. Do not replace one with an intuitively similar point-transform
formula: motion transforms and force transforms have different translation
terms.

All spatial vectors are angular-first:

```math
\mathcal{V}=\begin{bmatrix}\omega \\\\ v\end{bmatrix}, \qquad
\mathcal{F}=\begin{bmatrix}n \\\\ f\end{bmatrix}.
```

The same ordering is used by twists and Jacobian rows. A body or frame
Jacobian is $6\times n_v$, column-major: rows 0--2 are angular and rows
3--5 are linear. Dense mass and derivative matrices are $n_v\times n_v$,
row-major.

`ReferenceFrame::Local` means axes and components are expressed in the target
body/frame coordinates. `ReferenceFrame::LocalWorldAligned` rotates the components to
world axes while keeping the value at the target origin. `ReferenceFrame::World` also moves
the value to the world origin: with target pose $(R,p)$ the linear part becomes
$Rv + p\times R\omega$, the velocity (or acceleration) of the target-fixed point currently at
the world origin. For Jacobians, `World` columns are the world-origin joint columns.

### 5.2 Manifolds and trivialization

Group composition is ordinary left-to-right composition. The difference from
$q_{from}$ to $q_{to}$ is:

```math
\Delta = q_{from}^{-1}q_{to},
\qquad
v = \log(\Delta).
```

and the logarithm of $\Delta$ is returned in the joint tangent layout.

Integration uses a right/body-local increment for group-valued joints:

```math
q_{next} = q\,\exp(v\,dt).
```

This convention is not interchangeable with $\exp(v\,dt)q$; it determines the
coordinate frame of derivatives and the meaning of an angular tangent. New
manifold code must preserve this convention in scalar, SIMD, and CUDA paths.

Revolute joints are unwrapped Euclidean scalars. Continuous rotation and SO(2)
coordinates are principal angles in $[-\pi, \pi]$. SO(3) and SE(3) use unit
quaternions in $\left[w, x, y, z\right]$ order. Quaternion sign is not a physical state:
$q$ and $-q$ represent the same rotation, but integration preserves the local
representative so a trajectory does not flip signs merely because it crossed a
conversion boundary.

For SE(2) and SE(3), translation is coupled to rotation by the group Jacobian.
Do not integrate the translation as an ordinary $p \mathrel{+}= v_{linear}dt$ unless the
joint is explicitly Euclidean. The half-angle formulas and Taylor branches in
the manifold implementation avoid cancellation in $1-\cos(\theta)$ near the
identity and are required for float, SIMD, and CUDA agreement.

### 5.3 Kinematics recursion

For body $i$, let $p(i)$ denote its parent body. The motion transform
${}^{i}\!X_{p(i)}$ maps parent-body motion components into child-body
components. The fixed placement and the joint motion compose as follows, where $i'$ is the
body frame at zero joint configuration:

```math
{}^{i}\!X_{p(i)}
  = {}^{i}\!X^{J}_{i'}(q_i)\,{}^{i'}\!X_{p(i)}^{tree},
```
```math
{}^{i}\!V_i={}^{i}\!X_{p(i)}\,{}^{p(i)}\!V_{p(i)}
  +S_i\,\dot q_i,
\qquad
{}^{i}\!A_i={}^{i}\!X_{p(i)}\,{}^{p(i)}\!A_{p(i)}
  +S_i\,\ddot q_i+{}^{i}\!c_i.
```

The root acceleration is chosen so that gravity appears as the usual inertial
acceleration term; in the implementation it is the spatial motion with zero
angular part and `-gravity` linear part. The exact sign is validated by the
RNEA/ABA tests and should not be changed locally in only one algorithm.

RNEA then computes, in a forward and reverse sweep:

```math
{}^{i}\!F_i={}^{i}\!I_i\,{}^{i}\!A_i
  +{}^{i}\!V_i\times^*({}^{i}\!I_i\,{}^{i}\!V_i)
  -{}^{i}\!F_i^{ext},
\qquad
\tau_i=S_i^T{}^{i}\!F_i,
\qquad
{}^{p(i)}\!F_{p(i)}\mathrel{+}
  =({}^{i}\!X_{p(i)})^T{}^{i}\!F_i.
```

ABA computes the inverse relation without forming a dense mass matrix. It
reduces each body's articulated inertia, forms the joint-space block $D$, and
propagates the acceleration solution forward. One-DoF joints use a scalar
inverse; multi-DoF joints use a small Cholesky factor (at most 6 by 6).

CRBA computes $M(q)$ by composite inertias and subtree column propagation. It
is dense in its output, but the recursion exploits the tree: a body contributes
only to its own subtree and ancestors. The inverse mass matrix is not obtained
by factoring the dense CRBA result; its dedicated Featherstone recursion is
faster and preserves the articulated-body structure.

### 5.4 Derivatives

RNEA derivatives are closed-form analytical derivatives, not finite differences
or automatic differentiation. The derivative with respect to configuration is
taken along the same local tangent directions used by $v$. Consequently the
outputs are $n_v\times n_v$, even for quaternion or SE(3) joints with
$n_q\ne n_v$.

ABA derivatives use the identity:

```math
\frac{\partial a}{\partial \tau}=M^{-1},\qquad
\frac{\partial a}{\partial q}=-M^{-1}\frac{\partial\tau}{\partial q},
\qquad
\frac{\partial a}{\partial v}=-M^{-1}\frac{\partial\tau}{\partial v}.
```

but evaluate the RNEA derivatives at the acceleration produced by the given
$\left[q, v, \tau\right]$. The implementation fuses the primal ABA, derivative quantities,
and inverse-mass work so callers requesting the primal acceleration do not pay
for a second independent traversal.

### 5.5 Center of mass and Jacobian time derivatives

All quantities in this subsection use world axes unless a target frame is shown.
The universe (body $0$) is fixed and contributes no mass. For body $i$, the
world position of its link COM is

```math
p_i = {}^{W}\!t_i + {}^{W}\!R_i c_i,
\qquad
M = \sum_{i \ge 1} m_i,
\qquad
p_{\mathrm{com}} = \frac{1}{M}\sum_{i \ge 1} m_i p_i.
```

The state pass in `core/center_of_mass.hpp` computes the corresponding velocity
and *classical* acceleration by rotating each body's point velocity and point
acceleration into the world frame before taking the mass-weighted mean. It does
not use the spatial acceleration directly and does not add a gravity offset.

For a joint column of body $j$, let

```math
s_k = (\omega_k, v_{0,k}),
\qquad
m_j = \sum_{i \in \mathrm{sub}(j)}m_i,
\qquad
\mu_j = \sum_{i \in \mathrm{sub}(j)}m_i p_i.
```

Because that column moves every point in the subtree,

```math
J_{\mathrm{com},k}
  = \frac{m_j v_{0,k} + \omega_k \times \mu_j}{M}.
```

The implementation obtains $m_j$ and $\mu_j$ in one reverse body pass, then
assembles the $3 \times n_v$ column-major output. Mimic-body columns are
multiplied by the mimic multiplier and accumulated into the source column.

For the time derivative, a world-origin joint column moves according to

```math
\dot{s}_k = V_j \times s_k,
\qquad
\dot{\mu}_j = \sum_{i \in \mathrm{sub}(j)}m_i\dot p_i,
```

so the assembled COM-Jacobian derivative is

```math
\dot J_{\mathrm{com},k}
 = \frac{m_j\dot v_{0,k} + \dot\omega_k \times \mu_j
    + \omega_k \times \dot\mu_j}{M}.
```

`subtree_moment_rate` stores $\dot\mu_j$; `world_column_rate` either reads
the cached rate or evaluates $V_j \times s_k$. Thus the code implements

```math
\ddot p_{\mathrm{com}}
 = J_{\mathrm{com}}a + \dot J_{\mathrm{com}}v.
```

For body and frame Jacobians, `core/jacobian_time_derivative.hpp` uses the
same world column rate and then differentiates the selected reference
convention. With target origin $p_T$ and target world-origin velocity
$V_T=(\omega_T,v_T)$:

```math
\begin{aligned}
\text{World:}\quad &\dot J_k = \dot s_k,\\\\
\text{LocalWorldAligned:}\quad
 &J_k = (\omega_k, v_{0,k}+\omega_k\times p_T),\\\\
 &\dot J_k = (\dot\omega_k,
      \dot v_{0,k}+\dot\omega_k\times p_T
      +\omega_k\times\dot p_T),\\\\
 &\dot p_T = v_T+\omega_T\times p_T,\\\\
\text{Local:}\quad
 &J_k^T = {}^{T}\!X_Ws_k,\\\\
 &\dot J_k^T = {}^{T}\!X_W\dot s_k
      - {}^{T}\!V_T\times J_k^T
    = ({}^{T}\!V_j-{}^{T}\!V_T)\times J_k^T.
\end{aligned}
```

Here ${}^{T}\!V_T$ is the target velocity *at the target origin and expressed
in target axes*. In the implementation it is `target_velocity_local`, obtained
by applying the world-to-target spatial transform to the target body's
world-origin velocity; it is not merely a rotation of the linear component.
All three conventions satisfy $d(Jv)/dt = Ja+\dot Jv$.

The derivations are in Mathematics and Algorithms, Section "Center of mass and
Jacobian time derivatives". The workspace overloads require valid poses for
the COM Jacobian and valid poses plus velocities for every derivative; a
valid joint-Jacobian cache is reused, and
`compute_jacobians_time_derivative` additionally caches $\dot s_k$.

### 5.6 Python bindings

The nanobind bindings in `python/` wrap the public scalar, packed-SIMD and CUDA APIs (not the detail core) and add
nothing to the mathematics: a binding normalizes NumPy dtype/layout, calls the same function the C++ users call,
and returns NumPy arrays. The core bindings deliberately do not validate array sizes, shapes, indices, or workspace
pairing on every call; callers must satisfy the same preconditions as C++ callers so the fast path stays fast. The
viewer binding is separate and may validate its scene/update inputs at its API boundary. The Python `Model` is the C++ model plus lazily created default workspaces that are
dropped when the model changes; batch functions use the library's robot-major layout (the batch is the first numpy
axis), reading inputs in place and returning views of the output buffers. `articulus.torch` takes the same `(batch, dims)` layout as tensors: on the CPU it reads their memory in place, and on CUDA it copies them into the batch's buffers on the device. Every algorithm exposed in C++ should get a Python binding and a pytest check (an identity or a finite
difference) in the same change; see `docs/python.md`. The CUDA extension (`articulus._cuda`) is separate so that a
base install never needs CUDA; it shares the `Model` type with `_core` through nanobind's type registry and links a
copy of the CUDA backend compiled with runtime validation (the production backend does not validate). Types that
the two extensions define privately must have distinct names (nanobind registers them by type name).

## 6. Why the implementation is shaped this way

This section records the alternatives that are tempting but intentionally not
used in the hot path.

### 6.1 Precompute structure instead of rediscovering it

**Naive approach:** walk parent pointers, rebuild coordinate offsets, classify
subspaces, and discover sparsity on every call.

**Articulus choice:** compute all of this while building `Model`. Every hot
loop receives integer offsets and arrays with stable lengths. This costs a
small amount of model memory and makes the per-call work proportional to the
actual recursion rather than to repeated metadata work.

### 6.2 Use a variant visitor instead of a public joint enum

**Naive approach:** expose a joint-type enum and keep a large switch statement
in every algorithm.

**Articulus choice:** `JointModel<T>` owns a closed `std::variant`; a visitor
implements pose, motion, subspace, integration, and difference. The public API
does not need a type switch, and adding a built-in joint produces compile-time
errors at the visitor sites that need updating. The tradeoff is that the set of
built-in joints is closed and template compilation is heavier.

### 6.3 Cache only the state that is reused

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

### 6.4 Keep spatial rotations as matrices in the hot path

**Naive approach:** carry quaternions through every spatial-vector action.

**Articulus choice:** compact configuration stores quaternions for SO(3)/SE(3),
then the joint/pose boundary produces `Mat3` rotations. Matrix-vector actions
are predictable and avoid normalization/product overhead in the repeated body
recursion. The representation is redundant but the operations are cheap; the
configuration representation remains compact where it matters.

### 6.5 Specialize structural zeros

**Naive approach:** use the generic axis-angle and full spatial-matrix path for
every one-DoF joint and every subspace dot product.

**Articulus choice:** model construction records `AxisKind` and
`SubspaceKind`. Exact principal-axis rotations use structural-zero formulas,
and purely angular or purely linear subspaces skip the zero half of products.
The condition is exact by design: approximate axes stay on the generic path so
the specialization cannot silently change the model.

### 6.6 Use a small joint solve rather than a general dense solve

**Naive approach:** assemble $M(q)$ and call a general-purpose matrix solver
for ABA every step.

**Articulus choice:** articulated-body elimination keeps the solve local to
each joint. The largest built-in joint has six tangent coordinates, so a fixed
small block and a Cholesky factor are enough. This removes an $n_v\times n_v$ matrix
allocation and turns a global solve into a tree recursion. It also gives the
inverse mass matrix a direct structured recursion.

### 6.7 Layout for the consumer that is actually fast

Jacobians are column-major because a column is a spatial motion and target
assembly writes/reads one joint coordinate at a time. Dense matrices are
row-major because callers commonly use them as ordinary `M[row * nv + column]`
arrays and the derivative kernels write dense rows. Every batch array a caller
sees is robot-major: environment `e`'s block is the single-robot array, at `e`
times its size,

```math
\mathrm{state}[e\,n+c],
\qquad 0\le c<n,\quad 0\le e<B,
```

the `(batch, dims)` layout of NumPy and framework tensors. The internal
workspaces keep the layouts that suit their loops: SIMD packs hold one
coordinate of `Width` robots in a register (loads and stores transpose a pack's
blocks), and CUDA scratch is environment-fastest so that neighbouring threads
access contiguous memory.

### 6.8 Share equations, specialize scheduling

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

* CRBA's ancestor-walk-versus-world-frame choice (`docs/benchmarks.md`, "CRBA"):
  the scalar/SIMD and CUDA recursions use different mathematical formulations
  of the same result, chosen per backend because the faster one measured
  differently on each.
* `negated_sparse_products` (the $\frac{da}{dx} = -M^{-1}\frac{d\tau}{dx}$ sparse chain-rule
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

## 7. Adding a new joint

A new joint is a model-level feature, not only a new `struct`. Use this order.

### Step 1: define the mathematical contract

Write down:

* configuration dimension and flat layout;
* tangent/velocity dimension and flat layout;
* pose $X_J(q)$;
* motion $S(q)\,v$ or constant subspace columns;
* neutral/identity representation;
* integration convention $q\,\exp(v\,dt)$ for group joints;
* difference convention $\log(q_{from}^{-1}q_{to})$;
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
joint table in `docs/core.md` and `docs/developers.md`.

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

## 8. Adding a new scalar algorithm

Use this pattern for a new algorithm that should share all backends.

1. Put the equation-level recursion in a new or existing
   `include/articulus/algorithm/detail/core/*.hpp` file. Make it a template
   over the smallest context interface it needs.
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
7. Add a short user-facing section to `docs/usage.md` and a deeper derivation
   or tradeoff section here.

The public wrapper should have the shape `model, workspace, inputs, outputs`.
Do not hide workspace ownership in a temporary object: that makes allocation
and cache reuse invisible to callers.

## 9. Adding SIMD support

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

## 10. Adding CUDA support

CUDA uses a host `Model<T>` copied into a `cuda::DeviceModel<T>`. The device
model owns device copies of all static arrays required by the core, including
precomputed ancestor/subtree lists. `cuda::Batch<T>` owns device state and
workspace; operations are asynchronous with respect to the supplied
`cudaStream_t` unless the caller synchronizes.

For a new CUDA algorithm:

1. add only the thin public declaration/wrapper in `algorithm/cuda/*.hpp`;
2. add the implementation and explicit `float`/`double` instantiations in
   `src/cuda/*.cu`;
3. ensure the device context has every pointer it needs and no host-only type;
4. reuse the core recursion instead of copying equations into the `.cu` file;
5. define where results live and add download/device-pointer accessors to the
   batch API; and
6. check stream ordering, launch configuration, zero-size models, and failure
   propagation.

Do not call host allocation, exceptions, iostreams, or non-device math from a
device path. Host wrappers may throw after checking CUDA status, but kernels
must leave an unambiguous result for the wrapper to report.

CUDA batch dimensions follow the same state layout as SIMD. This is a feature:
an application can choose a backend without rewriting its model or coordinate
packing code.

## 11. Storage and workspace rules

### 11.1 What belongs in `Model`

Put data in `Model` when it is constant for every evaluation of that model:

* topology and offsets;
* fixed transforms and physical inertias;
* joint subspaces and classifications;
* limits and descriptive metadata;
* frame descriptors; and
* sparsity/index tables.

Do not put current `q`, `v`, `a`, or algorithm outputs in the model. That would
prevent safe reuse across environments and make model sharing surprising.

### 11.2 What belongs in `Workspace`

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

### 11.3 Validity flags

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

### 11.4 Aliasing and ownership

Public raw pointers are deliberately lightweight. Unless an API explicitly
says otherwise, do not pass an output pointer that aliases an input buffer.
When runtime validation is disabled, capacity and aliasing cannot be checked;
trusted callers are responsible for satisfying the documented lengths.

Owning batch classes own their state and workspace. `BatchView` borrows state
buffers and may either own a workspace or borrow one supplied by the caller.
CUDA classes own device allocations and are non-copyable. Keep those ownership
rules visible in constructors and comments.

## 12. Error handling and validation

A top-level build compiles Articulus's own targets with `-Wall -Wextra` (`ARTICULUS_ENABLE_WARNINGS`, not passed on to
projects that include the headers). They must stay clean on GCC and Clang; CI sets `ARTICULUS_WARNINGS_AS_ERRORS=ON`.

The normal build favors speed. `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` adds
buffer, dimension, model/workspace pairing, enum, and finite-value checks to
public operations. Tests enable it so invalid-input behavior remains covered.

Use the taxonomy in [errors.md](errors.md):

* `std::invalid_argument` for malformed values, dimensions, or buffers;
* `std::out_of_range` for body/frame/name/index lookup failures;
* `std::logic_error` for invalid operation order or unavailable cached state;
* a documented dynamics failure for singular articulated inertia; and
* `std::runtime_error` for host-reported CUDA/optional backend failures.

Validation should happen at the public boundary, not inside the equation-level
inner loop. If a condition can be validated once at model or batch construction,
do that rather than checking it for every body and every environment.

When adding a pointer-based API, specify behavior for empty dimensions. The
project permits null pointers when the corresponding required length is zero;
non-empty inputs must be valid when validation is enabled.

## 13. Testing strategy

Run the smallest relevant layer first:

```sh
cmake -S . -B build-dev -DCMAKE_BUILD_TYPE=Debug \
  -DARTICULUS_ENABLE_RUNTIME_VALIDATION=ON
cmake --build build-dev
ctest --test-dir build-dev --output-on-failure
```

Useful test categories are:

* identity and round-trip tests for math/manifold operations;
* structural model tests for parent order, offsets, frames, and limits;
* scalar numerical tests against hand values or a trusted reference;
* finite-difference checks for derivatives;
* allocation tests around the first call after workspace construction;
* scalar/SIMD/CUDA agreement tests using the same model and state layout; and
* optional Pinocchio comparisons, remembering that fixed-joint merging and
  floating-base choices must match before numerical differences are meaningful.

For changes to a hot loop, add or update a benchmark only after correctness
tests pass. Benchmark changes belong with their methodology and should not be
used as a substitute for a regression test. A new benchmark row goes in the
family source of its algorithm on every backend it runs on
([`benchmarks/README.md`](../benchmarks/README.md)); give it the same algorithm
name on every backend and a checksum of robot 0's whole output computed from the
shared states, so `make_tables.py` can verify that the backends compute the same
thing, and run `ctest -L benchmark` before publishing. Keep generated benchmark results
and unrelated working-tree changes intact when working on documentation or
algorithm code.

## 14. Documentation workflow

Public declarations use Doxygen comments in the headers. Comments should state
the contract that a caller needs:

* what the operation computes;
* coordinate/frame/storage conventions;
* input and output sizes and layouts;
* cache preconditions or side effects;
* ownership and synchronization; and
* exceptional or singular cases.

Avoid repeating implementation line-by-line in a public comment. Put derivation,
complexity, and rationale in this guide or in `core.md`, then link to it from
the API comment. Private implementation comments should explain why a fast path
is valid, what invariant it relies on, or what numerical cancellation it avoids.

The repository includes `docs/Doxyfile`. With Doxygen installed:

```sh
doxygen docs/Doxyfile
python3 scripts/doxygen/build_search_index.py docs/api/xml docs/api/html
```

(or build the `articulus_docs` CMake target with `-DARTICULUS_BUILD_DOCS=ON`, which runs
both steps, after building the PDF documents below). This writes HTML and XML below `docs/api/`, which is ignored as a generated
artifact. The HTML uses the vendored [Doxygen Awesome](https://github.com/jothepro/doxygen-awesome-css)
theme (`docs/doxygen/awesome/`, MIT) plus `docs/doxygen/articulus-theme.css`.

The two PDF documents (`articulus_math.pdf`, `articulus_implementation.pdf`) live next to their
sources in `docs/`. Configure with `-DARTICULUS_BUILD_DOCS=ON` and build the `articulus_pdfs` target (it
needs `latexmk` and `biber`, and builds the math document first because the implementation guide reads
its `.aux` file for references), and `articulus_docs_check` to run `scripts/check_docs.py`. That script
fails if the math document names code, if the implementation guide names code or a file that no longer
exists, or if an `@guide` citation names a heading that does not exist. Run it after renaming anything.

The search box is not Doxygen's: Doxygen lists every overload and member alphabetically, so a
query like `aba` buries the documented routine. `build_search_index.py` reads the XML and writes
one entry per qualified name (overloads and explicit specializations collapsed, linked to the
best-documented overload); `docs/doxygen/articulus-search.js` ranks by name match, symbol kind,
namespace (`articulus::` before `simd`/`cuda` before class members) and documentation. Press `/`
to focus it. Without the second step the search box shows no results, so always run both. The API reference includes public headers and the Markdown guides;
private `detail` headers are excluded from the navigation. Doxygen is the
lowest-friction generator for this C++17, template-heavy header API because it
can consume comments without requiring a separate binding layer.

### 14.1 Documenting the API

The Doxyfile defines aliases so every algorithm entry point carries the same
sections. Use them in this order after the `@brief`/`@param` block:

| Alias | Content |
| --- | --- |
| <tt>\@math</tt> | The equations the routine evaluates (Doxygen `\f$...\f$` / `\f[...\f]`). |
| <tt>\@frames</tt> | Frame, sign, and coordinate conventions of inputs and outputs. |
| <tt>\@impl</tt> | Short implementation notes: pass structure, scratch, why a fast path is valid. |
| <tt>\@complexity</tt> | Cost in bodies, `nv`, and depth. |
| <tt>\@hint</tt> | Practical advice: preconditions, when to prefer another routine. |
| <tt>\@layout</tt> | Array shapes and strides (e.g. robot-major, column-major per robot). |
| <tt>\@failure</tt> | What happens on singular input; note what is gated by `ARTICULUS_ENABLE_RUNTIME_VALIDATION`. |
| <tt>\@guide{math,Section "..."}</tt> | Link to a section of `articulus_math.pdf` (`implementation` for `articulus_implementation.pdf`). `scripts/check_docs.py` checks the title. |

Backend overloads (SIMD/CUDA) should carry the layout and failure notes and
point to the scalar routine with `@see` for the derivation instead of
repeating it. Markdown files should use GitHub-compatible math delimiters:
`$...$` for ordinary inline expressions, `$`...`$` when Markdown punctuation
would be ambiguous, and fenced `math` blocks for display equations. The filter
in `scripts/doxygen/md_math_filter.py` converts these forms for Doxygen.

Math has two deliberately different delimiter conventions. GitHub-compatible
Markdown uses `$...$` or `$`...`$` for inline expressions and fenced `math`
blocks for display equations. Doxygen comments use Doxygen's LaTeX
form: `\f$...\f$` inline and `\f[...\f]` for display equations. Keeping the
delimiters appropriate to each renderer lets the same mathematical conventions
survive both source review and the generated API reference.

When a GitHub equation contains a matrix, write a row break as four
backslashes in the Markdown source. GitHub's Markdown pass consumes one level
of escaping before MathJax receives the expression.

Alternatives are useful in different situations:

* **Doxygen + Sphinx/Breathe** gives the best single site when the project
  eventually needs versioned narrative docs, search, and cross-references.
  Doxygen supplies the C++ model; Sphinx owns the prose and navigation.
* **clang-doc** is a good lightweight option when the project wants compiler
  AST output and Markdown/YAML/HTML, but its presentation and template-heavy
  cross-references are less mature for this API.
* **Natural Docs** can work for prose-first projects, but it would introduce a
  second comment vocabulary without a clear benefit here.

The current recommendation is to keep Doxygen comments as the source for API
contracts, keep this Markdown guide as the source for theory and architecture,
and add Sphinx/Breathe only when a hosted multi-page documentation site is
needed.

## 15. Review checklist for implementation changes

Before merging a change, answer these questions in the review description:

1. Which invariant or public contract changed?
2. Is the mathematical frame/trivialization convention explicit?
3. Does the change preserve `nq` versus `nv` correctness?
4. Does it preserve model/workspace ownership and cache invalidation?
5. Does the shared core still serve scalar, SIMD, and CUDA, or is the backend
   difference intentional and documented?
6. Does the hot path allocate, branch on metadata, or rediscover topology?
7. Are row/column and batch strides documented and tested?
8. Are validation-on and validation-off builds both meaningful?
9. Are singular, empty, zero-DoF, and null-for-empty cases covered?
10. Were API comments, `core.md`, `usage.md`, and this guide updated where the
    behavior is visible to developers?

The best Articulus changes leave the next contributor with fewer assumptions
to reconstruct: the equation is in the shared core, the storage choice is
documented, the optimization has a reason, and the test demonstrates the
contract.
