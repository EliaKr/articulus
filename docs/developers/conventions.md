# Conventions

## Model invariants and coordinate layouts

### Body numbering

Body zero is the fixed universe. `Model::add_root()` creates it. A free-floating
model still has body zero and adds its physical SE(3) base at body one through
`Model::add_free_floating_base()`.

Bodies are appended in topological order: a parent must already exist when a
child is added, so `parent[child] < child`. This removes a topological sort
from every algorithm and makes forward and reverse sweeps simple integer
loops. Do not add an API that silently reorders bodies without also updating
every body-aligned array, frame parent, and external-force convention.

### `q`, `v`, `a`, and `tau`

Each joint contributes a configuration dimension $n_q$ and a tangent
dimension $n_v$. The model concatenates those dimensions in body insertion
order. The configuration offset is `q_index[body]`; the tangent offset is
`v_index[body]`. Fixed joints have offset `-1`. Acceleration uses exactly the
tangent layout, and generalized force/torque uses the same $n_v$ ordering.

The built-in layouts are:

| Joint | $\boldsymbol{q}$ | $\boldsymbol{v}$ / $\boldsymbol{a}$ | $(n_q, n_v)$ |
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
must use the model's offsets rather than assuming $\boldsymbol{q}$ and $\boldsymbol{v}$ have matching
indices.

### Frames are not bodies

`Model::add_frame()` registers a fixed frame attached to a body. A frame adds
no coordinates, no inertia, and no recursion node. It exists to name a useful
pose, velocity, acceleration, or Jacobian target. Its transform is applied
after body propagation. This is why a robot with many sensor/contact frames
does not become a larger articulated system.

### Metadata is descriptive

Joint limits, effort limits, and raw URDF `<dynamics>` tags are stored as model
metadata in `joint_info()` and are not applied automatically by kinematics or
dynamics. Joint-space dynamics (armature, viscous damping, and Coulomb friction)
take effect in RNEA, ABA, CRBA, inverse mass matrix, and their derivatives only
when explicitly configured on the model (via `with_armature`, `with_damping`,
`with_friction`, or `with_joint_info_dynamics()`) or uploaded per robot on a
batch. Mimic joints are a structural constraint (see [Mimic joints](#mimic-joints)).
Position/effort limits and contact constraints are enforced only by explicit
constraint or simulation APIs.

### Mimic joints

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
  regardless of `nmimic` (see [Mimic joints](../concepts/mimic.md)).
- **Reduced dynamics.** Kinematics, RNEA and Jacobians evaluate the mimic body
  at implied $(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})$ and project torque with $\tau_s \mathrel{+}= \kappa \boldsymbol{\mathcal{S}}_m^{\mathsf T} \boldsymbol{\mathcal{F}}_m$. ABA and $\boldsymbol{M}^{-1}$
  use constraint embedding (cluster =
  source + followers, open variable carried to the LCA). CRBA and the
  derivatives run on the independent-joint *tree* model
  (`Model::independent_copy`, `tree_coordinate_map`) and project with $\boldsymbol{G}$.
- **Extending.** A new algorithm needs a mimic story: fuse it into the
  recursion, or run on the tree model and project. Add a parity test against
  `independent_copy` (see `tests/core/mimic_tests.cpp`), and a `mimic<...>` case
  in the algorithm's SIMD/CUDA family on the shared mimic model
  (`tests/support/simd_mimic_model.hpp`, `tests/support/cuda_mimic_batch.hpp`).

Full derivations, backend table, and cost measurements are in the
[Implementation guide](../articulus_implementation.pdf), [Implementation notes](internals.md#mimic-joints-on-the-backends),
and [Mimic joints](../concepts/mimic.md).

## Mathematical and representation conventions

### Poses and frames

`SE3` stores the pose ${}^{P}\!\boldsymbol{T}_C$ mapping a point from child frame $C$ to
parent frame $P$:

$$
{}^{P}\!\boldsymbol{x} = {}^{P}\!\boldsymbol{R}_C\,{}^{C}\!\boldsymbol{x}
  + {}^{P}\!\boldsymbol{t}_C.
$$

Here $P$ and $C$ are explicit parent and child frame labels. A vector
superscript identifies the frame in which it is expressed. Thus
${}^{C}\!\boldsymbol{\omega}={}^{C}\!\boldsymbol{R}_P\,{}^{P}\!\boldsymbol{\omega}$ maps
parent-expressed angular velocity components into child components.

Body poses in the workspace use the world/universe as the parent of body zero.
`SpatialTransform` stores the corresponding adjoint motion action
$\operatorname{Ad}_{{}^{C}\!\boldsymbol{T}_P}$, with ${}^{C}\!\boldsymbol{R}_P=({}^{P}\!\boldsymbol{R}_C)^{\mathsf T}$ and
${}^{P}\!\boldsymbol{r}_C={}^{P}\!\boldsymbol{t}_C$. It maps a parent-expressed spatial
motion to child coordinates:

$$
{}^{C}\!\boldsymbol{\omega}
  = {}^{C}\!\boldsymbol{R}_P\,{}^{P}\!\boldsymbol{\omega}, \qquad
{}^{C}\!\boldsymbol{\nu}
  = {}^{C}\!\boldsymbol{R}_P
    \left({}^{P}\!\boldsymbol{\nu}
      - {}^{P}\!\boldsymbol{r}_C\times{}^{P}\!\boldsymbol{\omega}\right).
$$

The inverse operation and the dual force mapping are implemented alongside the
transform. Do not replace one with an intuitively similar point-transform
formula: motion transforms and force transforms have different translation
terms.

All spatial vectors are angular-first:

$$
\boldsymbol{\mathcal{V}}=\begin{bmatrix}\boldsymbol{\omega} \\ \boldsymbol{\nu}\end{bmatrix}, \qquad
\boldsymbol{\mathcal{F}}=\begin{bmatrix}\boldsymbol{n} \\ \boldsymbol{f}\end{bmatrix}.
$$

The same ordering is used by twists and Jacobian rows. A body or frame
Jacobian is $6\times n_v$, column-major: rows 0--2 are angular and rows
3--5 are linear. Dense mass and derivative matrices are $n_v\times n_v$,
row-major.

`ReferenceFrame::Local` means axes and components are expressed in the target
body/frame coordinates. `ReferenceFrame::LocalWorldAligned` rotates the components to
world axes while keeping the value at the target origin. `ReferenceFrame::World` also moves
the value to the world origin: with target pose $(\boldsymbol{R},\boldsymbol{r})$ the linear part becomes
$\boldsymbol{R}\boldsymbol{\nu} + \boldsymbol{r}\times \boldsymbol{R}\boldsymbol{\omega}$, the velocity (or acceleration) of the target-fixed point currently at
the world origin. For Jacobians, `World` columns are the world-origin joint columns.

### Manifolds and trivialization

Group composition is ordinary left-to-right composition. The difference from
$\boldsymbol{q}_{from}$ to $\boldsymbol{q}_{to}$ is:

$$
\Delta = \boldsymbol{q}_{from}^{-1}\boldsymbol{q}_{to},
\qquad
\boldsymbol{v} = \log(\Delta).
$$

and the logarithm of $\Delta$ is returned in the joint tangent layout.

Integration uses a right/body-local increment for group-valued joints:

$$
\boldsymbol{q}_{next} = \boldsymbol{q}\,\exp(\boldsymbol{v}\,dt).
$$

This convention is not interchangeable with $\exp(\boldsymbol{v}\,dt)\boldsymbol{q}$; it determines the
coordinate frame of derivatives and the meaning of an angular tangent. New
manifold code must preserve this convention in scalar, SIMD, and CUDA paths.

Revolute joints are unwrapped Euclidean scalars. Continuous rotation and SO(2)
coordinates are principal angles in $[-\pi, \pi]$. SO(3) and SE(3) use unit
quaternions in $[w, x, y, z]$ order. Quaternion sign is not a physical state:
$\boldsymbol{q}$ and $-\boldsymbol{q}$ represent the same rotation, but integration preserves the local
representative so a trajectory does not flip signs merely because it crossed a
conversion boundary.

For SE(2) and SE(3), translation is coupled to rotation by the group Jacobian.
Do not integrate the translation as an ordinary $\boldsymbol{r} \mathrel{+}= \boldsymbol{\nu}\,dt$ unless the
joint is explicitly Euclidean. The half-angle formulas and Taylor branches in
the manifold implementation avoid cancellation in $1-\cos(\theta)$ near the
identity and are required for float, SIMD, and CUDA agreement.

### Kinematics recursion

For body $i$, let $\pi(i)$ denote its parent body and $\boldsymbol{T}_i = {}^{i}\!\boldsymbol{T}_{\pi(i)}$.
The adjoint $\operatorname{Ad}_{\boldsymbol{T}_i}$ maps parent-body motion components into child-body
components. The fixed placement and the joint motion compose as follows, where $i'$ is the
body frame at zero joint configuration:

$$
\operatorname{Ad}_{\boldsymbol{T}_i}
  = \operatorname{Ad}_{{}^{i}\!\boldsymbol{T}^{J}_{i'}(\boldsymbol{q}_i)}\,\operatorname{Ad}_{{}^{i'}\!\boldsymbol{T}_{\pi(i)}^{\mathrm{tree}}},
$$

$$
{}^{i}\!\boldsymbol{\mathcal{V}}_i=\operatorname{Ad}_{\boldsymbol{T}_i}\,{}^{\pi(i)}\!\boldsymbol{\mathcal{V}}_{\pi(i)}
  +\boldsymbol{\mathcal{S}}_i\,\boldsymbol{v}_i,
\qquad
{}^{i}\!\boldsymbol{\mathcal{A}}_i=\operatorname{Ad}_{\boldsymbol{T}_i}\,{}^{\pi(i)}\!\boldsymbol{\mathcal{A}}_{\pi(i)}
  +\boldsymbol{\mathcal{S}}_i\,\boldsymbol{a}_i+{}^{i}\!\boldsymbol{\mathcal{C}}_i.
$$

The root acceleration is chosen so that gravity appears as the usual inertial
acceleration term; in the implementation it is the spatial motion with zero
angular part and `-gravity` linear part. The exact sign is validated by the
RNEA/ABA tests and should not be changed locally in only one algorithm.

RNEA then computes, in a forward and reverse sweep:

$$
{}^{i}\!\boldsymbol{\mathcal{F}}_i={}^{i}\!\boldsymbol{\mathcal{I}}_i\,{}^{i}\!\boldsymbol{\mathcal{A}}_i
  +{}^{i}\!\boldsymbol{\mathcal{V}}_i\times^*({}^{i}\!\boldsymbol{\mathcal{I}}_i\,{}^{i}\!\boldsymbol{\mathcal{V}}_i)
  -{}^{i}\!\boldsymbol{\mathcal{F}}_i^{\mathrm{ext}},
\qquad
\boldsymbol{\tau}_i=\boldsymbol{\mathcal{S}}_i^{\mathsf T}\,{}^{i}\!\boldsymbol{\mathcal{F}}_i,
\qquad
{}^{\pi(i)}\!\boldsymbol{\mathcal{F}}_{\pi(i)}\mathrel{+}=
  \operatorname{Ad}_{\boldsymbol{T}_i}^{\mathsf T}\,{}^{i}\!\boldsymbol{\mathcal{F}}_i.
$$

ABA computes the inverse relation without forming a dense mass matrix. It
reduces each body's articulated inertia, forms the joint-space block $\boldsymbol{D}$, and
propagates the acceleration solution forward. One-DoF joints use a scalar
inverse; multi-DoF joints use a small Cholesky factor (at most 6 by 6).

CRBA computes $\boldsymbol{M}(\boldsymbol{q})$ by composite inertias and subtree column propagation. It
is dense in its output, but the recursion exploits the tree: a body contributes
only to its own subtree and ancestors. The inverse mass matrix is not obtained
by factoring the dense CRBA result; its dedicated Featherstone recursion is
faster and preserves the articulated-body structure.

### Derivatives

RNEA derivatives are closed-form analytical derivatives, not finite differences
or automatic differentiation. The derivative with respect to configuration is
taken along the same local tangent directions used by $\boldsymbol{v}$. Consequently the
outputs are $n_v\times n_v$, even for quaternion or SE(3) joints with
$n_q\ne n_v$.

ABA derivatives use the identity:

$$
\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{\tau}}=\boldsymbol{M}^{-1},\qquad
\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{q}}=-\boldsymbol{M}^{-1}\frac{\partial\boldsymbol{\tau}}{\partial \boldsymbol{q}},
\qquad
\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{v}}=-\boldsymbol{M}^{-1}\frac{\partial\boldsymbol{\tau}}{\partial \boldsymbol{v}}.
$$

but evaluate the RNEA derivatives at the acceleration produced by the given
$\left[\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}\right]$. The implementation fuses the primal ABA, derivative quantities,
and inverse-mass work so callers requesting the primal acceleration do not pay
for a second independent traversal.

### Center of mass and Jacobian time derivatives

All quantities in this subsection use world axes unless a target frame is shown.
The universe (body $0$) is fixed and contributes no mass. For body $i$, the
world position of its link COM is

$$
\boldsymbol{x}_i = {}^{W}\!\boldsymbol{t}_i + {}^{W}\!\boldsymbol{R}_i \boldsymbol{c}_i,
\qquad
m_{\mathrm{tot}} = \sum_{i \ge 1} m_i,
\qquad
\boldsymbol{x}_{\mathrm{com}} = \frac{1}{m_{\mathrm{tot}}}\sum_{i \ge 1} m_i \boldsymbol{x}_i.
$$

The state pass in `core/center_of_mass.hpp` computes the corresponding velocity
and *classical* acceleration by rotating each body's point velocity and point
acceleration into the world frame before taking the mass-weighted mean. It does
not use the spatial acceleration directly and does not add a gravity offset.

For a joint column of body $j$, let

$$
\boldsymbol{\mathcal{S}}_k = (\boldsymbol{\omega}_k, \boldsymbol{\nu}_{0,k}),
\qquad
m_j = \sum_{i \in \mathrm{sub}(j)}m_i,
\qquad
\boldsymbol{h}_j = \sum_{i \in \mathrm{sub}(j)}m_i \boldsymbol{x}_i.
$$

Because that column moves every point in the subtree,

$$
\boldsymbol{J}_{\mathrm{com},k}
  = \frac{m_j \boldsymbol{\nu}_{0,k} + \boldsymbol{\omega}_k \times \boldsymbol{h}_j}{m_{\mathrm{tot}}}.
$$

The implementation obtains $m_j$ and $\boldsymbol{h}_j$ in one reverse body pass, then
assembles the $3 \times n_v$ column-major output. Mimic-body columns are
multiplied by the mimic multiplier and accumulated into the source column.

For the time derivative, a world-origin joint column moves according to

$$
\dot{\boldsymbol{\mathcal{S}}}_k = \boldsymbol{\mathcal{V}}_j \times \boldsymbol{\mathcal{S}}_k,
\qquad
\dot{\boldsymbol{h}}_j = \sum_{i \in \mathrm{sub}(j)}m_i\dot{\boldsymbol{x}}_i,
$$

so the assembled COM-Jacobian derivative is

$$
\dot{\boldsymbol{J}}_{\mathrm{com},k}
 = \frac{m_j\dot{\boldsymbol{\nu}}_{0,k} + \dot{\boldsymbol{\omega}}_k \times \boldsymbol{h}_j
    + \boldsymbol{\omega}_k \times \dot{\boldsymbol{h}}_j}{m_{\mathrm{tot}}}.
$$

`subtree_moment_rate` stores $\dot{\boldsymbol{h}}_j$; `world_column_rate` either reads
the cached rate or evaluates $\boldsymbol{\mathcal{V}}_j \times \boldsymbol{\mathcal{S}}_k$. Thus the code implements

$$
\ddot{\boldsymbol{x}}_{\mathrm{com}}
 = \boldsymbol{J}_{\mathrm{com}}\boldsymbol{a} + \dot{\boldsymbol{J}}_{\mathrm{com}}\boldsymbol{v}.
$$

For body and frame Jacobians, `core/jacobian_time_derivative.hpp` uses the
same world column rate and then differentiates the selected reference
convention. With target origin $\boldsymbol{r}_T$ and target world-origin velocity
$\boldsymbol{\mathcal{V}}_T=(\boldsymbol{\omega}_T,\boldsymbol{\nu}_T)$:

$$
\begin{aligned}
\text{World:}\quad &\dot{\boldsymbol{J}}_k = \dot{\boldsymbol{\mathcal{S}}}_k,\\
\text{LocalWorldAligned:}\quad
 &\boldsymbol{J}_k = (\boldsymbol{\omega}_k, \boldsymbol{\nu}_{0,k}+\boldsymbol{\omega}_k\times \boldsymbol{r}_T),\\
 &\dot{\boldsymbol{J}}_k = (\dot{\boldsymbol{\omega}}_k,
      \dot{\boldsymbol{\nu}}_{0,k}+\dot{\boldsymbol{\omega}}_k\times \boldsymbol{r}_T
      +\boldsymbol{\omega}_k\times\dot{\boldsymbol{r}}_T),\\
 &\dot{\boldsymbol{r}}_T = \boldsymbol{\nu}_T+\boldsymbol{\omega}_T\times \boldsymbol{r}_T,\\
\text{Local:}\quad
 &\boldsymbol{J}_k^T = \operatorname{Ad}_{{}^{T}\!\boldsymbol{T}_W}\boldsymbol{\mathcal{S}}_k,\\
 &\dot{\boldsymbol{J}}_k^T = \operatorname{Ad}_{{}^{T}\!\boldsymbol{T}_W}\dot{\boldsymbol{\mathcal{S}}}_k
      - {}^{T}\!\boldsymbol{\mathcal{V}}_T\times \boldsymbol{J}_k^T
    = ({}^{T}\!\boldsymbol{\mathcal{V}}_j-{}^{T}\!\boldsymbol{\mathcal{V}}_T)\times \boldsymbol{J}_k^T.
\end{aligned}
$$

Here ${}^{T}\!\boldsymbol{\mathcal{V}}_T$ is the target velocity *at the target origin and expressed
in target axes*. In the implementation it is `target_velocity_local`, obtained
by applying the world-to-target spatial transform to the target body's
world-origin velocity; it is not merely a rotation of the linear component.
All three conventions satisfy $d(\boldsymbol{J}\boldsymbol{v})/dt = \boldsymbol{J}\boldsymbol{a}+\dot{\boldsymbol{J}}\boldsymbol{v}$.

The derivations are in Mathematics and Algorithms, Sections "Center of mass" and
"Jacobian time derivatives". The workspace overloads require valid poses for
the COM Jacobian and valid poses plus velocities for every derivative; a
valid joint-Jacobian cache is reused, and
`compute_jacobians_time_derivative` additionally caches $\dot{\boldsymbol{\mathcal{S}}}_k$.

### Python bindings

The nanobind bindings in `python/` wrap the public scalar, packed-SIMD and CUDA APIs (not the detail core) and add
nothing to the mathematics: a binding normalizes NumPy dtype/layout, calls the same function the C++ users call,
and returns NumPy arrays. The core bindings deliberately do not validate array sizes, shapes, indices, or workspace
pairing on every call; callers must satisfy the same preconditions as C++ callers so the fast path stays fast. The
viewer binding is separate and may validate its scene/update inputs at its API boundary. The Python `Model` is the C++ model plus lazily created default workspaces that are
dropped when the model changes; batch functions use the library's robot-major layout (the batch is the first numpy
axis), reading inputs in place and returning views of the output buffers. `articulus.torch` takes the same `(batch, dims)` layout as tensors: on the CPU it reads their memory in place, and on CUDA it binds them to the batch's arrays (`Batch.bind`), so the calls read and write them in place. Every algorithm exposed in C++ should get a Python binding and a pytest check (an identity or a finite
difference) in the same change; see [Python bindings](../guides/python.md). The CUDA extension (`articulus._cuda`) is separate so that a
base install never needs CUDA; it shares the `Model` type with `_core` through nanobind's type registry and links
`articulus_cuda` directly. Types that
the two extensions define privately must have distinct names (nanobind registers them by type name).
