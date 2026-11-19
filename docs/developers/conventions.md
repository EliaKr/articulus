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

### Frames are not bodies

`Model::add_frame()` registers a fixed frame attached to a body. A frame adds
no coordinates, no inertia, and no recursion node. It exists to name a useful
pose, velocity, acceleration, or Jacobian target. Its transform is applied
after body propagation. This is why a robot with many sensor/contact frames
does not become a larger articulated system.

### Metadata is descriptive

Joint limits, damping, friction, and effort limits are stored as model
metadata. The current kinematics and dynamics algorithms do not apply damping,
friction, limits, or contact constraints automatically. (Mimic joints are the
exception: they are a structural constraint, see section 4.5.) A
controller or simulation layer must apply those effects explicitly. If a new
algorithm changes this policy, it needs a new documented API rather than
silently changing RNEA or ABA.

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
Guide (developer guide, "Mimic joints") and [Mimic joints](../concepts/mimic.md).

## Mathematical and representation conventions

### Poses and frames

`SE3` stores the pose ${}^{P}\!T_C$ mapping a point from child frame $C$ to
parent frame $P$:

$$
{}^{P}\!\mathbf{x} = {}^{P}\!R_C\,{}^{C}\!\mathbf{x}
  + {}^{P}\!\mathbf{t}_C.
$$

Here $P$ and $C$ are explicit parent and child frame labels. A vector
superscript identifies the frame in which it is expressed. Thus
${}^{C}\!\boldsymbol{\omega}={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}$ maps
parent-expressed angular velocity components into child components.

Body poses in the workspace use the world/universe as the parent of body zero.
`SpatialTransform` stores the corresponding motion transform
${}^{C}\!X_P$, with ${}^{C}\!R_P=({}^{P}\!R_C)^T$ and
${}^{P}\!r_C={}^{P}\!t_C$. It maps a parent-expressed spatial
motion to child coordinates:

$$
{}^{C}\!\boldsymbol{\omega}
  = {}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}, \qquad
{}^{C}\!\mathbf{v}
  = {}^{C}\!R_P
    \left({}^{P}\!\mathbf{v}
      - {}^{P}\!r_C\times{}^{P}\!\boldsymbol{\omega}\right).
$$

The inverse operation and the dual force mapping are implemented alongside the
transform. Do not replace one with an intuitively similar point-transform
formula: motion transforms and force transforms have different translation
terms.

All spatial vectors are angular-first:

$$
\mathcal{V}=\begin{bmatrix}\omega \\\\ v\end{bmatrix}, \qquad
\mathcal{F}=\begin{bmatrix}n \\\\ f\end{bmatrix}.
$$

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

### Manifolds and trivialization

Group composition is ordinary left-to-right composition. The difference from
$q_{from}$ to $q_{to}$ is:

$$
\Delta = q_{from}^{-1}q_{to},
\qquad
v = \log(\Delta).
$$

and the logarithm of $\Delta$ is returned in the joint tangent layout.

Integration uses a right/body-local increment for group-valued joints:

$$
q_{next} = q\,\exp(v\,dt).
$$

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

### Kinematics recursion

For body $i$, let $p(i)$ denote its parent body. The motion transform
${}^{i}\!X_{p(i)}$ maps parent-body motion components into child-body
components. The fixed placement and the joint motion compose as follows, where $i'$ is the
body frame at zero joint configuration:

$$
{}^{i}\!X_{p(i)}
  = {}^{i}\!X^{J}_{i'}(q_i)\,{}^{i'}\!X_{p(i)}^{tree},
$$
$$
{}^{i}\!V_i={}^{i}\!X_{p(i)}\,{}^{p(i)}\!V_{p(i)}
  +S_i\,\dot q_i,
\qquad
{}^{i}\!A_i={}^{i}\!X_{p(i)}\,{}^{p(i)}\!A_{p(i)}
  +S_i\,\ddot q_i+{}^{i}\!c_i.
$$

The root acceleration is chosen so that gravity appears as the usual inertial
acceleration term; in the implementation it is the spatial motion with zero
angular part and `-gravity` linear part. The exact sign is validated by the
RNEA/ABA tests and should not be changed locally in only one algorithm.

RNEA then computes, in a forward and reverse sweep:

$$
{}^{i}\!F_i={}^{i}\!I_i\,{}^{i}\!A_i
  +{}^{i}\!V_i\times^*({}^{i}\!I_i\,{}^{i}\!V_i)
  -{}^{i}\!F_i^{ext},
\qquad
\tau_i=S_i^T{}^{i}\!F_i,
\qquad
{}^{p(i)}\!F_{p(i)}\mathrel{+}
  =({}^{i}\!X_{p(i)})^T{}^{i}\!F_i.
$$

ABA computes the inverse relation without forming a dense mass matrix. It
reduces each body's articulated inertia, forms the joint-space block $D$, and
propagates the acceleration solution forward. One-DoF joints use a scalar
inverse; multi-DoF joints use a small Cholesky factor (at most 6 by 6).

CRBA computes $M(q)$ by composite inertias and subtree column propagation. It
is dense in its output, but the recursion exploits the tree: a body contributes
only to its own subtree and ancestors. The inverse mass matrix is not obtained
by factoring the dense CRBA result; its dedicated Featherstone recursion is
faster and preserves the articulated-body structure.

### Derivatives

RNEA derivatives are closed-form analytical derivatives, not finite differences
or automatic differentiation. The derivative with respect to configuration is
taken along the same local tangent directions used by $v$. Consequently the
outputs are $n_v\times n_v$, even for quaternion or SE(3) joints with
$n_q\ne n_v$.

ABA derivatives use the identity:

$$
\frac{\partial a}{\partial \tau}=M^{-1},\qquad
\frac{\partial a}{\partial q}=-M^{-1}\frac{\partial\tau}{\partial q},
\qquad
\frac{\partial a}{\partial v}=-M^{-1}\frac{\partial\tau}{\partial v}.
$$

but evaluate the RNEA derivatives at the acceleration produced by the given
$\left[q, v, \tau\right]$. The implementation fuses the primal ABA, derivative quantities,
and inverse-mass work so callers requesting the primal acceleration do not pay
for a second independent traversal.

### Center of mass and Jacobian time derivatives

All quantities in this subsection use world axes unless a target frame is shown.
The universe (body $0$) is fixed and contributes no mass. For body $i$, the
world position of its link COM is

$$
p_i = {}^{W}\!t_i + {}^{W}\!R_i c_i,
\qquad
M = \sum_{i \ge 1} m_i,
\qquad
p_{\mathrm{com}} = \frac{1}{M}\sum_{i \ge 1} m_i p_i.
$$

The state pass in `core/center_of_mass.hpp` computes the corresponding velocity
and *classical* acceleration by rotating each body's point velocity and point
acceleration into the world frame before taking the mass-weighted mean. It does
not use the spatial acceleration directly and does not add a gravity offset.

For a joint column of body $j$, let

$$
s_k = (\omega_k, v_{0,k}),
\qquad
m_j = \sum_{i \in \mathrm{sub}(j)}m_i,
\qquad
\mu_j = \sum_{i \in \mathrm{sub}(j)}m_i p_i.
$$

Because that column moves every point in the subtree,

$$
J_{\mathrm{com},k}
  = \frac{m_j v_{0,k} + \omega_k \times \mu_j}{M}.
$$

The implementation obtains $m_j$ and $\mu_j$ in one reverse body pass, then
assembles the $3 \times n_v$ column-major output. Mimic-body columns are
multiplied by the mimic multiplier and accumulated into the source column.

For the time derivative, a world-origin joint column moves according to

$$
\dot{s}_k = V_j \times s_k,
\qquad
\dot{\mu}_j = \sum_{i \in \mathrm{sub}(j)}m_i\dot p_i,
$$

so the assembled COM-Jacobian derivative is

$$
\dot J_{\mathrm{com},k}
 = \frac{m_j\dot v_{0,k} + \dot\omega_k \times \mu_j
    + \omega_k \times \dot\mu_j}{M}.
$$

`subtree_moment_rate` stores $\dot\mu_j$; `world_column_rate` either reads
the cached rate or evaluates $V_j \times s_k$. Thus the code implements

$$
\ddot p_{\mathrm{com}}
 = J_{\mathrm{com}}a + \dot J_{\mathrm{com}}v.
$$

For body and frame Jacobians, `core/jacobian_time_derivative.hpp` uses the
same world column rate and then differentiates the selected reference
convention. With target origin $p_T$ and target world-origin velocity
$V_T=(\omega_T,v_T)$:

$$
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
$$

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

### Python bindings

The nanobind bindings in `python/` wrap the public scalar, packed-SIMD and CUDA APIs (not the detail core) and add
nothing to the mathematics: a binding normalizes NumPy dtype/layout, calls the same function the C++ users call,
and returns NumPy arrays. The core bindings deliberately do not validate array sizes, shapes, indices, or workspace
pairing on every call; callers must satisfy the same preconditions as C++ callers so the fast path stays fast. The
viewer binding is separate and may validate its scene/update inputs at its API boundary. The Python `Model` is the C++ model plus lazily created default workspaces that are
dropped when the model changes; batch functions use the library's robot-major layout (the batch is the first numpy
axis), reading inputs in place and returning views of the output buffers. `articulus.torch` takes the same `(batch, dims)` layout as tensors: on the CPU it reads their memory in place, and on CUDA it binds them to the batch's arrays (`Batch.bind`), so the calls read and write them in place. Every algorithm exposed in C++ should get a Python binding and a pytest check (an identity or a finite
difference) in the same change; see `docs/python.md`. The CUDA extension (`articulus._cuda`) is separate so that a
base install never needs CUDA; it shares the `Model` type with `_core` through nanobind's type registry and links a
copy of the CUDA backend compiled with runtime validation (the production backend does not validate). Types that
the two extensions define privately must have distinct names (nanobind registers them by type name).
