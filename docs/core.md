# Articulus core implementation

This document describes the implementation and contracts that currently make up
the public core. It is deliberately more precise than the README: the
layouts and frame directions below are part of the API and should be treated as
stable until a deliberate versioned change is made.

## Design boundary

The `articulus` target is an interface/header-only target. It contains the
fixed-size math, Lie-group, spatial, model, workspace, and CPU algorithm code.
The default scalar path does not include Eigen, TinyXML2, Pinocchio, Boost, or
any other third-party header or library. When enabled, CPU SIMD builds add a
private static SLEEF wrapper and link SLEEF through the build graph. SLEEF
headers and types are not exposed by the Articulus API; disable this optional
backend with `ARTICULUS_ENABLE_SLEEF=OFF` for a completely header-only target.

The optional `articulus_urdf` target contains the URDF implementation. TinyXML2
is used only in `src/urdf.cpp`; when its source tree is available, TinyXML2 is
compiled into the static parser archive. Pinocchio is used only by the optional
comparison tests. The dependency-cache CMake project builds those private test
and parser dependencies as static local artifacts.

## One algorithmic core, multiple execution contexts

The scalar, SIMD, and CUDA implementations are not three independent copies
of the kinematics and dynamics algorithms. The equations and topological
recursions live once in the internal `articulus::detail::algorithm_core`
headers, including `core/kinematics.hpp`, `core/motion.hpp`,
`core/jacobian.hpp`, `core/rnea.hpp`, `core/aba.hpp`, `core/crba.hpp`, and
`core/configuration.hpp`.

Those core functions are templates over a small context interface. A context
supplies model data, indexed workspace access, joint operations, and the
scalar type used for arithmetic:

| Context | Supplies | Used by |
| --- | --- | --- |
| `KinematicsContext` | joint transforms, body poses, and frame poses | scalar, SIMD, CUDA |
| `DynamicsContext` | body spatial velocities, accelerations, forces, and articulated-body scratch | scalar, SIMD, CUDA |
| `JacobianContext` | motion-subspace columns and Jacobian storage | scalar, SIMD, CUDA |
| `ConfigurationContext` | manifold joint operations and `q`/`v` indexing | scalar, SIMD, CUDA |

The scalar context stores ordinary values, the SIMD context stores packed
values for several independent robots, and the CUDA context addresses one
robot environment in device-resident arrays. Backend entry points are then
responsible for validation, input/output movement, traversal scheduling, and
kernel or worker launch. This keeps the mathematical implementation in one
place while allowing each backend to specialize storage and parallelism. The
context types are internal implementation contracts; users program against
`Model`, `Workspace`, `Batch`, and the algorithm functions.

## Scalar and fixed-size math

All public numerical types are templates over a scalar `T`. The core currently
uses small value types so the same algorithms can be compiled for `float`,
`double`, and device code:

| Type | Representation |
| --- | --- |
| `Vec2<T>` | `x, y` |
| `Vec3<T>` | `x, y, z` |
| `Mat3<T>` | nine row-major scalar values |
| `Quaternion<T>` | `(w, x, y, z)`, scalar first |
| `SO2<T>` | an angle scalar |
| `SO3<T>` | a `Mat3<T>` rotation matrix |
| `SE2<T>` | `SO2<T> rotation`, then `Vec2<T> translation` |
| `SE3<T>` | `SO3<T> rotation`, then `Vec3<T> translation` |

`Mat3` is the right storage for the hot-path rotation representation: applying
a rotation to a vector is nine multiplies/adds and has no quaternion normalization
or quaternion-product overhead. Quaternions are used for `SO(3)` and `SE(3)` joint
configuration storage because four scalars avoid the redundancy of nine matrix
entries. Conversion at the boundary normalizes the quaternion and produces a
matrix for repeated spatial operations. This separates compact configuration
storage from the representation that is efficient for repeated vector/action
computations.

The math wrappers in `articulus::math` provide host/device-compatible elementary
functions. Core algorithms do not allocate memory during an operation.

`articulus::math::constants<T>` is the shared numerical policy for a scalar
type. It provides the correctly rounded `pi`, the machine `epsilon`,
`sqrt_epsilon`, the `small_angle_squared` and `near_pi_squared` manifold
thresholds, and a `finite_difference_step`. These values are derived from `T`,
so float code does not inherit double-sized thresholds while double code keeps
its available precision. Algorithms and tests use these constants instead of
defining their own copies.

## Frames and transforms

An `SE3` value is a pose that maps a point from a child frame into its parent
frame. We write this pose as ${}^{P}\!T_C$, with the superscript naming the
target/expression frame and the subscript naming the source frame:

```math
{}^{P}\!\mathbf{x}
  ={}^{P}\!R_C\,{}^{C}\!\mathbf{x}+{}^{P}\!\mathbf{t}_C.
```

Here $P$ and $C$ denote parent and child frames. The superscript on a vector
identifies its expression frame. Thus a rotation mapping parent-expressed
components into child-expressed components is written
${}^{C}\!R_P$, as in
${}^{C}\!\boldsymbol{\omega}={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}$.

The same convention is used for body poses in `Workspace::pose` and registered
frame poses in `Workspace::frame_pose`. Body zero is the fixed root.

`SpatialTransform<T>` is the Featherstone-style motion transform associated with
that pose. For ${}^{P}\!T_C=({}^{P}\!R_C,{}^{P}\!t_C)$, it stores:

```math
{}^{C}\!R_P=({}^{P}\!R_C)^{T},
\qquad {}^{P}\!r_C={}^{P}\!t_C.
```

`apply_motion` maps a spatial motion represented in parent coordinates into the
child coordinates:

```math
{}^{C}\!\boldsymbol{\omega}
  ={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega},
\qquad
{}^{C}\!\mathbf{v}
  ={}^{C}\!R_P
\left({}^{P}\!\mathbf{v}-{}^{P}\!r_C\times
{}^{P}\!\boldsymbol{\omega}\right).
```

`apply_force_to_parent` performs the dual child-force to parent-force mapping.
This is why a separate spatial transform type is useful even though `SE3` is
the user-facing pose type: dynamics propagation needs the motion and force
actions, not only point-pose composition.

`FrameModelView` stores a fixed frame attached to a body. Its `Xframe` is
${}^{F}\!X_B$, mapping spatial quantities from body coordinates into frame
coordinates; its associated pose is ${}^{B}\!T_F$. Adding frames does not add
configuration or tangent coordinates.

Spatial vectors use angular-first ordering everywhere:

```text
SpatialMotion = [angular; linear]
SpatialForce  = [torque; force]
Twist6        = [angular; linear]
```

This is also the row ordering of Articulus Jacobians. A Jacobian is $6\times n_v$,
column-major, with rows $0$--$2$ angular and rows $3$--$5$ linear.

## Manifolds and trivialization

The group operations use ordinary left-to-right composition. Manifold
differences are relative motions from $q_{\mathrm{from}}$ to $q_{\mathrm{to}}$:

```math
\Delta=q_{\mathrm{from}}^{-1}q_{\mathrm{to}}.
```

The logarithm of $\Delta$ is returned in the tangent layout of that manifold.

Joint integration uses a right increment for group-valued joints:

```math
q_{\mathrm{next}}=q\,\exp(v\,dt).
```

The tangent is expressed in the joint’s current/body coordinates. `SE(2)` and
`SE(3)` use their corresponding group exponential and logarithm, including the
translational Jacobian coupling. Scalar translational joints are additive.

For `SO(3)` and `SE(3)` joints the increment is a quaternion product, so the
result stays on the same sign of the quaternion as the input: $q_{\mathrm{next}}$ tends to
$q$, not to $-q$, as $dt$ goes to zero, a trajectory never flips sign, and a
configuration stored as $-q$ stays stored as $-q$. Scalar, SIMD and CUDA agree on
this, coefficient for coefficient, so raw $q$ values can be compared or logged
across backends. (`SE3` integration once converted a rotation matrix back to a
quaternion, which picks an arbitrary sign and disagreed with SIMD on the sign in
about 40% of random states.) The stored norm does not drift: each call
normalizes its input, so the result is unit to within a few eps. `SE3`
integration is $t+R(q)J(\omega)p$ for the translation with $J$ applied directly,
and shares one half-angle sine/cosine with the quaternion increment.

`SO(2)` logarithms and the `ContinuousRotationJoint` scalar configuration are
principal angles in $[-\pi,\pi]$. A continuous joint can therefore be integrated
through any number of turns without an unbounded stored configuration; crossing
the branch cut changes the stored representative, while `difference` returns
the shortest principal relative angle. `RevoluteJoint` remains an unwrapped
scalar joint for applications that need an accumulated angle.

`SO(3)` joint configurations are unit quaternions in $(w,x,y,z)$ order. The
input quaternion is normalized when consumed by a pose or integration operation.
The quaternion sign ambiguity is handled by the logarithm choosing the
non-negative scalar representative, so $q$ and $-q$ denote the same rotation.
`Quaternion::log` uses `atan2` and a small-angle Taylor expansion. `SO3::log`
operates directly on the matrix: it uses the antisymmetric part and `atan2` in
the regular case, a Taylor expansion near identity, and diagonal-based axis
recovery near pi. `SE3::log` applies the corresponding inverse translational
Jacobian, so rotational and translational components remain coupled correctly.

The `SE(3)`/`SE(2)` exponentials, logarithms and the `SO(3)` Jacobians never
evaluate $1-\cos(\theta)$ directly, because it cancels for small angles (about
200 float eps near 1.7 degrees, and up to ~7e4 double eps at 1e-3 rad). They use
the half-angle forms $1-\cos(\theta)=2\sin^2(\theta/2)$,
$\sin(\theta)=2\sin(\theta/2)\cos(\theta/2)$, and
$(\theta/2)\cot(\theta/2)$ for the inverse
Jacobian, with a Taylor expansion only below the small-angle cutoff. Every one of
them stays within about 3 eps of a long-double reference at all angles in
$(0,\pi]$, for `float` and `double`, in the scalar, SIMD and CUDA backends. The
exponential and the left Jacobian share one sine/cosine (`SO3::exp_coefficients`),
and `SE3::exp` applies the Jacobian to the translation without forming the
matrix.

### Manifold Jacobians for differentiation

Beyond `exp`/`log`/`integrate`/`difference`, `SO3`/`SE3` expose the matrix-free
building blocks needed to differentiate through pose-valued quantities without
ever materializing a dense $6\times6$ (or $3\times3$) Jacobian, and without the
quaternion--translation storage itself carrying a gradient:

- `SE3::exp_right_jacobian_action`/`_transpose_action`: the JVP/VJP of `exp`,
  $J_r^{\mathrm{SE}(3)}(\xi)\,\delta\xi$ and its transpose.
- `SE3::log_right_jacobian_action`/`_transpose_action`: the same for `log`,
  equal to $[J_r^{\mathrm{SE}(3)}(\log g)]^{-1}$ but evaluated by its own
  closed form (reusing `SO3::right_jacobian_inverse`), not by inverting the
  exponential's Jacobian.
- `SE3::adjoint_transpose`: the transpose of `adjoint`.
- `SE3::compose_jvp`/`compose_vjp`, `inverse_jvp`/`inverse_vjp`,
  `act_jvp`/`act_vjp`, and `log`/`log_jvp`/`log_vjp` (an overload of `log()`
  taking two poses, the logarithmic residual $\log(Q^{-1}P)$ -- `log(P) ==
  log(P, identity)`): each a short combination of the above, so the only new
  closed-form math is in the two right-Jacobian functions.
- `SE3::from_gram_schmidt`/`_jvp`/`_vjp`: the 6D-rotation-plus-translation
  decoder (nine raw coordinates $z=(a,b,t)$, a Gram-Schmidt-orthonormalized
  rotation plus a direct translation) and its own matrix-free JVP/VJP -- new
  closed-form math (not a combination of the functions above), derived from
  reversing the same normalizations, projection and cross products as the
  forward map.

In C++ this two-pose logarithm is an overload named `log`, like the one-pose
form (`SO(3)`'s `log3`/`SE(3)`'s `log6` naming convention -- 3 or 6 output
numbers -- only applies to the Python bindings' function *names*, where
overloading on argument count isn't available: `articulus.manifold.se3_log6`
and `articulus.torch.log6` both take an optional second pose).

Every one of these is checked against Pinocchio's `Jexp6`/`Jlog6`, against
finite differences of the corresponding primal operation, and against the
JVP/VJP adjoint identity $\langle\bar y,Jv\rangle=\langle J^\mathsf{T}\bar
y,v\rangle$, in `tests/pinocchio/lie_tests.cpp`. Derivations are in the
guide (Section "Derivation of the SE(3) exponential and its Jacobians" and
"Differentiating composition, inversion, point action, pose residuals, and
the Gram-Schmidt decoder").

`SO3` and `SE2` have the identical set of functions (`exp_right_jacobian_action`/
`_transpose_action`, `adjoint`/`adjoint_transpose`, `compose_jvp`/`compose_vjp`,
`inverse_jvp`/`inverse_vjp`, `act_jvp`/`act_vjp`, `log`/`log_jvp`/`log_vjp`), by
two different low-risk routes rather than two fresh derivations:

- `SO3`'s versions are direct simplifications of `SE3`'s math with the
  translation terms dropped (`exp_right_jacobian_action` is just
  `right_jacobian(phi) * direction`, reusing the already-existing $J_l$/$J_r$;
  `adjoint(w)` is just `act(w)`, since $\mathrm{Ad}_R=R$ for SO(3)). Checked
  against Pinocchio's `Jexp3`/`Jlog3` directly, the same way `SE3`'s were
  against `Jexp6`/`Jlog6`.
- `SE2`'s versions are computed by embedding the pose/tangent as the
  z-axis-rotation, zero-z-translation subgroup of SE(3) (`SE2::to_se3`,
  `to_twist6`/`from_twist6`) and calling `SE3`'s already-validated functions,
  rather than re-deriving SE(2)'s own Jacobian coefficients -- this is exact,
  not an approximation (the embedding's translation Jacobian reduces to
  exactly SE(2)'s own $a,b$ coefficients for a pure z-rotation; see
  `se2.hpp`'s comment on `to_se3`). Checked by first confirming the embedding
  reproduces SE(2)'s own native `exp`/`log`/`compose`/`act` exactly, then the
  same finite-difference/adjoint-identity checks as everywhere else.

`SO3::from_gram_schmidt`/`_jvp`/`_vjp` and `SE2::from_gram_schmidt`/`_jvp`/`_vjp` extend the
decoder to those two groups as well, by two different routes again:

- `SO3`'s is an exact textual trim of `SE3::from_gram_schmidt`'s own formulas (the translation
  terms `t`/`δv` simply removed): six raw coordinates $z=(a,b)$ in place of nine.
- `SE2`'s is new, direct math rather than an SE(3) embedding: 2D rotation needs only one
  direction vector, so there is no Gram-Schmidt projection step and no "Q"-correction term at all
  (`SO(2)` is abelian) -- four raw coordinates $z=(a,t)$. Checked by finite difference of the
  primal plus the JVP/VJP adjoint identity, since neither Pinocchio nor the SE(3)-embedding trick
  gives an independent cross-check for this one function.

## Joint collection and layouts

`JointModel<T>` owns one member of a closed static `std::variant` collection.
`JointModelView<T>` is the lightweight non-owning view stored by `Model` and
copied to device memory by the CUDA backend. Dispatch is done through visitors;
there is no public joint-type enum and no run-time type switch in the core.

The currently supported concrete families are:

| Joint | $q$ layout | $v$/$a$ layout | $(n_q,n_v)$ |
| --- | --- | --- | --- |
| fixed | none | none | `(0, 0)` |
| revolute / hinge | scalar, unwrapped | scalar | `(1, 1)` |
| continuous rotation / SO(2) | principal scalar angle | scalar angular rate | `(1, 1)` |
| prismatic / translational | scalar | scalar linear rate | `(1, 1)` |
| 3D translation / R3 | `translation[3]` | `linear[3]` | `(3, 3)` |
| screw | scalar | scalar | `(1, 1)` |
| cylindrical | `(rotation, translation)` | `(angular, linear)` | `(2, 2)` |
| SO(3) / spherical | quaternion `[w,x,y,z]` | `angular[3]` | `(4, 3)` |
| SE(2) / planar | `(angle, translation_x, translation_y)` | `(angular_z, linear_x, linear_y)` | `(3, 3)` |
| SE(3) / free | `(quaternion[w,x,y,z], translation[3])` | `(angular[3], linear[3])` | `(7, 6)` |

The `SE2<T>` value type itself still stores its rotation object followed by
its translation object; the angle-first order above is the flat joint
configuration layout exposed through $q$.

The Python bindings expose the joint kind of every body as `model.joint_kinds` (a list of the
names in the left column above, lowercased and without punctuation, e.g. `"revolute"`, `"so3"`,
`"se3"`) -- a binding-layer convenience (a `std::visit` in `python/src/model.cpp`), not a change
to the core: there is still no enum or run-time type switch in `include/articulus/`. It exists so
callers (`articulus.torch.Configuration`, see docs/python.md) can tell which bodies need
manifold-aware treatment without re-deriving it from `nq`/`nv` alone. That distinction is not the
same as "$n_q\ne n_v$": SO(3) and SE(3) are flagged correctly by `nq != nv` (the quaternion is a
redundant ambient coordinate), but SE(2) is not -- its $(n_q,n_v)=(3,3)$ look like an ordinary
flat vector, yet its translation couples to rotation through the same kind of body-tangent
Jacobian as SE(3)'s does, so a plain per-coordinate gradient would be wrong at a nonzero angle.
`Configuration` requires the matching `SE3`/`SO3`/`SE2` wrapper for all three kinds (and raises
`TypeError` rather than silently accepting a plain tensor for any of them).

`Model` concatenates joint coordinates in body insertion order. Parent indices
must precede child indices. `q_index()[body]` and `v_index()[body]` identify the
start of the body’s local configuration and tangent ranges; fixed joints have
index `-1`. A model’s `nq()` and `nv()` are the sums of the selected joints’
dimensions. $a$ uses exactly the same layout as $v$.

`Model::add_root()` creates the fixed universe/body-zero convention used by
fixed-base models. `Model::add_free_floating_base()` creates that universe and
then adds an `SE(3)` base body at body one; the returned index identifies the
physical base. URDF loading provides the same choice through
`UrdfOptions::free_floating_base`. This option synthesizes an `SE(3)` root when
the URDF has no explicit root floating joint, while preserving an explicit one.

## Model, workspace, and algorithms

The intended single-robot API order is:

```text
model, workspace, inputs, outputs
```

`Model<T>` owns topology and immutable-per-run data: parent indices, joint
views, fixed joint placements, inertias, coordinate offsets, frame descriptors,
joint metadata, and gravity. `Model::joint_info()` is body-aligned; it stores
the source joint name, optional position/velocity/effort limits, and optional
damping/friction values. These values are informational and are not applied by
the kinematics or dynamics algorithms. The model also expands these into
continuous coordinate arrays: `lower_q_limits()` and `upper_q_limits()` have
length `nq()`, while `velocity_limits()` and `effort_limits()` have length
`nv()`. Missing scalar limits are represented by `-max()`/`max()` for
configuration and `max()` for velocity/effort. `Workspace<T>` owns reusable
scratch and results for one model:
`Xup[i]` (the implementation storage for mathematical
${}^{i}\!X_{p(i)}$), spatial velocities, accelerations, bias motions, forces, body poses,
frame poses, frame-local velocities/accelerations, compact per-joint Jacobian
columns, and articulated-body scratch. Construct it once and reuse it across
configurations and time steps.

The CPU algorithms are:

* `forward_kinematics(model, workspace, q, output)` computes body poses only.
* `update_frames(model, workspace, output)` computes only registered frame poses
  from the body poses already in the workspace.
* `forward_frame_kinematics(model, workspace, q, body_output, frame_output)`
  computes body poses and then frame poses.
* `forward_velocities(model, workspace, q, v, body_output, reference)` computes
  all body spatial velocities. `update_frame_velocities` propagates them to
  all registered frames after body velocities are available. `frame_velocity`
  reads one requested frame directly from the cached body velocity without
  updating the all-frame cache, and
  `forward_frame_velocities` performs both passes.
* `forward_accelerations(model, workspace, q, v, a, body_output, reference)`
  computes all body spatial accelerations. `update_frame_accelerations`
  propagates them to all registered frames, while `frame_acceleration` reads
  one requested frame directly from the cached body acceleration.
  `forward_frame_accelerations` provides the combined pass. Body and frame
  values cached in the workspace are local; `ReferenceFrame::LocalWorldAligned` output
  rotates the components to world axes while retaining the target body's or
  frame's origin; `ReferenceFrame::World` output additionally moves the
  reference point to the world origin. The kinematics acceleration pass uses a zero fixed-root
  acceleration.
* `body_jacobian` and `frame_jacobian` propagate geometric Jacobian columns.
  They accept `ReferenceFrame::Local`, `ReferenceFrame::LocalWorldAligned` or
  `ReferenceFrame::World`. `LocalWorldAligned` changes the coordinate axes to world axes while
  keeping the linear velocity at the target body/frame origin; `World` also
  places it at the world origin. The overload that receives `q` computes
  only the target body's support path; it does not populate a complete body
  pose cache. The workspace-only overload consumes poses already computed by
  `forward_kinematics`. `compute_jacobians(model, workspace)` computes and
  caches one world-expressed motion-subspace block per joint; later body/frame
  queries transform only the requested support path. This follows the compact
  full-tree cache used by established rigid-body algorithms and avoids
  materializing a full $6\times n_v$ matrix for every body.
* `rnea(model, workspace, q, v, a, tau)` performs recursive Newton-Euler inverse
  dynamics. It computes joint torques in concatenated $v$/$a$ order.
* `rnea(model, workspace, q, v, a, external_forces, tau)` additionally accepts
  one `SpatialForce<T>` per body, including the root. Each force is expressed
  in its body frame and is treated as an applied external wrench; pass `nullptr`
  to select the no-external-force case.
* `aba(model, workspace, q, v, tau, a)` computes generalized accelerations
  with the articulated-body algorithm. Its optional external-force overload
  uses the same body-local wrench convention as RNEA. ABA uses a dense small
  joint-space solve, supporting every currently built-in joint with up to six
  velocity coordinates; singular joint-space inertia is reported as an error.
* `crba(model, workspace, q, M)` computes the dense $n_v\times n_v$ joint-space mass
  matrix (row-major) with the composite rigid-body algorithm. It reads only
  $q$: $M$ does not depend on $v$, $a$, $\tau$, or external forces. Unlike
  RNEA/ABA, which visit every body once, CRBA also walks every body's
  ancestors, so its cost scales with tree depth as well as body count; see
  [docs/crba_performance_investigation.md](crba_performance_investigation.md).

* `inverse_mass_matrix(model, workspace, q, Minv)` computes $M(q)^{-1}$ (dense,
  row-major, $n_v\times n_v$) from ABA's articulated-body quantities with Featherstone's
  efficient recursion; it is position-only like `crba`.
* `rnea_derivatives(model, workspace, derivatives, q, v, a[, external_forces],
  dtau_dq, dtau_dv)` computes the analytical $\partial\tau/\partial q$ and
  $\partial\tau/\partial v$ (dense, row-major, $n_v\times n_v$;
  $\partial\tau/\partial a=M$). The $q$ derivative is taken along the local
  tangent directions $v$ uses: every joint's motion subspace
  is configuration-independent and manifold joints use right/body-local
  trivialization, so no extra manifold Jacobian is needed. External forces are
  constant in their body frames. `aba_derivatives(model, workspace, derivatives,
  q, v, tau[, external_forces], ddq_dq, ddq_dv, ddq_dtau[, a])` returns
  $\partial a/\partial q$, $\partial a/\partial v$ and
  $\partial a/\partial\tau=M^{-1}$ for the acceleration `aba` produces,
  computed in one fused traversal (the chain rule
  $\partial a/\partial x=-M^{-1}\partial\tau/\partial x$ evaluated at that
  acceleration). Both use a
  `DerivativeWorkspace<T>` (header `algorithm/derivative_workspace.hpp`) that,
  like `Workspace<T>`, is created once per model. The recursions run in the world
  frame - see `algorithm/detail/core/rnea_derivatives.hpp` for the derivation.
  SIMD batch versions exist in `articulus::simd` and CUDA versions in
  `articulus::cuda` (see `docs/usage.md`).

The public error and invalid-input contract is documented in
[docs/errors.md](errors.md). Algorithms overwrite the relevant workspace fields
each call after validating their structural inputs. Empty models are valid;
callers may pass null state/output pointers when the corresponding dimension or
output count is zero. `ModelView` and other low-level host/device-compatible
overloads can validate dimensions and null pointers, but cannot verify owning
object identity or raw-pointer capacity; the owning `Model` overloads add those
checks where applicable.

Configuration-space algorithms operate on the model's concatenated $q$ and $v$
arrays without a workspace:

* `integrate(model, q, v, dt, q_next)` applies each joint's manifold-aware
  right increment.
* `difference(model, q_from, q_to, v)` returns the shortest/local tangent from
  `q_from` to `q_to` in concatenated `v` order.
* `interpolate(model, q_from, q_to, alpha, q_interpolated)` follows that
  manifold path; values of $\alpha$ outside $[0,1]$ extrapolate.
* `distance(model, q_from, q_to)` is the Euclidean norm of the concatenated
  manifold difference.
* `zero(model, q)` writes the zero state in each joint representation. Scalar
  coordinates are zero and group coordinates use their valid identity
  representation; position limits are intentionally ignored.
* `neutral(model, q)` writes an admissible neutral configuration: two-sided
  finite scalar position limits use their midpoint, while one-sided limits use
  zero when it is admissible and otherwise the finite endpoint. Joints without
  position limits use their identity/zero element.
* `random_configuration(model, generator, q, unbounded_range)` samples finite
  scalar limits, principal angular coordinates, and normalized orientations.
  Unbounded Euclidean coordinates use a configurable fallback interval around
  zero (default `[-1, 1]`), since no uniform distribution exists on an
  unbounded space. `is_configuration_valid` checks limits and manifold
  representation validity.

## Center of mass and Jacobian time derivatives

`center_of_mass.hpp` and `jacobian_time_derivative.hpp` add `total_mass`, `center_of_mass`
(position, velocity, classical acceleration), `center_of_mass_jacobian`,
`center_of_mass_jacobian_time_derivative`, and `body_/frame_jacobian_time_derivative`. The
derivations are in `articulus_math.pdf` (Section "Center of mass and Jacobian time derivatives"); the points that matter
when using or extending them are:

- All COM quantities are in the world frame. The universe (body $0$) carries no mass, so mass
  welded to it is excluded, as in Pinocchio; an unmerged fixed-joint body hanging from the
  universe is an ordinary body and is counted.
- The COM Jacobian is $3\times n_v$ (`J[3 * k + r]`). With subtree mass $m_j$ and moment
  $\mu_j=\sum_i m_i p_i$ and world-origin joint column $s_k=(\omega_k,v_{0,k})$, column
  $k$ is $(m_jv_{0,k}+\omega_k\times\mu_j)/M$, gathered in one backward pass.
- A world-origin column moves as $\dot{s}_k=V_j\times s_k$, with $V_j$ the world-origin velocity of the
  joint's body. The body/frame derivative uses `dJ = ds/dt` for `World`, the product rule with
  the target-origin velocity for `LocalWorldAligned`, and
  $\dot J_k^T=({}^{T}\!V_j-{}^{T}\!V_T)\times J_k^T$ for `Local`. In every
  convention $J a+\dot Jv=d(Jv)/dt$ for $\dot q=v$.
- Mimic joints: a mimic body's column, scaled by its multiplier, is added to its source's, so the
  results have the public `nv` columns.
- The overloads taking $(q,v)$ compute the poses and velocities. The overloads without them read
  the workspace and require valid poses (COM Jacobian) or valid poses and velocities (every
  derivative), and a valid joint-Jacobian cache is reused.
- `compute_jacobians_time_derivative` is the counterpart of `compute_jacobians`: it caches the
  world column $s_k$ and its rate $\dot{s}_k=V_j\times s_k$ for every joint (`Workspace::joint_jacobian_rate`,
  the SIMD workspace's and the CUDA batch's equivalents), building the Jacobian cache first. The
  derivative queries that read the workspace, and the COM Jacobian derivative, use it when valid and
  otherwise compute the cross product per column; both caches are dropped together by any new poses,
  velocities or accelerations (`Workspace::has_jacobian_rates()`).
- The algorithms live in `algorithm/detail/core/{center_of_mass,jacobian_time_derivative}.hpp`
  behind `CenterOfMassContext` and `JacobianDerivativeContext` on each backend. The `Workspace`
  owns three per-body scratch arrays (subtree mass, moment and moment rate); the CUDA `Batch`
  allocates them, and its result buffers, on first use and tracks a validity flag per result.

## Batched execution

`BatchState<T>` stores state degree-of-freedom-major with a batch-fastest inner
dimension:

```text
q[coordinate * batch_size + environment]
v[coordinate * batch_size + environment]
a[coordinate * batch_size + environment]
tau[coordinate * batch_size + environment]
```

The CUDA `DeviceModel` contains device copies of the model arrays. CUDA `Batch`
owns device state and scratch memory, and exposes batched FK, frame propagation,
body/frame velocities and accelerations, Jacobians, RNEA, ABA, and CRBA. Body motion
storage is body-major and frame motion storage is frame-major, both with
environment-fastest storage. Batched Jacobian output is column-major with rows
and environments inside each column:

```text
output[(6 * column + row) * batch_size + environment]
```

`cuda::compute_jacobians(model, batch)` computes and caches one
world-expressed motion-subspace block per joint. A body/frame query before
that pass computes the required support path directly, without launching full
FK; a query after it uses the compact cache and transforms only the requested
support path. The same resident-q behavior is used by the SIMD batch facade.
Full `forward_kinematics` remains available when all body poses are needed.

CUDA and SIMD RNEA/ABA consume optional external forces uploaded through
`Batch::upload_external_forces()`. The input uses component-major,
environment-fastest storage, shared by both backends:
`forces[(body * 6 + component) * batch_size + environment]`, with torque
components followed by force components.
`Batch::clear_external_forces()` restores the no-external-force behavior.
`Batch::upload_tau()` supplies generalized forces to ABA, and
`Batch::download_accelerations()` retrieves its generalized acceleration output
from the state `a` buffer. `download_*_velocities()` and
`download_*_accelerations()` accept `ReferenceFrame::Local`,
`ReferenceFrame::LocalWorldAligned` or `ReferenceFrame::World`; world conversion uses the
computed body/frame poses (`LocalWorldAligned` retains each target origin, `World` uses the
world origin).

`cuda::crba(device_model, batch)` reads only the state `q` buffer; unlike
RNEA/ABA, `Batch` has no dedicated output field for it, so it lazily allocates
and owns device storage on first use, retrieved with
`Batch::download_mass_matrix()` (row-major per robot, environment-fastest
across robots: `M[(row * nv + column) * batch_size + environment]`).

For a single registered frame, `cuda::frame_velocity()` or
`cuda::frame_acceleration()` launches a target-only propagation after the body
cache is ready. `Batch::download_frame_velocity()` and
`Batch::download_frame_acceleration()` copy only the selected frame for every
environment. A `LocalWorldAligned` or `World` target download additionally copies the selected
frame's parent-body poses, rather than downloading all body or frame results.

The `Batch` constructor accepts an optional `cuda::LaunchConfig`. Its default
uses 64 threads per block, while `cuda::LaunchConfig::automatic_config()`
selects a block size with CUDA's occupancy calculator for each kernel family,
then limits it using the current batch size and the returned minimum grid size.
This prevents an occupancy candidate from producing too few blocks to use the
available device or launching a large mostly-idle block for a small batch.
Automatic selections are cached by the batch; `Batch::set_launch_config()` can
change between automatic and explicit runtime configurations. Explicit block
sizes are checked against the active device limit.

Small batches leave most of the GPU idle with one robot per thread, and each
thread then waits on its own per-body scratch (transforms, motions, forces and
articulated-body quantities). With `LaunchConfig::block_scratch` (on by default),
ABA and its JVP and VJP keep that scratch in shared memory instead of the
batch's device workspace whenever the whole batch fits on the device in a
single wave of blocks. Those launches pick their own block size (up to 32
robots, from the batch size and the shared memory a robot needs), not
`threads_per_block`. The decision is made on the first launch of each kernel
and again after `Batch::set_launch_config()`, and the results are bit-identical
to the workspace kernels. Larger batches, models with mimic joints, and
`block_scratch = false` always use the workspace kernels.

The device model also replicates the coordinate-expanded limit arrays and a
CUDA-safe `JointInfoView<T>` for every body. `JointInfoView<T>` contains the
numeric limits, damping, and friction metadata; host-only joint names remain in
`JointInfo<T>` and are intentionally not copied to device memory.

Frame-pose and Jacobian storage is allocated lazily because not every batched
operation needs it. The current CUDA joint pose staging supports the largest
configured joint representation, `SE(3)` with seven configuration scalars.

CUDA configuration algorithms use the same `q`/`v` batch layout but accept
caller-owned device buffers for inputs and outputs. `cuda::integrate` supports
an in-place `Batch` overload; `cuda::interpolate`, `cuda::difference`, and
`cuda::distance` write to separate device outputs. `cuda::zero` and
`cuda::neutral` initialize device configurations in place or into a supplied
buffer. `cuda::random_configuration` takes an explicit seed, uses a private
device generator, honors scalar position limits, and produces valid
principal-angle and quaternion representations without adding a cuRAND
dependency.

`Batch`'s own buffers (`q_data()`, `v_data()`, ...) are coordinate-major, environment-fastest --
bit-identical to a row-major `(dims, batch)` array -- while an external caller's own layout is
often `(batch, dims)` row-major (a framework tensor's default, e.g. PyTorch's), the opposite axis
order: not a reinterpretation, a genuine transpose. `cuda::batch_major_to_coordinate_major`/
`coordinate_major_to_batch_major` (`include/articulus/batch/cuda/layout.hpp`) do that transpose
entirely on the device (one thread per element, asynchronous on a caller-given stream), so an
external buffer in either layout can be copied into or out of `Batch`'s own buffers without a
host round trip. This is what `articulus.torch`'s CUDA path (`python/src/cuda.cpp`'s
`upload_cuda`/`*_cuda` bindings, see `docs/python.md`'s "Differentiable dynamics (PyTorch)") uses
to accept and return ordinary `(batch, dims)` PyTorch CUDA tensors.

The CPU SIMD API uses `articulus::simd::Batch<T, Width>` as the convenient
state-owning façade around one reusable `articulus::simd::Workspace<T, Width>`.
Each SIMD lane is an independent robot; the workspace owns packed body
transforms, body poses, frame transforms, and frame poses. The lower-level
workspace API remains available when the caller owns the flat input/output
arrays. `simd::forward_kinematics`, `simd::update_frames`, and
`simd::forward_frame_kinematics` write optional scalar pose outputs using
body/frame-major, robot-fastest storage:

```text
body_output[body * batch_size + robot]
frame_output[frame * batch_size + robot]
```

The CPU SIMD FK path handles full SIMD groups and a scalar-valid tail through
the same packed workspace; invalid tail lanes are zero-filled on input loads
and are never written to outputs.

SIMD exposes the same high-level kinematics operation families as the scalar
path, with coordinate-major input arrays and body/frame-major output arrays:

* `simd::forward_velocities(model, workspace, q, v, body_output, reference)`
  computes body velocities and `simd::update_frame_velocities` updates frame
  velocities from the cached body results. `simd::frame_velocity` computes one
  selected frame from the cached body velocities without visiting unrelated
  frames; it can optionally unpack one result per robot into a caller-owned
  array.
* `simd::forward_frame_velocities` combines both passes.
* `simd::forward_accelerations(model, workspace, q, v, a, body_output,
  reference)` and `simd::update_frame_accelerations` provide the matching
  acceleration passes. `simd::frame_acceleration` is the target-only
  counterpart, and `simd::forward_frame_accelerations` combines the all-body
  and all-frame passes.
* `simd::body_jacobian` and `simd::frame_jacobian` overloads receiving `q` use
  only the target support path. Workspace and batch-resident-q overloads reuse
  full FK results when available, otherwise they compute only the target
  support path. `simd::compute_jacobians` fills the compact per-joint cache
  for the complete model, so later target queries only transform and unpack
  the requested result.

The `simd::Batch` overloads take `model, batch` and use the batch's resident
`q`, `v`, and `a` state. Optional scalar outputs have the same storage layout,
and `simd::Batch::download_body_*`/`download_frame_*` provide the same output
and `ReferenceFrame` vocabulary as the CUDA batch.

`simd::BatchView` is the non-owning alternative. It references caller-owned
coordinate-major `q`, `v`, `a`, and `tau` arrays and can reference a caller-owned
`simd::Workspace`; therefore it performs no state copies or state allocations.
The view has the same algorithm overloads as `simd::Batch`, including
configuration, kinematics, RNEA, ABA, and CRBA. The caller must keep the
referenced arrays and workspace alive for the view's lifetime.

The SIMD workspace also owns a persistent CPU executor. Its optional `threads`
constructor argument uses `1` for serial execution, a positive value for an
explicit number of participating threads, and `0` for automatic
hardware-concurrency selection capped by the number of packed robot groups.
Threading partitions independent
robots; it does not change the SIMD lane layout or the serial topological order
of the body recursion. A workspace must not be used by overlapping algorithm
calls.

CPU SIMD RNEA and ABA reuse that same workspace. Generalized `q`, `v`, `a`,
and `tau` arrays use the degree-of-freedom-major layout above, as do external
forces, which use component-major, robot-fastest storage:
`external[(body * 6 + component) * batch_size + robot]`. RNEA writes batched `tau`,
and ABA writes batched `a`; both algorithms express external forces in their
corresponding body frames. `simd::crba` reuses the same workspace but reads
only `q` and, unlike RNEA/ABA, has no dedicated `Batch` output field: pass a
caller-owned buffer sized `model.nv() * model.nv() * batch_size`, row-major
per robot with an entry-major, batch-fastest dimension across robots
(`M[(row * nv + column) * batch_size + robot]`).

## Changing parameters

A `Model` does not change once it is in use. It can be shared across workspaces and threads, and the
SIMD workspace and `DeviceModel` keep their own copies, so a model that changed afterwards would
silently disagree with them. Two things replace mutation:

- `Model::with_gravity`, `with_inertia` and `with_inertias` return a new model, with everything derived
  from the inertias recomputed (the 6x6 matrices and ABA's `joint_inertia_tolerance`). Build a new
  `Workspace` or `DeviceModel` for it. This is also how scalar code gives each robot its own values.
- `upload_inertias` and `upload_gravity`, on `simd::Workspace`, `simd::Batch` and `cuda::Batch`, give
  each robot of a batch its own values; they are per-run state like `q` and `v`.
  `clear_parameter_overrides` returns to the model's values and frees the memory. An upload for some
  robots of a `cuda::Batch` sends the changed values in one transfer and copies them into place on the
  device, and it returns once they are there on every stream.
- `with_armature`, `with_damping` and `with_friction` work the same way, per velocity coordinate, with
  `upload_armature`, `upload_damping` and `upload_friction` for values per robot. Unset values are null, so a
  model without them pays only for a pointer check, and values on a model are shared by all robots.

The batched algorithms read inertias through one stride, `robot * stride + body`: zero while all robots
share the model's values, and the number of bodies after an upload. They read the ten numbers of a
`CompactInertia` and rebuild the inertia or its 6x6 matrix where it is used, which costs far less than
reading 392 bytes per body from memory. There is one exception: CUDA's plain ABA has a second kernel
that reads the model's precomputed arrays while no inertias are uploaded, because the compact read makes
it about 10% slower in `double` at large batches, for a reason we have not found.

A batch without uploads allocates nothing. Storage is robot-major, one robot's bodies being contiguous,
whatever the upload layout (`inertias[body * batch_size + robot]`). A tree-layout workspace or batch of a
mimic model reads the arrays of its owner, since it has the same bodies. Tail lanes of the last SIMD pack
keep the model's values, so they never look singular.

The SIMD dynamics algorithms run a pack's transforms and its recursion in one job, on one block of scratch
per worker thread. A pack's scratch is then still in cache when it is read back, batches do not go through
memory, and the thread pool wakes once per call. The kinematics queries keep their per-robot state,
and dynamics leaves none to query: it invalidates the workspace's body state, as it always has.

Those jobs also keep the pack's input and output coordinates in a small block per worker
(`detail::PackBlock`), and the recursion reads and updates that block. Neighbouring packs share cache
lines in the caller's coordinate-major arrays and other workers may be running them, and the reverse
passes update their outputs many times, so only the finished outputs reach the caller's arrays. The same
block makes the layout of those arrays a detail of loading and storing a pack: `simd::robot_major` runs
RNEA, ABA, the mass-matrix products and their JVPs and VJPs on robot-major arrays
(`q[robot * nq + coordinate]`) with no whole-array copy. External forces keep their own layout.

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
cotangents lifted and the results projected. The derivations are in the implementation guide.

A workspace built with an `ExternalThreadTeam` runs these jobs on someone else's threads and starts none of its own.
The team's `parallel` has the signature of OpenMP's `GOMP_parallel`, which is how `articulus.torch` shares PyTorch's
threads instead of competing with them. The whole team is asked for even when the batch has fewer packs than threads,
because OpenMP destroys the threads of a team that shrinks and the framework's next parallel region would have to
start them again; threads beyond the workspace's count take no job, since they have no scratch.

Uploads compute the derived values on the host, so they belong in resets rather than every step;
`cuda::Batch`'s `upload_*_device` compute them on the device instead, from device memory, unvalidated and with no
synchronization (see usage.md). The host uploads
are always validated, and an inertia must be symmetric, since only its upper triangle is kept. `articulus::total_mass(model)` still reports the model's own value; the
center-of-mass algorithms use each robot's masses. See [benchmarks.md](benchmarks.md#per-robot-parameters)
for the memory and time they cost.

## URDF boundary

The private parser supports fixed, revolute, continuous, prismatic, planar,
spherical, and floating URDF joints. `continuous` maps to
`ContinuousRotationJoint`, while `revolute` maps to the unwrapped
`RevoluteJoint`. Planar joints map to `SE2Joint` and use the URDF axis as the
plane normal. Spherical is retained as a supported extension and maps to
`SO3Joint`. URDF origins use the standard
`Rz(rpy.z) * Ry(rpy.y) * Rx(rpy.x)` composition. Link inertias are stored as
mass, center of mass, and rotational inertia about the COM expressed in the
link frame.

The parser validates XML structure, link names, root topology, joint references,
supported joint types, finite numeric attributes, inertial structure, joint
limits, dynamics values, duplicate parent/joint relationships, and non-zero axes
for scalar-axis and planar joints. Mimic joints are rejected by default. Set
`UrdfOptions::allow_mimic_joints` to load them as ordinary independent
coordinates (the relation is informational), or
`UrdfOptions::constrain_mimic_joints` to enforce it (see "Mimic joints" below).
URDF parsing is not part of the dependency-free core and can be disabled with
`ARTICULUS_BUILD_URDF=OFF`.

`UrdfOptions::merge_fixed_joints` defaults to `true`. Each connected component
of fixed joints is represented by one body, with all component inertias shifted
and rotated into the retained anchor-link frame. Removed link names are added
as frames, so their poses and Jacobians remain available. The retained anchor
body itself is already the corresponding link frame. Visual and collision
origins are added as frames by default using names such as
`link::visual::mesh` and `link::collision[0]`; inertial origins can be enabled
with `UrdfOptions::add_inertial_frames`. Set `merge_fixed_joints` to `false`
to preserve one model body per URDF link.

## Current deliberate limits

The initial core does not yet provide constraint/contact dynamics, limit
enforcement of mimic relationships, user-defined joint types, a static/AOT model
specialization, or per-robot link placements, joint axes, or topology. The CPU `simd::Batch`/`simd::Workspace` and CUDA `Batch` APIs
are the current production batched paths. They intentionally share
`BatchState` layouts and state-transfer names while keeping their execution
storage private to each backend.

## Verification strategy

The tests are split so core correctness never depends on an external reference:

* `articulus_core_tests` provides direct smoke and API coverage, plus deterministic
  random states, group round-trips, finite-difference Jacobians, spatial duality,
  gravity gradients, mass-matrix identities, invalid model operations, and edge
  dimensions.
* `articulus_urdf_tests` covers valid models plus malformed XML and invalid graph
  and attribute cases.
* `articulus_asset_tests` loads the repository's A1, G1, Go2, Panda, and Talos
  URDF fixtures and checks neutral validity, merged/unmerged dimensions, FK,
  RNEA, and ABA.
* `articulus_pinocchio_tests` is optional and compares valid URDF models,
  manifold joints, randomized scalar chains, FK, RNEA, and local/world-aligned/world Jacobians
  against a private static reference build; its `asset` family repeats FK, RNEA, and ABA
  comparisons for all five repository robot fixtures using joint-name mappings.

Run the dependency-free checks with:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_URDF=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

Add the optional parser/reference checks by enabling the corresponding CMake
options and pointing them at the private dependency prefix described in the
README.

## Mimic joints

A mimic joint is a scalar joint whose coordinate is slaved to another joint:

```math
q_m=\kappa\,q_s+\beta,\qquad \dot q_m=\kappa\,\dot q_s,\qquad \ddot q_m=\kappa\,\ddot q_s.
```

`Model::add_mimic_body(name, parent, joint, placement, source_body, kappa, beta, ...)`
adds one (the URDF loader does so for `<mimic>` tags with
`UrdfOptions::constrain_mimic_joints`). The mimic joint owns **no coordinates**:
`nq()`, `nv()` and the layout of `q`, `v`, `a`, `tau` exclude it, so the public
state is the independent (active) coordinates $y$ only. A mimic of a mimic is
resolved to the underlying independent joint at build time (multipliers
multiply, offsets compose). The source always has a smaller body index than
the mimic.

With the constant matrix $G$ ($q=Gy+b$; a row per full tree coordinate, $\kappa$
in the mimic rows), the algorithms evaluate the *tree* recursion at the implied
state and project onto the independent coordinates:

- kinematics, velocities, accelerations: the mimic body is evaluated at
  $q_m=\kappa q_s+\beta$, $\dot q_m=\kappa\dot q_s$, $\ddot q_m=\kappa\ddot q_s$;
- RNEA: $\tau=G^{\mathsf T}\,\mathrm{RNEA}_{\mathrm{tree}}(Gy+b,\,G\dot y,\,G\ddot y)$,
  computed in the same backward pass (the mimic's $s_m^{\mathsf T}f_m$ is added
  to its source's torque, scaled by $\kappa$);
- Jacobians: the mimic body's column, scaled by $\kappa$, is added to its source's
  column ($J=J_{\mathrm{tree}}G$); the center-of-mass Jacobian and the time derivatives of
  all Jacobians fold their mimic columns the same way.

`mimic_positions`, `mimic_velocities`, and `mimic_accelerations`
(`algorithm/mimic.hpp`) return the implied $q_m$, $\dot q_m$, $\ddot q_m$ of every
mimic joint (indexed like `Model::mimic_joints()`).

ABA and `inverse_mass_matrix` also avoid forming $G$.

**ABA** is a constraint-embedding recursion (Chignoli et al., 2024; the mimic
special case of a cluster joint). A leader joint $s$ and its mimic joints
$m_i$ ($a_{m_i}=\kappa_i a_s$) form a *cluster*; the leader acceleration
$y=a_s$ stays an open variable of the articulated-body recursion instead of
being eliminated at the leader's body. Every body on the paths from the
cluster's bodies up to their lowest common ancestor $L$ carries $y$ as extra
columns of its Schur complement. With $A$ the acceleration before the body's own
joint acts, each body has, in its own frame,

```math
f = I^A A + p^A + U_y\,y,\qquad U_y^{\mathsf T}A + D_y\,y = e ,
```

where $f$ is the force from the parent and the second relation collects the $y$
equations $\sum_b c_b^{\mathsf T} f_b=\tau_y$ (with $c_b=\kappa_b s_b$ the column
body $b$ contributes). A body adds its own column ($U_y \mathrel{+}= I^A c$,
$D_y \mathrel{+}= c^{\mathsf T}U_y^{\text{children}}+U_y^{\text{children}\,\mathsf T}c+c^{\mathsf T}I^Ac$,
$e \mathrel{+}= \tau_y-c^{\mathsf T}p^A$), eliminates its regular coordinate with the
bordered system $D\ddot q = u-U^{\mathsf T}A-S^{\mathsf T}U_y\,y$, and passes
$U_y,D_y,e$ on to its parent (for a regular coordinate:
$U_y\mathrel{-}=U D^{-1}S^{\mathsf T}U_y$, $D_y\mathrel{-}=U_y^{\mathsf T}SD^{-1}S^{\mathsf T}U_y$,
$e\mathrel{-}=U_y^{\mathsf T}SD^{-1}u$). At $L$ the variable is eliminated like a joint
coordinate, $y=D_y^{-1}(e-U_y^{\mathsf T}A)$, and the forward pass then recovers the
mimic accelerations as $\kappa_i y$. Bodies outside the clusters' paths take the
ordinary ABA branch, so the cost is a plain ABA plus a small dense block per open
variable on the path (about 1.2x for Talos's 12 mimic joints).

**Minv** is the same recursion with one right-hand side per independent
coordinate (a unit force on it), position-only and in the world frame like the
plain Minv. Pass 2 (leaves to root) carries, for every column $j$ of a body's
subtree, the bias force $P_j$ and the right-hand side $e_j$ of each open
variable: a body adds its own open column ($e_j \mathrel{+}= \delta_j-c^{\mathsf T}P_j$),
eliminates its regular coordinate ($D^{-1}u$ with $u=\delta-S^{\mathsf T}P$,
$e_j \mathrel{-}= W^{\mathsf T}D^{-1}u$) and the variables whose lowest common ancestor it
is ($z=D_{EE}^{-1}e_E$, $P_j \mathrel{+}= U_Ez$, $e_O \mathrel{-}= D_{OE}z$), and adds
everything to its parent. Pass 3 (root to leaves) recovers, per column, the
eliminated variables $y_E=z-D_{EE}^{-1}(U_E^{\mathsf T}A+D_{EO}y_O)$, subtracts
$D^{-1}(U^{\mathsf T}A+Wy)$ from the regular coordinates, and adds $c\,y$ to the
motion of the bodies that carry an open column; the leader's row of Minv is $y$.
Bodies off the clusters' paths run the plain code. The result equals
$(G^{\mathsf T}MG)^{-1}$ and costs the same as the plain Minv of the model
(Talos: 9.6 us with 12 mimic joints, 10.9 us for the independent-joint model
with 12 more coordinates). The workspace holds the scratch for both algorithms
(allocated with the workspace, so calls stay allocation-free). Positivity of the
cluster blocks $D_y$ is checked only under `ARTICULUS_ENABLE_RUNTIME_VALIDATION`,
like the other ABA checks.

**CRBA and the derivatives** have no elimination to embed, so they use the
projection directly: the plain world-frame algorithm runs on the *tree layout*
(every mimic joint promoted to a coordinate, `Model::tree_nv()`), and each entry
of the tree result is accumulated onto the public coordinates,
$M_r[\pi(i)][\pi(j)] \mathrel{+}= w_iw_jM[i][j]$ with $\pi$ the tree-to-public
coordinate map and $w=\kappa$ for mimic coordinates (else 1). This is
$M_r=G^{\mathsf T}MG$ and $\partial\tau_r/\partial x=G^{\mathsf T}(\partial\tau/\partial x_{\text{tree}})G$
evaluated at $(Gy+b,\,G\dot y,\,G\ddot y)$, without forming $G$ or a dense
tree-sized result: the pairs are written straight into the public matrices, so the
work equals the plain algorithm's on the tree. `aba_derivatives` composes the
pieces: the cluster ABA for the primal acceleration, the cluster Minv, and the
projected RNEA derivatives, $\partial a/\partial x=-M_r^{-1}\,\partial\tau_r/\partial x$.
Kinematics run once, Minv reuses the articulated-body quantities the cluster ABA
leaves behind, and the product accumulates each output column in a contiguous
buffer, skipping zero entries of $\partial\tau_r/\partial x$. The chain rule is the
one of Carpentier and Mansard (RSS 2018) applied to the reduced dynamics.
`DerivativeWorkspace` is sized for the tree layout.

**Backends.** Every algorithm supports mimic joints on the scalar CPU, SIMD, and CUDA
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
