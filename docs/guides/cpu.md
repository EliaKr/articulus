# One robot on the CPU

The scalar API uses one model and one reusable `Workspace<T>`:

```cpp
#include <articulus/articulus.hpp>

articulus::Model<double> model;
model.add_root();
const auto inertia = articulus::SpatialInertia<double>::from_com(
    1.0, {0.0, 0.0, 0.0}, articulus::Mat3<double>::identity());
const int link = model.add_body("link", 0,
    articulus::JointModel<double>::revolute({0.0, 0.0, 1.0}),
    articulus::SE3<double>::identity(), inertia);

articulus::Workspace<double> workspace(model);
double q[] = {0.2};
double v[] = {0.0};
double a[] = {1.0};
double tau[] = {0.0};

articulus::forward_kinematics(model, workspace, q);
articulus::rnea(model, workspace, q, v, a, tau);
```

`forward_kinematics` updates body poses in the workspace. Use
`forward_frame_kinematics` when registered frame poses are needed as well.
`rnea` computes the generalized force required to produce `q`, `v`, and `a`.
`aba` performs the inverse operation:

```cpp
double acceleration[] = {0.0};
articulus::aba(model, workspace, q, v, tau, acceleration);
```

For simulation with an applied wrench, provide one body-aligned external force
array to both algorithms:

```cpp
articulus::SpatialForce<double> external[2] = {};
articulus::rnea(model, workspace, q, v, a, external, tau);
articulus::aba(model, workspace, q, v, tau, external, acceleration);
```

`crba` computes the dense joint-space mass matrix $M(q)$ such that
$\tau=M(q)a+h(q,v,\ldots)$. Unlike `rnea`/`aba` it only reads $q$; it does
not need $v$, $a$, $\tau$, or external forces:

```cpp
std::vector<double> M(model.nv() * model.nv());
articulus::crba(model, workspace, q, M.data());
```

`M` is row-major with `model.nv()` columns. CRBA visits every ancestor of
every body (not just every body once, the way `rnea`/`aba` do), so its cost
scales with tree depth as well as body count; see the "CRBA" section of
[the benchmarks](../benchmarks/results/dynamics.md) for the measurements.

## Center of mass and Jacobian time derivatives

`total_mass` and `center_of_mass` work in the world frame; the universe (body $0$) carries no
mass, so mass rigidly welded to it (the root link of a fixed-base URDF, or fixed-joint
children merged into it) is not counted. The velocity and acceleration are optional
overloads, and the acceleration is the *classical* one (no gravity offset):

```cpp
double mass = articulus::total_mass(model);

articulus::Vec3<double> com, vcom, acom;
articulus::center_of_mass(model, workspace, q, &com);                 // position
articulus::center_of_mass(model, workspace, q, v, &com, &vcom);       // + velocity
articulus::center_of_mass(model, workspace, q, v, a, &com, &vcom, &acom);
```

The COM Jacobian is $3\times n_v$, column-major (`J[3 * k + r]`), and mimic joints are folded
into their sources' columns. Its derivative and those of the body and frame Jacobians
satisfy $Ja+\dot Jv=d(Jv)/dt$ in the same convention:

```cpp
std::vector<double> Jcom(3 * model.nv()), dJcom(3 * model.nv()), dJ(6 * model.nv());
articulus::center_of_mass_jacobian(model, workspace, q, Jcom.data());
articulus::center_of_mass_jacobian_time_derivative(model, workspace, q, v, dJcom.data());
articulus::body_jacobian_time_derivative(model, workspace, q, v, body, dJ.data(),
    articulus::ReferenceFrame::LocalWorldAligned);
articulus::frame_jacobian_time_derivative(model, workspace, q, v, frame, dJ.data());
```

When several targets are queried for the same `(q, v)`, `compute_jacobians_time_derivative`
caches the world column and its time derivative for every joint, the counterpart of
`compute_jacobians`. The derivative queries that read the workspace, and the COM Jacobian
derivative, then reuse it automatically and cost about as much as a Jacobian query:

```cpp
articulus::compute_jacobians_time_derivative(model, workspace, q, v);  // poses, velocities, caches
articulus::body_jacobian_time_derivative(model, workspace, foot_a, dJ_a.data());
articulus::body_jacobian_time_derivative(model, workspace, foot_b, dJ_b.data());
articulus::center_of_mass_jacobian_time_derivative(model, workspace, dJcom.data());
```

The overloads without `q` read the poses (and, for the derivatives, the velocities) already
in the workspace, for example after `forward_velocities`, and throw `std::logic_error` if
they are missing. A workspace holding only poses is not enough for a derivative. See
[Errors and invalid input](errors.md).

## Reusing the workspace

The workspace is intended to be constructed once and reused in the control or
simulation loop. The scalar algorithms do not allocate during normal calls;
`tests/core/allocation_tests.cpp` counts every heap allocation across them,
starting with the first call after the workspace is constructed.

When only one registered frame is needed, first compute the corresponding body
motion and query that frame directly from the workspace:

```cpp
articulus::forward_velocities(model, workspace, q, v);
const articulus::SpatialMotion<double> tool_velocity
    = articulus::frame_velocity(model, workspace, tool_frame);

articulus::forward_accelerations(model, workspace, q, v, a);
const articulus::SpatialMotion<double> tool_acceleration
    = articulus::frame_acceleration(model, workspace, tool_frame,
        articulus::ReferenceFrame::LocalWorldAligned);
```

These target-specific accessors transform only the requested frame from the
cached body motion. Use `update_frame_velocities` or
`update_frame_accelerations` when all registered frames are needed.

## Reference: model, workspace and algorithms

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
  the [CRBA section](../benchmarks/results/dynamics.md) of the benchmarks.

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
  `articulus::cuda` (see [Dense derivatives](../differentiation/dense.md)).

The public error and invalid-input contract is documented in
[Errors and invalid input](errors.md). Algorithms overwrite the relevant workspace fields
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
