# Using Articulus

This guide covers the current execution paths:

* one robot on the scalar CPU API;
* a small batch of robots on CPU SIMD;
* a large batch of robots on CUDA.

The same model and numerical conventions are used by all three paths. The
backend changes how independent robots are scheduled and where the workspace
resides.

## Guided examples

The runnable examples are in `examples/cpp` and `examples/python`, the same fourteen programs in both languages: the
basics, fixed- and floating-base simulation, inverse kinematics, inverse-dynamics control, gravity compensation,
whole-body control of a floating base, SIMD and CUDA batches, a robot viewer, a multi-robot viewer scene, and the
dense/JVP/VJP analytical-derivative APIs. See [examples.md](examples.md) for the index (with a detailed walkthrough
page per example) and how to build and run them:

```sh
cmake -S . -B build-examples -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_EXAMPLES=ON   # add -DARTICULUS_BUILD_CUDA=ON for the GPU one
cmake --build build-examples
./build-examples/articulus_example_01_basics
```

Real robots are normally created by the URDF target:

```cpp
const articulus::Model<double> model = articulus::urdf::load_file("robot.urdf");
```

URDF loading is optional and is not part of the dependency-free core.

For a robot whose URDF omits its simulator-provided floating base, request an
SE(3) base while loading:

```cpp
articulus::urdf::UrdfOptions options;
options.free_floating_base = true;
const articulus::Model<double> model
    = articulus::urdf::load_file("robot.urdf", options);
```

For programmatically constructed models, use the corresponding convenience
function. It creates the fixed universe at body zero and returns the physical
base body at body one:

```cpp
articulus::Model<double> model;
const auto base_inertia = articulus::SpatialInertia<double>::from_com(
    5.0, {0.0, 0.0, 0.0}, articulus::Mat3<double>::identity());
const int base = model.add_free_floating_base("base", base_inertia);
model.add_body("link", base, articulus::JointModel<double>::revolute({0.0, 0.0, 1.0}),
    articulus::SE3<double>::identity());
```

The base contributes seven configuration coordinates and six tangent,
velocity, and acceleration coordinates. Its Articulus configuration layout is
`(quaternion[w,x,y,z], translation[3])`, and its tangent layout is
`(angular[3], linear[3])`.

## Repository robot assets

The repository includes URDF fixtures for A1, G1 (23 DoF), Go2, Panda, and Talos in `assets/urdf`; the guided
examples load them through the same public parser API used by an application (`01_basics --robot NAME` runs the
kinematics and dynamics on any of them, `10_visualize_robot` shows them, and `11_multi_robot_viewer` places two of
them in one scene). Fixed-connected links are merged by
default and remain available as frames. Mesh files, when present next to the URDFs, are used by the viewer only;
the kinematics and dynamics ignore them.

## Browser viewer

The optional viewer is enabled with `-DARTICULUS_BUILD_VIEWER=ON` and serves a live WebSocket view of the model.
The original one-model constructor remains the shortest path:

```cpp
#include <articulus/viz/viewer.hpp>
#include <utility>

const auto visuals = articulus::viz::load_urdf_visual_geometry("robot.urdf", model);
articulus::viz::ViewerOptions options;
options.port = 0; // choose a free port
articulus::viz::Viewer viewer(model, visuals, options);
viewer.update(q);
```

For several robots and independent primitives, construct a `ViewerScene`. A model's `pose` places its whole
kinematic tree in the scene; each `ViewerObject` contains shapes in its own local frame. Use
`update_model(index, q)`, `update_model_pose(index, pose)`, and `update_object_pose(index, pose)` as the scene changes:

```cpp
auto left_pose = articulus::SE3<double>::identity();
left_pose.translation.x = -1.0;
auto right_pose = articulus::SE3<double>::identity();
right_pose.translation.x = 1.0;

articulus::viz::ViewerScene scene;
scene.models.push_back({"left", left_model,
    articulus::viz::load_urdf_visual_geometry("left.urdf", left_model), left_pose});
scene.models.push_back({"right", right_model,
    articulus::viz::load_urdf_visual_geometry("right.urdf", right_model), right_pose});

articulus::viz::VisualShape box;
box.kind = articulus::viz::ShapeKind::Box;
box.box_size = {0.5, 0.5, 0.3};
scene.objects.push_back({"obstacle", articulus::SE3<double>::identity(), {box}});

articulus::viz::Viewer viewer(std::move(scene), options);
viewer.update_model(0, left_q);
viewer.update_model(1, right_q);
viewer.update_object_pose(0, obstacle_pose);
```

`update_poses` and `update_model_poses` require one finite world-frame `SE3` pose per model body;
wrong counts or non-finite poses throw `std::invalid_argument`. Updates retain the latest state even before a tab
connects, so a later tab starts at the current model and object poses.

Primary mesh files are served with a size/modified-time cache key and immutable browser cache headers; dependent mesh
resources without a version query are revalidated. Unchanged meshes therefore remain in the browser cache, while
editing a primary file changes its URL and causes a fresh download. The frontend also
uses color-managed output, brighter key/fill/rim lighting, a ground plane, and soft shadows so dark robot materials
remain readable. For color-only glTF assets such as Talos, the URDF material color is used instead of near-black
imported vertex colors.

Panda and Talos contain URDF mimic declarations. By default they are rejected;
`UrdfOptions::allow_mimic_joints` loads them as independent coordinates (the
fixture example does this), and `UrdfOptions::constrain_mimic_joints` enforces
them as slaved joints with no public coordinates (kinematics, Jacobians, and
RNEA today; see "Mimic joints" in `core.md`).

## Shared state layout

`BatchState<T>` is the host-side state container shared by the SIMD and CUDA
batch APIs. It stores one contiguous array for each state quantity:

```text
q[coordinate * batch_size + robot]
v[coordinate * batch_size + robot]
a[coordinate * batch_size + robot]
tau[coordinate * batch_size + robot]
```

The `coordinate` index is a global model index, not a body index. `q` has
length `model.nq()` per robot; `v`, `a`, and `tau` have length `model.nv()` per
robot. Configuration, tangent, velocity, acceleration, and force layouts are
defined by the joint type in [core.md](core.md).

For batched SIMD and CUDA external wrenches, use component-major, robot-fastest
storage:

```text
external_forces[(body * 6 + component) * batch_size + robot]
```

Each wrench is expressed in the corresponding body frame, including body zero
when a root wrench is needed.

## One robot on the CPU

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
`docs/benchmarks.md` for the measurements.

### Center of mass and Jacobian time derivatives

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
`docs/errors.md`.

### Analytical derivatives

Closed-form (not finite-difference, not autodiff) derivatives of the dynamics live
in three headers that are not pulled in by `articulus.hpp`:

```cpp
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>

articulus::DerivativeWorkspace<double> derivatives(model);   // scratch, reused like Workspace
const int nv = model.nv();
std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv);
articulus::rnea_derivatives(model, workspace, derivatives, q, v, a,
                            dtau_dq.data(), dtau_dv.data());

std::vector<double> ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv);
articulus::aba_derivatives(model, workspace, derivatives, q, v, tau,
                           ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

std::vector<double> Minv(nv * nv);
articulus::inverse_mass_matrix(model, workspace, q, Minv.data());
```

* `rnea_derivatives` returns $\partial\tau/\partial q$ and $\partial\tau/\partial v$ at
  the given $(q,v,a)$. ($\partial\tau/\partial a$ is the mass matrix $M(q)$ from `crba`.)
* `inverse_mass_matrix` returns $M(q)^{-1}$ directly from the articulated-body
  quantities (Featherstone's efficient recursion); it never factorizes or
  solves against a dense `M`.
* `aba_derivatives` returns $\partial a/\partial q$, $\partial a/\partial v$ and
  $\partial a/\partial\tau=M^{-1}$ for the acceleration `aba` would produce, in one fused traversal;
  pass an optional trailing `double* a` to also receive that acceleration.
* All matrices are dense, row-major, $n_v\times n_v$. The derivative with respect to
  $q$ is taken along the same local tangent directions $v$ lives in (every
  joint's motion subspace is configuration-independent and manifold joints use
  the body-local perturbation $q\,\exp(\delta q)$), so it is $n_v\times n_v$ even for
  joints with $n_q\ne n_v$. Both `rnea_derivatives` and `aba_derivatives` accept
  the same optional body-frame `external_forces` array as `rnea`/`aba`; the
  forces are treated as constant in their body frames.
* `DerivativeWorkspace` is a per-model scratch object like `Workspace` (it is
  not allocated per call). The scalar algorithms above are CPU-only.
* SIMD batch versions live in `articulus/simd` (headers
  `algorithm/simd/rnea_derivatives.hpp`, `inverse_mass_matrix.hpp` and
  `aba_derivatives.hpp`): `simd::rnea_derivatives(model, workspace, q, v, a[,
  external_forces], dtau_dq, dtau_dv)`, `simd::inverse_mass_matrix(model, workspace,
  q, Minv)` and `simd::aba_derivatives(model, workspace, q, v, tau[,
  external_forces], ddq_dq, ddq_dv, ddq_dtau[, a])`, plus `Batch`/`BatchView`
  overloads that take only the output pointers. Outputs use the same dense
  `nv x nv` batch layout as `simd::crba` (`out[(row * nv + column) * batch_size +
  environment]`). They need no `DerivativeWorkspace`: the `simd::Workspace`
  allocates its Minv/derivative scratch on the first call that needs it (so that
  first call allocates; later calls do not).
* CUDA versions live in `articulus::cuda` (headers `algorithm/cuda/rnea_derivatives.hpp`,
  `inverse_mass_matrix.hpp`, `aba_derivatives.hpp`): `cuda::rnea_derivatives(model,
  batch)`, `cuda::inverse_mass_matrix(model, batch)` and `cuda::aba_derivatives(model,
  batch)` work on the batch's own `q`, `v`, `a`/`tau` and external forces, like
  `cuda::rnea`/`aba`/`crba`. Results stay on the device and are read with
  `Batch::download_rnea_derivatives`, `download_inverse_mass_matrix` and
  `download_aba_derivatives` (or the `dtau_dq_device()`, `dtau_dv_device()`,
  `inverse_mass_matrix_device()`, `ddq_dq_device()`, `ddq_dv_device()` pointers), in the
  same `nv x nv` entry-major, environment-fastest layout as `download_mass_matrix`.
  The device scratch (about 150-250 KB per robot on a humanoid) is allocated on the
  first call that needs it. `aba_derivatives` also writes the primal accelerations and
  overwrites the `dtau/dq`, `dtau/dv` buffers (used as scratch).

#### JVP: one direction without the Jacobian

When only one (or a few) directional derivatives are needed at a given state, computing
them directly is cheaper than assembling a full `nv x nv` Jacobian and then contracting it:

```cpp
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>

articulus::JvpWorkspace<double> jvp(model);   // scratch, reused like Workspace
std::vector<double> tau(nv), dtau(nv);
articulus::rnea_jvp(model, workspace, jvp, q, v, a, dq, dv, da, tau.data(), dtau.data());

std::vector<double> Mx(nv);
articulus::mass_matvec(model, workspace, jvp, q, dq_direction, Mx.data());   // M(q) . x, no M

std::vector<double> aba_a(nv), aba_da(nv);
articulus::aba_jvp(model, workspace, jvp, q, v, tau_input, dq, dv, dtau,
                   aba_a.data(), aba_da.data());

std::vector<double> Minv_x(nv);
articulus::inverse_mass_matvec(model, workspace, jvp, q, dtau.data(), Minv_x.data());   // M(q)^-1 . x, no Minv
```

* `rnea_jvp` returns `tau` (same as `rnea`) and `dtau`, the directional derivative of `tau`
  in direction `(dq, dv, da)`, in one extra `O(N_b)` tree pass over `rnea` itself (about
  twice its cost) — never building `dtau_dq`/`dtau_dv`. It mirrors `rnea`'s own local-frame
  recursion rather than `rnea_derivatives`'s world-frame one, and accepts the same optional
  `external_forces` array, plus an optional `external_force_tangent` array (a capability
  `rnea_derivatives` does not have, since it holds external forces fixed).
* `mass_matvec` returns `M(q) . x` directly, without ever assembling `M`. It is the special
  case of `rnea_jvp` with `dq = dv = 0`, `da = x` (RNEA is affine in its acceleration
  argument), implemented as its own cheaper recursion that skips the then-provably-zero
  velocity tangent and the primal `rnea` pass entirely — it needs only `q` and `x`.
* `aba_jvp` returns `a` (same as `aba`) and `da`, the directional derivative of
  `a` in direction `(dq, dv, dtau)`. It is built from `rnea_jvp`, evaluated at the
  ABA-consistent acceleration with `da = 0`, plus a matrix-free application of `M(q)^{-1}`
  that reuses (not recomputes) the articulated-inertia factorization `aba` itself already
  leaves behind — never building `ddq_dq`/`ddq_dv` or a dense `Minv`. Models with mimic
  joints are supported too: the matrix-free solve instead reuses the constraint-embedding
  factorization `aba`'s cluster recursion leaves behind, through a second, RHS-only pass
  over the same elimination tree.
* `inverse_mass_matvec` returns `M(q)^{-1} . x` directly, without ever assembling
  `Minv`. It is `aba_jvp`'s own chain rule with `dq = dv = 0`, so the RNEA-JVP term `g`
  vanishes identically and no primal `aba`/`rnea` pass runs at all; what remains is the
  position-only articulated-inertia factorization `inverse_mass_matrix` itself already
  builds, followed by `aba_jvp`'s matrix-free backward/forward solve against it — needing
  only `q` and `x`, and cheaper than `inverse_mass_matrix` itself (which still has to
  assemble the dense `nv x nv` output). Models with mimic joints are supported the same
  way `aba_jvp` supports them.
* All four also have a packed CPU SIMD backend (headers `algorithm/simd/rnea_jvp.hpp`,
  `mass_matvec.hpp`, `aba_jvp.hpp`, `inverse_mass_matvec.hpp`): the exact same shared
  recursions evaluated on `Width` independent robots per pack, including mimic-model
  support, with the batch layout `simd::rnea`/`aba`/`crba` already use (coordinate-major,
  environment-fastest) --
  `simd::rnea_jvp(model, workspace, q, v, a, dq, dv, da[, external_forces,
  external_force_tangents], tau, dtau)`, `simd::mass_matvec(model, workspace, q, x, Mx)`,
  `simd::aba_jvp(model, workspace, q, v, tau, dq, dv, dtau[, external_forces,
  external_force_tangents], a, da)`, `simd::inverse_mass_matvec(model,
  workspace, q, x, z)`. They take no separate workspace of their own: the tangent scratch
  lives inside `Workspace<T, Width>`, allocated lazily on first use like the Minv/derivative
  scratch.
* All four also have a CUDA batch backend (headers `algorithm/cuda/rnea_jvp.hpp`,
  `mass_matvec.hpp`, `aba_jvp.hpp`, `inverse_mass_matvec.hpp`), one thread per robot,
  mirroring `cuda::aba`'s own `Batch<T>`-only call shape: `cuda::rnea_jvp(model, batch)`,
  `cuda::mass_matvec(model, batch)`, `cuda::aba_jvp(model, batch)`,
  `cuda::inverse_mass_matvec(model, batch)` (each with an optional trailing
  `cudaStream_t`). Tangent inputs go through `Batch::upload_dq`/`upload_dv`/`upload_da`/
  `upload_dtau`/`upload_external_force_tangent` and results through
  `Batch::rnea_jvp_dtau_device`/`mass_matvec_Mx_device`/`aba_jvp_da_device`/
  `inverse_mass_matvec_z_device` (or the generic `Batch::download`). `da` doubles as `mass_matvec`'s own
  input direction `x`, and `dtau` doubles as `inverse_mass_matvec`'s own `x`, the same
  role each plays on the scalar/SIMD backends; `aba_jvp`/`rnea_jvp` legitimately overwrite
  `Batch::a_data`/`tau_data` (same as `aba`/`rnea` themselves), so re-upload the original
  state between them if both are needed from the same inputs.
* As with `rnea_derivatives`/`aba_derivatives`, `dq` uses the same right (body-local)
  tangent layout as `v`, so it has length `nv` even when `nq != nv`.

#### VJP: one cotangent without the Jacobian

The reverse-mode companion to JVP: given a cotangent on `rnea`'s or `aba`'s own output
(e.g. the gradient of a scalar loss with respect to `tau` or `a`, backpropagated this
far), compute the cotangents on every input directly, again without ever assembling a
Jacobian:

```cpp
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>

articulus::VjpWorkspace<double> vjp(model);   // scratch, reused like Workspace
std::vector<double> tau(nv), q_bar(nv), v_bar(nv), a_bar(nv);
articulus::rnea_vjp(model, workspace, vjp, q, v, a, tau_bar, tau.data(),
                    q_bar.data(), v_bar.data(), a_bar.data());

std::vector<double> aba_a(nv), tau_bar_out(nv), q_bar2(nv), v_bar2(nv);
articulus::aba_vjp(model, workspace, vjp, q, v, tau_input, a_bar,
                   aba_a.data(), tau_bar_out.data(), q_bar2.data(), v_bar2.data());
```

* `rnea_vjp` returns `tau` (same as `rnea`) and `(q_bar, v_bar, a_bar)`, the cotangents of
  `tau_bar` (a cotangent on `tau`) with respect to `(q, v, a)`, in one extra `O(N_b)` tree
  pass — never building `dtau_dq`/`dtau_dv`/`M`. It reverses `rnea`'s own forward/backward
  recursion one pass at a time, each pass transposed directly against the primal code
  (not re-derived abstractly from the dense Jacobians), and satisfies the adjoint identity
  $\bar\tau\cdot\delta\tau=\bar q\cdot\delta q+\bar v\cdot\delta v+\bar a\cdot\delta a$ for
  every tangent direction `rnea_jvp` would accept, to floating-point precision (not just up
  to a finite-difference step). Models with mimic joints are supported: a mimic body's
  cotangent reduces onto its source scaled by the mimic multiplier, the adjoint of the
  forward projection `rnea`'s own mimic torque accumulation performs.
* `aba_vjp` returns `a` (same as `aba`) and `(tau_bar, q_bar, v_bar)`, the cotangents of
  `a_bar` (a cotangent on `a`) with respect to `(tau, q, v)`. From differentiating the
  identity $\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))\equiv\tau$ and dualizing:
  $\bar\tau=M(q)^{-1}\bar a=:z$ (the same matrix-free solve `aba_jvp` uses, reusing `aba`'s
  own cached articulated-inertia factorization — never building a dense `Minv`), then
  $\bar q=-\bar q_{\mathrm{rnea\_vjp}}(z)$, $\bar v=-\bar v_{\mathrm{rnea\_vjp}}(z)$ (i.e.
  `rnea_vjp`'s own `q_bar`/`v_bar` seeded with `tau_bar = z`, negated). Models with mimic
  joints are supported the same way `aba_jvp` supports them (the matrix-free solve reuses
  the constraint-embedding factorization through a second, RHS-only pass).
* Both also have a packed CPU SIMD backend (headers `algorithm/simd/rnea_vjp.hpp`,
  `aba_vjp.hpp`): the exact same shared recursions evaluated on `Width` independent robots
  per pack, including mimic-model support, with the same batch layout as `simd::rnea_jvp`/
  `aba_jvp` — `simd::rnea_vjp(model, workspace, q, v, a, tau_bar[, external_forces], tau,
  q_bar, v_bar, a_bar)`, `simd::aba_vjp(model, workspace, q, v, tau, a_bar[,
  external_forces], a, tau_bar, q_bar, v_bar)`. No separate workspace: the cotangent
  scratch lives inside `Workspace<T, Width>`, allocated lazily on first use.
* Both also have a CUDA batch backend (headers `algorithm/cuda/rnea_vjp.hpp`,
  `aba_vjp.hpp`), one thread per robot: `cuda::rnea_vjp(model, batch)`, `cuda::aba_vjp(model,
  batch)` (each with an optional trailing `cudaStream_t`). Cotangent inputs go through
  `Batch::upload_tau_bar`/`upload_a_bar` and results through
  `Batch::rnea_vjp_q_bar_device`/`v_bar_device`/`a_bar_device` and
  `Batch::aba_vjp_tau_bar_device`/`q_bar_device`/`v_bar_device` (or the generic
  `Batch::download`); `aba_vjp`/`rnea_vjp` legitimately overwrite `Batch::a_data`/`tau_data`
  (same as `aba`/`rnea` themselves), so re-upload the original state between them if both
  are needed from the same inputs.
* As with `rnea_jvp`/`aba_jvp`, `q_bar` uses the same right (body-local) tangent layout as
  `v_bar`, so it has length `nv` even when `nq != nv`. Neither function differentiates
  with respect to external forces; see the next section for that.

#### Derivatives with respect to external forces

`rnea_derivatives`/`aba_derivatives` hold `external_forces` fixed and return no
`dtau_dexternal`/`ddq_dexternal`, and there is no dedicated function for either: that
derivative is not a new thing to differentiate, it is already exactly the (transposed) body
Jacobian. By virtual work, $\partial\tau/\partial F_{\mathrm{ext},B}=J_B(q)^{\mathsf T}$ (the
body Jacobian of `jacobian.hpp`, transposed) and
$\partial\dot v/\partial F_{\mathrm{ext},B}=M(q)^{-1}J_B(q)^{\mathsf T}$, so a dedicated
function would only ever be a thin wrapper composing `jacobian`/`inverse_mass_matrix`
calls that already exist — not a new RNEA/ABA-style recursion.

Composing those two dense primitives is also not the cheapest way to get it. `rnea_jvp`/
`aba_jvp` already accept an `external_force_tangent` array for exactly this: a single
directional derivative in `O(N_b)`, with no `J_B` or `Minv` ever formed. Backward-propagating
one unit wrench component at body `B` through the tree (the same transfer `rnea`'s own force
propagation already does) produces that column of `J_B^{\mathsf T}` for free, and `aba_jvp`'s
matrix-free $M(q)^{-1}$ solve (reusing `aba`'s own cached $U$/$D$-factor) turns it directly
into the matching column of $\partial\dot v/\partial F_{\mathrm{ext},B}$ — so the dense
$n_v\times 6$ block for one body is six `rnea_jvp`/`aba_jvp` calls (one per wrench
component, `dq = dv = dtau = 0`, a unit `external_force_tangent`), each `O(N_b)`, not a new
recursion or a dense `Minv`. Articulus does not ship that looping wrapper; build it at the
call site if the dense block is needed.

#### Derivatives of integrate, difference and interpolate

The configuration operations have their own JVPs, VJPs and dense Jacobians, for custom
integrators ($q\oplus v\,dt$ outside `step`) and for costs on configuration residuals
($q_1\ominus q_0$ in IK or trajectory optimization):

```cpp
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>

std::vector<double> q_next(model.nq()), dq_next(nv), q_bar(nv), v_bar(nv);
articulus::integrate_jvp(model, q, v, dt, dq, dv, q_next.data(), dq_next.data());
articulus::integrate_vjp(model, q, v, dt, q_next_bar, q_bar.data(), v_bar.data());

std::vector<double> r(nv), dr(nv), q0_bar(nv), q1_bar(nv);
articulus::difference_jvp(model, q0, q1, dq0, dq1, r.data(), dr.data());
articulus::difference_vjp(model, q0, q1, r_bar, q0_bar.data(), q1_bar.data());

double alpha_bar = 0.0;
articulus::interpolate_vjp(model, q0, q1, alpha, q_bar_in, q0_bar.data(), q1_bar.data(), alpha_bar);

std::vector<double> dv_dq0(nv * nv), dv_dq1(nv * nv);
articulus::difference_derivatives(model, q0, q1, dv_dq0.data(), dv_dq1.data());
```

* Tangents and cotangents of a configuration (`dq`, `dq_next`, `q_bar`, ...) are in each
  joint's body tangent, in the layout of `v` (`nv` entries), like every other derivative of
  the library; Euclidean and angle joints are identity maps.
* `integrate_jvp(model, q, v, dt, dq, dv, q_next, dq_next)`,
  `difference_jvp(model, q_from, q_to, dq_from, dq_to, v, dv)` and
  `interpolate_jvp(model, q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq)` return the
  value and its tangent; the value output may be null (not computed) and tangent inputs
  null (zero). `dt` is a constant; `alpha` is differentiable (`dalpha`, `alpha_bar`).
* `integrate_vjp(model, q, v, dt, q_next_bar, q_bar, v_bar)`,
  `difference_vjp(model, q_from, q_to, v_bar, q_from_bar, q_to_bar)` and
  `interpolate_vjp(model, q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, alpha_bar)` are
  their transposes.
* `integrate_derivatives(model, q, v, dt, dq_next_dq, dq_next_dv)`,
  `difference_derivatives(model, q_from, q_to, dv_dq_from, dv_dq_to)` and
  `interpolate_derivatives(model, q_from, q_to, alpha, dq_dq_from, dq_dq_to, dq_dalpha)` build
  the dense `nv x nv` row-major Jacobians (`dq_dalpha` is a vector). They are
  block-diagonal over the joints, so prefer the products when only products are needed.
* No workspace is needed; the functions have `ModelView` overloads usable in device code.
  Fixed and mimic joints own no coordinates and are skipped. `difference` is discontinuous
  where a joint's relative rotation reaches $\pi$; the derivatives there are those of the
  branch returned (see the math document, Section "Derivatives of the configuration
  operations").
* SIMD (headers `algorithm/simd/configuration_{jvp,vjp,derivatives}.hpp`): the same names on
  `(model, workspace, ...)` with coordinate-major, robot-fastest arrays, and
  `simd::robot_major::` versions of the values, JVPs and VJPs; `dt`, `alpha` and `dalpha` are
  shared by the batch, `alpha_bar` is one entry per robot. The dense Jacobians are
  coordinate-major only, in the layout of `simd::rnea_derivatives`.
* CUDA (headers `algorithm/cuda/configuration_{jvp,vjp,derivatives}.hpp`): `cuda::` versions
  taking `(model, batch, ...)` and device pointers in the batch layout, float and double,
  with an optional trailing `cudaStream_t`.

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

## A few robots on CPU SIMD

`simd::Batch<T, Width>` combines the host state and one packed workspace. Each
SIMD lane is one independent robot; bodies and joints are still traversed in
the model's topological order. The default `Width` is the native width for the
scalar type, but it can be specified explicitly for testing or tuning.

```cpp
#include <articulus/simd.hpp>

constexpr int robots = 8;
const auto model = make_model<float>();
articulus::BatchState<float> input(model, robots);

// Fill input.q, input.v, and input.a in coordinate-major layout.
for (int robot = 0; robot < robots; ++robot) {
    input.q_at(0)[robot] = 0.1F * robot;
    input.v_at(0)[robot] = 0.0F;
    input.a_at(0)[robot] = 1.0F;
}

articulus::simd::Batch<float> batch(model, robots, 1);
batch.upload_state(input);                 // host-to-host copy
articulus::simd::rnea(model, batch);       // writes batch.tau_data()

articulus::BatchState<float> output(model, robots);
batch.download_tau(output);                // host-to-host copy
```

The low-level form is useful when application state already lives in flat
arrays and copies should be avoided:

```cpp
articulus::simd::Workspace<float> workspace(model, robots, 1);
articulus::simd::rnea(model, workspace,
    input.q.data(), input.v.data(), input.a.data(), input.tau.data());
```

The façade and low-level forms use the same workspace and algorithms. The
façade's `upload_state` and `download_*` names deliberately match CUDA so an
application can select a backend without changing its state-management code.
On SIMD they are ordinary host copies; for maximum throughput, update the
batch's resident state through `q_data()`, `v_data()`, `a_data()`, and
`tau_data()` directly.

When the application already owns the state arrays, use the non-owning
`BatchView` to avoid the `Batch` state copy entirely:

```cpp
articulus::simd::Workspace<float> workspace(model, robots, 1);
articulus::simd::BatchView<float> batch(model, workspace, input);
articulus::simd::rnea(model, batch);        // reads input, writes input.tau
articulus::simd::aba(model, batch);         // reads input.tau, writes input.a
```

The center of mass and the Jacobian derivatives take the same batch state. `Vec3` outputs are
indexed by robot, matrices are column-major and environment-fastest like the batched
Jacobians:

```cpp
std::vector<articulus::Vec3<float>> com(robots), vcom(robots), acom(robots);
articulus::simd::center_of_mass(model, batch, com.data(), vcom.data(), acom.data());

std::vector<float> Jcom(3 * model.nv() * robots), dJ(6 * model.nv() * robots);
articulus::simd::center_of_mass_jacobian(model, batch.workspace(), batch.q_data(), Jcom.data());
articulus::simd::body_jacobian_time_derivative(model, batch, body, dJ.data());

// several targets: cache the joint columns and their rates once
articulus::simd::compute_jacobians_time_derivative(model, batch);
articulus::simd::body_jacobian_time_derivative(model, batch.workspace(), body, dJ.data());
```

`BatchView` stores pointers to the supplied `BatchState` (or to caller-owned
coordinate-major arrays) and does not copy them. Its workspace can either be
owned by the view or supplied by the caller, as above. The referenced state and
workspace must outlive the view.

The optional workspace thread count controls parallel execution across packed
robot groups. `1` is serial, a positive value selects that many participating
threads, and `0` chooses hardware concurrency capped by the number of packed
groups:

```cpp
articulus::simd::Batch<float> batch(model, robots, 0); // automatic threading
// or: articulus::simd::Workspace<float> workspace(model, robots, 4);
```

Each worker owns no additional robot state and processes complete SIMD groups;
the joint/body recursion inside a group remains in model order. A workspace is
intended for one algorithm call at a time and should be reused by the calling
thread across the simulation or control loop.

### Allocation, memory, and batch size

A SIMD `Workspace` (and the `Batch` that owns one) allocates all of its scratch
and starts its worker threads when it is constructed; a `Batch` also sizes its
Jacobian and external-force buffers then. After that no algorithm call
allocates, at any thread count and for any batch size: forward kinematics,
frame updates, body and frame velocities and accelerations, RNEA, ABA, CRBA,
Jacobians, and the configuration helpers (`integrate`, `difference`,
`interpolate`, `distance`, `zero`, `neutral`, `random_configuration`,
`is_configuration_valid`), including uploading and clearing external forces.
Unlike `rnea`/`aba`, `crba` has no dedicated `Batch` output storage; pass a
caller-owned buffer, sized `model.nv() * model.nv() * batch_size`, the same
way `body_jacobian`/`frame_jacobian` take a caller-owned buffer.
`tests/simd/allocation_tests.cpp` counts every heap allocation, on every thread,
across those calls on a batch whose size is not a multiple of the pack width,
starting with the first call after construction, with 1, 2, and 3 threads, an
automatic thread count, and more threads than packs. The `download_*` methods only fill the
vectors you pass, which must already have the required size.

A trailing partial pack of robots runs through the same packed kernels as the
others (missing lanes are zero-filled and never written back), so a robot's
result does not depend on its position in the batch. `random_configuration`
samples robots serially, in order, from the generator you pass, so a given seed
reproduces the scalar sampler's configurations exactly.

Most of a workspace grows linearly with the batch size: a 4,096-robot `Batch` of
Go2 in double precision on AVX2 takes about 95 MB, or 23 KB per robot, with about
0.8 KB per packed group for each registered frame. Scratch used only inside a
dynamics pass (forces, articulated-body and composite inertias) is held once per
worker instead, so it grows with the thread count and not with the batch. Memory
scales with the number of bodies, and the articulated-body storage is sized by each
joint's degrees of freedom, so one-DoF joints do not pay for a six-DoF worst case.

Algorithms with large outputs (CRBA, the inverse mass matrix, the RNEA and ABA
derivatives, the body, frame and COM Jacobians and their time derivatives, the
Coriolis matrix and the dense configuration Jacobians) write a tile of up to 64
robots into a per-worker staging block first and copy each output entry out as one
contiguous run. Their outputs keep one row of `batch_size` robots per entry, and
written robot by robot such rows evict each other in the cache when they are a
multiple of 4 KiB apart (512, 1,024, 2,048, 4,096, ... robots in double precision).
The workspace reserves that staging at construction when the batch is large enough
for tiles: 1 MB with one worker, 256 KB per worker otherwise (4 MB with 16 workers),
so that the workers' staging stays in their own caches.

The SIMD backend targets batches of up to about 2,000 robots: on the benchmark machine
the time per robot for ABA, RNEA and their JVPs and VJPs stays within about 15% from 64
to 2,048 robots on one core, and falls with eight workers. Full analytical derivatives
rise earlier, above about 1,000 robots. See
[Per-robot parameters](benchmarks.md#per-robot-parameters). For thousands of robots,
prefer CUDA.

CUDA and SIMD use different external-force storage because CUDA retains the
array-of-`SpatialForce` upload API while SIMD uses component-major storage for
contiguous vector loads:

```cpp
std::vector<float> external(
    static_cast<std::size_t>(6) * model.num_bodies() * robots);
batch.upload_external_forces(external);
articulus::simd::rnea(model, batch);
batch.clear_external_forces();
```

The SIMD workspace pads the final group with zero-filled lanes. Those tail
lanes are never written to scalar outputs, so arbitrary batch sizes are valid.

SIMD kinematics follows the scalar three-function pattern, operating on every
robot in the batch:

```cpp
std::vector<articulus::SpatialMotion<float>> body_velocities(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<float>> frame_velocities(
    static_cast<std::size_t>(model.num_frames()) * robots);

articulus::simd::forward_frame_velocities(model, batch,
    body_velocities.data(), frame_velocities.data(),
    articulus::ReferenceFrame::LocalWorldAligned);

std::vector<articulus::SpatialMotion<float>> body_accelerations(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<float>> frame_accelerations(
    static_cast<std::size_t>(model.num_frames()) * robots);
articulus::simd::forward_frame_accelerations(model, batch,
    body_accelerations.data(), frame_accelerations.data());
```

Use `forward_velocities` or `forward_accelerations` when only body results are
needed. Use `update_frames`, `update_frame_velocities`, or
`update_frame_accelerations` when the corresponding body pass has already been
run in the same workspace. The `Batch` overloads read resident state and the
low-level `Workspace` overloads accept explicit coordinate-major `q`, `v`, and
`a` arrays.

When only one frame is needed, avoid the all-frame propagation and unpack just
the selected frame:

```cpp
std::vector<articulus::SpatialMotion<float>> tool_velocity(robots);
articulus::simd::forward_velocities(model, batch);
articulus::simd::frame_velocity(
    model, batch, tool_frame, tool_velocity.data(), articulus::ReferenceFrame::LocalWorldAligned);

std::vector<articulus::SpatialMotion<float>> tool_acceleration(robots);
articulus::simd::forward_accelerations(model, batch);
articulus::simd::frame_acceleration(
    model, batch, tool_frame, tool_acceleration.data());
```

The target operation evaluates the selected frame for every robot using SIMD
packed arithmetic; it does not update unrelated frame entries. The output
arrays contain one value per robot, unlike all-frame output, which is
frame-major.

### Robot-major arrays

Arrays stored one robot after another (`q[robot * nq + coordinate]`, the
default `(batch, dims)` layout of a framework tensor) do not need a transpose.
`simd::robot_major` runs RNEA, ABA, the mass-matrix products and their JVPs and
VJPs on them directly, for both inputs and outputs:

```cpp
articulus::simd::robot_major::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
```

These overloads take no external forces. Everything else uses the
coordinate-major layout above.

## Many robots on CUDA

CUDA separates the host model from its device copy. Construct the
`DeviceModel` once, then construct a `cuda::Batch` for the desired number of
robots:

```cpp
#include <articulus/cuda.hpp>

using T = float;
const auto model = make_model<T>();
articulus::cuda::DeviceModel<T> device_model(model);
articulus::cuda::Batch<T> batch(
    device_model, 4096, articulus::cuda::LaunchConfig::automatic_config());

articulus::BatchState<T> input(model, batch.batch_size());
// Fill input using the shared BatchState layout.
batch.upload_state(input);                 // host-to-device copies
articulus::cuda::rnea(device_model, batch);
cudaDeviceSynchronize();

articulus::BatchState<T> output(model, batch.batch_size());
batch.download_tau(output);                // device-to-host copy
```

CUDA ABA uses the state `tau` buffer as its input and writes the state `a`
buffer:

```cpp
batch.upload_tau(input);
articulus::cuda::aba(device_model, batch);
cudaDeviceSynchronize();
batch.download_accelerations(output);
```

CRBA only needs `q`, already uploaded above; `Batch` allocates and owns its
mass-matrix device storage lazily, on first use:

```cpp
articulus::cuda::crba(device_model, batch);
cudaDeviceSynchronize();
std::vector<T> mass_matrix(
    static_cast<std::size_t>(model.nv()) * model.nv() * robots);
batch.download_mass_matrix(mass_matrix);   // row-major per robot,
                                            // environment-fastest across robots
```

CUDA uses the same high-level operation names as the scalar and SIMD paths;
the batch owns device-resident inputs and scratch, and results are downloaded
explicitly:

```cpp
articulus::cuda::forward_frame_kinematics(device_model, batch);
cudaDeviceSynchronize();
std::vector<articulus::SE3<T>> body_poses(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SE3<T>> frame_poses(
    static_cast<std::size_t>(model.num_frames()) * robots);
batch.download_body_poses(body_poses);
batch.download_frame_poses(frame_poses);

articulus::cuda::forward_frame_accelerations(device_model, batch);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> body_accelerations(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<T>> frame_accelerations(
    static_cast<std::size_t>(model.num_frames()) * robots);
batch.download_body_accelerations(body_accelerations,
    articulus::ReferenceFrame::LocalWorldAligned);
batch.download_frame_accelerations(frame_accelerations,
    articulus::ReferenceFrame::LocalWorldAligned);
```

For a single target frame, the CUDA path provides the same scope without
copying all frame results:

```cpp
articulus::cuda::forward_velocities(device_model, batch);
articulus::cuda::frame_velocity(device_model, batch, tool_frame);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> tool_velocity(robots);
batch.download_frame_velocity(tool_frame, tool_velocity);

articulus::cuda::forward_accelerations(device_model, batch);
articulus::cuda::frame_acceleration(
    device_model, batch, tool_frame, articulus::ReferenceFrame::LocalWorldAligned);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> tool_acceleration(robots);
batch.download_frame_acceleration(
    tool_frame, tool_acceleration, articulus::ReferenceFrame::LocalWorldAligned);
```

Local target downloads copy one frame-major device slice. LocalWorldAligned and World target
downloads additionally copy only the selected frame's parent-body poses for
axis (and, for World, origin) conversion.

Use `forward_kinematics`, `update_frames`, `forward_velocities`, or
`update_frame_velocities` when only the corresponding results are needed. The
CUDA `Batch` overloads have the same split/combined lifecycle as the scalar and
SIMD workspaces; only the storage and synchronization boundary differs.

The CUDA API also supports caller-owned device buffers for configuration
algorithms. For example, `cuda::integrate` accepts device pointers for `q`,
`v`, and `q_next`; the convenience overload `cuda::integrate(model, batch,
dt)` operates on the batch's resident buffers.

The CUDA center of mass and Jacobian derivatives keep their results on the device, like the
other batched Jacobians; vectors are component-major (`out[c * robots + robot]`) and
matrices column-major, environment-fastest:

```cpp
articulus::cuda::center_of_mass_acceleration(device_model, batch);  // position, velocity, acceleration
articulus::cuda::center_of_mass_jacobian(device_model, batch);
articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
articulus::cuda::body_jacobian_time_derivative(device_model, batch, body);
// several targets: cache the joint columns and their rates once; later derivative calls reuse them
articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
cudaDeviceSynchronize();
std::vector<T> com(3 * robots), Jcom(3 * model.nv() * robots), dJ(6 * model.nv() * robots);
batch.download_center_of_mass(com);                       // also _velocity, _acceleration
batch.download_center_of_mass_jacobian(Jcom);             // also _time_derivative
batch.download_jacobian_time_derivative(dJ);
```

Each call reuses the batch's cached poses, velocities and accelerations when they are valid.
A download before its computation, or after new poses or a new state invalidated it, throws
`std::logic_error`.

Kernel launches are asynchronous with respect to the host. Synchronize before
reading results or measuring an end-to-end operation. A batch may use a fixed
block size or automatic occupancy-based selection:

```cpp
batch.set_launch_config({256});
batch.set_launch_config(articulus::cuda::LaunchConfig::automatic_config());
```

The automatic choice is cached per kernel family. For small batches, ABA and its
JVP and VJP also keep each robot's per-body scratch in shared memory (see
`LaunchConfig::block_scratch` in [core.md](core.md)); `{256, false}` keeps them on
the workspace kernels as well. Model and batch allocations
should happen outside the real-time loop; the runtime loop should generally
only upload changed state, launch algorithms, and download required outputs.

## Different parameters per robot

A `Model` does not change once it is in use. For another gravity or other inertias for every robot,
build a new model; for different values per robot of a batch, upload them to the batch:

```cpp
const articulus::Model<double> moon = model.with_gravity({ 0.0, 0.0, -1.62 });
const articulus::Model<double> heavier = model.with_inertia(body, payload_inertia);

// inertias[body * batch_size + robot] and one gravity vector per robot
batch.upload_inertias(inertias);
batch.upload_gravity(gravity);

// A reset of some robots: inertias[body * robots.size() + i] for robots[i]
batch.upload_inertias(robots, some_inertias);

batch.clear_parameter_overrides(); // back to the model's values; frees the memory
```

`batch` is a `simd::Batch`, a `simd::Workspace`, or a `cuda::Batch`, and every dynamics, derivative and
center-of-mass algorithm then uses each robot's own values. Link placements, joint axes and topology
stay the same for all robots. Uploads compute derived values on the host, so use them for resets
rather than every step; [benchmarks.md](benchmarks.md#per-robot-parameters) has the costs. A `cuda::Batch`
also takes the parameters from device memory, batch first, with no host transfer or synchronization:

```cpp
// mass[i * num_bodies + body], com[(i * num_bodies + body) * 3 + axis], inertia_com[... * 9 + entry]
// for robot robots[i] (robots = nullptr: every robot, count = batch size), all device pointers
batch.upload_inertias_device(mass, com, inertia_com, robots, count, stream);
batch.upload_gravity_device(gravity, robots, count, stream);            // gravity[i * 3 + axis]
batch.upload_armature_device(armature, robots, count, stream);          // armature[i * nv + coordinate]
batch.upload_friction_device(friction, velocity_scale, robots, count, stream);   // damping too
```

They are ordered only against `stream` (and capture in a CUDA graph), and the values are not checked; a
robot outside the batch is skipped.

### Frame kinematics and their derivatives

`frame_kinematics` computes the world poses, velocities and accelerations of a list of frames in one pass, the motions
in the frames' own axes or, with a last `reference` argument, `LocalWorldAligned` or `World` (as `express_motion`), and
`frame_kinematics_jvp` and `frame_kinematics_vjp` the closed-form tangents and cotangents of the local ones, without
assembling a Jacobian. `center_of_mass_vjp` is `J_com(q)^T c`; its JVP is the center-of-mass velocity at `v = dq`.

```cpp
const int frames[] = { left_foot, right_foot };
articulus::frame_kinematics_vjp(model, workspace, vjp, q, v, a, frames, 2,
    pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);   // any bar may be nullptr
```

`frame_jacobian_jvp` and `frame_jacobian_vjp` give the tangent and cotangent of a frame's local Jacobian with no
second-order tensor, and `body_jacobian_jvp` and `body_jacobian_vjp` those of a body's. Only the target's ancestors are
visited. `center_of_mass_jacobian_jvp` and
`center_of_mass_jacobian_vjp` do the same for `J_com(q)`, over the whole tree: the tangent is
`center_of_mass_jacobian_time_derivative` at `v = dq`, and the cotangent is one pass from the root and one back.

A pose's tangent and cotangent live on the frame's local twist, angular first. `simd::` takes every array per robot,
`simd::robot_major::` reads and writes `(batch, dims)` arrays, and `cuda::` takes device arrays. As for RNEA, the
tangents are in `algorithm/frame_kinematics_jvp.hpp` and the cotangents in `algorithm/frame_kinematics_vjp.hpp`, with
the same names under `algorithm/simd/` and `algorithm/cuda/`.

## Nonlinear effects, the Coriolis matrix and centroidal dynamics

`nonlinear_effects(q, v)` is `rnea(q, v, 0)`: `C(q, v) v + g(q)`, plus damping, friction and any external forces, as
RNEA has them. `coriolis_matrix` is Pinocchio's factorization, in which `dM/dt - 2C` is skew-symmetric. It collects
velocity products only, so `C v + g` equals `nonlinear_effects` on a model with no damping or friction.
`nonlinear_effects_jvp` and `nonlinear_effects_vjp` are in `algorithm/nonlinear_effects_jvp.hpp` and
`algorithm/nonlinear_effects_vjp.hpp`.

```cpp
articulus::nonlinear_effects(model, workspace, q, v, h);                 // nv values
articulus::DerivativeWorkspace<double> derivatives(model);
articulus::coriolis_matrix(model, workspace, derivatives, q, v, C);      // C[row * nv + column]
articulus::coriolis_matvec(model, workspace, q, v, x, y);                // C x, without forming C
articulus::coriolis_transpose_matvec(model, workspace, q, v, x, y);      // C^T x
```

`generalized_gravity` is `g(q)` alone, `rnea(q, 0, 0)` without external forces, and the gradient of the potential
energy. The kinetic energy is `1/2 v^T M v` for the `M` that `crba` reports, armature included, and its gradient in `q`
holds the joint velocities fixed (for a floating base, the body velocities, in which it does not depend on the pose).
Each costs one pass, and one more for a gradient:

```cpp
articulus::generalized_gravity(model, workspace, q, g);                  // nv values
articulus::generalized_gravity_jvp(model, workspace, q, dq, g, dg);
articulus::generalized_gravity_vjp(model, workspace, q, g_bar, g, q_bar);
double V = articulus::potential_energy(model, workspace, q, q_bar);      // q_bar (optional) = g(q)
double T = articulus::kinetic_energy(model, workspace, q, v, q_bar, v_bar);  // v_bar = M v
```

The centroidal functions use Pinocchio's convention, at the center of mass in world axes, in Articulus's order:
**angular first**, where Pinocchio stores the linear part first. The time variation is the plain derivative with no
gravity, so its linear part is `m a_com`, and the wrench at a free root is `m (a_com - g)`.

```cpp
articulus::centroidal_momentum(model, workspace, q, v, h);               // h[0..3] angular, h[3..6] linear
articulus::centroidal_momentum_time_variation(model, workspace, q, v, a, h, dh);
articulus::centroidal_map(model, workspace, q, A);                       // A_G, A[column * 6 + entry]
articulus::centroidal_map(model, workspace, q, v, A, inertia, h);        // with the composite inertia, 6 x 6
articulus::centroidal_map_time_variation(model, workspace, q, v, dA);    // dh = A_G a + dA_G v
articulus::centroidal_map_transpose_matvec(model, workspace, q, f, y);   // A_G^T f, without forming A_G
articulus::centroidal_dynamics_derivatives(model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
```

`centroidal_map_matvec` is `A_G x`, the momentum of `x`; `centroidal_map_time_variation_matvec` and
`centroidal_map_time_variation_transpose_matvec` are `dA_G x` and `dA_G^T f`. Every product has a closed-form `_jvp`
and `_vjp`, with no second-order tensor and one or two passes over the tree, including those second order in `q`:

```cpp
articulus::coriolis_matvec_jvp(model, workspace, jvp, q, v, x, dq, dv, dx, y, dy);
articulus::coriolis_matvec_vjp(model, workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
articulus::centroidal_momentum_vjp(model, workspace, vjp, q, v, h_bar, q_bar, v_bar, h);
articulus::centroidal_map_time_variation_matvec_vjp(model, workspace, vjp, q, v, x, h_bar, q_bar, v_bar, x_bar, h);
```

The dense `C`, `A_G` and `dA_G` have their own derivatives, one forward and one backward pass each instead of one
matrix-free product per column. Cotangents and tangents have the layout of the matrix they belong to:

```cpp
articulus::coriolis_matrix_jvp(model, workspace, derivatives, q, v, dq, dv, C, dC);          // C may be null
articulus::coriolis_matrix_vjp(model, workspace, derivatives, q, v, C_bar, q_bar, v_bar);
articulus::centroidal_map_vjp(model, workspace, derivatives, q, A_bar, q_bar);
articulus::centroidal_map_time_variation_jvp(model, workspace, derivatives, q, v, dq, dv, dA, ddA);
articulus::centroidal_map_time_variation_vjp(model, workspace, derivatives, q, v, dA_bar, q_bar, v_bar);
```

The tangent of `A_G` along `dq` needs no function of its own: it is `centroidal_map_time_variation(q, dq)`.

`simd::` and `simd::robot_major::` take the same arrays per robot (an energy is `energy[robot]`), and honor per-robot
parameters. `cuda::` reads the
state from the batch, with `x` in its `a`, `dx` in its `da` and `y_bar` in its `tau_bar`, writes coordinate results to
`tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`, and takes 6-vectors and maps as device arrays
(`cuda::centroidal_map_columns` for `A_G`, `dA_G` and the inertia together). The dense derivatives read `dq` and `dv`
from the batch as well, take their matrices and cotangents as device arrays and leave `q_bar` and `v_bar` in
`rnea_vjp_*_bar_device`.

## Contacts

The inverse-dynamics formulations (whole-body QPs, direct transcription, MPC) treat the accelerations `a` and the
contact forces `lambda` as unknowns and enforce `M a + h - Jc^T lambda = tau` and `Jc a + dJc v = 0`. Contacts are an
optional input of the dynamics: a `ContactSet` lists frames, each with a point force (3 values) or a wrench (6, torque
first) in `Local`, `LocalWorldAligned` (world axes at the frame) or `World` (world axes about the world origin)
coordinates; for a point force `World` means world axes. The forces are one array in the set's order, those the
environment applies to the robot.

```cpp
#include <articulus/algorithm/contacts.hpp>      // contact_jacobian, contact_jacobian_transpose_matvec, contact_acceleration
#include <articulus/algorithm/contacts_vjp.hpp>  // their VJPs (contacts_jvp.hpp: their JVPs)

const articulus::ContactSet<double> contacts(model, {
    { left_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
    { right_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
    { hand, articulus::ContactKind::Wrench, articulus::ReferenceFrame::Local },
});
const articulus::ContactForces<double> forces { &contacts, lambda };   // contacts.force_dimension() values

articulus::rnea(model, workspace, q, v, a, nullptr, forces, tau);       // tau = M a + h - Jc^T lambda
articulus::aba(model, workspace, q, v, tau, nullptr, forces, a);        // a = M^-1 (tau - h + Jc^T lambda)
articulus::contact_jacobian(model, workspace, contacts, q, Jc);         // Jc[column * force_dimension + row]
articulus::contact_jacobian_transpose_matvec(model, workspace, forces, q, y);   // Jc^T lambda, without Jc
articulus::contact_acceleration(model, workspace, contacts, q, v, a, r);        // the contact residual
```

The `nullptr` is the body wrenches `external_forces`, which add to the contacts. `rnea_jvp`, `aba_jvp` and
`nonlinear_effects_jvp` read the forces' tangent from `ContactForces::tangents`, the VJPs write `lambda_bar` to
`ContactForces::cotangents`, and `rnea_derivatives` and `aba_derivatives` include the rotation of the forces given in
world coordinates. The derivatives in `lambda` are `-Jc^T` and `M^-1 Jc^T`, from `contact_jacobian`. The residual is the
classical acceleration of each point contact and the time derivative of each wrench contact's twist, in the contact's
coordinates and without gravity. It equals `Jc a + dJc v` except for a point contact in `Local` axes, where the
classical acceleration adds `w x (Jc v)`, which vanishes at a contact at rest.

`simd::` takes one set for the batch and each robot's forces, `forces[entry * batch + robot]` (in
`simd::robot_major::`, `forces[robot * force_dimension + entry]`), in the same overloads. On CUDA the set and the
forces are batch state, like the external forces: `Batch::upload_contacts(contacts)`, `upload_contact_forces(...)`,
`upload_contact_force_tangent(...)`, and `contact_force_bar_device()` for the VJPs' `lambda_bar`; `clear_contacts()`
detaches the set. The math is in [articulus_math.pdf](articulus_math.pdf), Section "Contacts".

## Constrained dynamics

The forward dynamics under contacts solve `M a + h - Jc^T lambda = tau` and `contact_acceleration(q, v, a) + gamma = 0`
for the accelerations and the forces together, with `lambda` in the contacts' coordinates as above:

```cpp
#include <articulus/algorithm/constrained_dynamics.hpp>              // constrained_aba, impulse_dynamics, delassus
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>  // (_jvp.hpp, _vjp.hpp: tangents, cotangents)

articulus::ConstraintSettings<double> settings;           // Recursive solver, adaptive mu, tolerance 1e-10
const auto result = articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);
if (result.residual > settings.tolerance) { /* not converged in settings.max_iterations refinements */ }

settings.Kp = 100.0; settings.Kd = 20.0;                  // Baumgarte: r + Kd Jc v + Kp e = 0
articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda, references);
// references: 7 values per contact, a unit quaternion (w, x, y, z) and a position, as a free-flyer configuration

settings.warm_start = true;                              // start from the forces already in lambda:
articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);   // e.g. the previous step's

articulus::impulse_dynamics(model, workspace, contacts, q, v, restitution, settings, v_plus, impulse);
articulus::delassus(model, workspace, contacts, q, G, damping);   // Jc M^-1 Jc^T + damping I, column-major
```

The `Recursive` solver is a proximal iteration whose inner solve is ABA with each contact's constrained directions
added to its body's inertia, `O(N)` per refinement; `mu` is the proximal parameter (each refinement shrinks the error by
`mu / (mu + sigma)` along an eigenvalue `sigma` of the Delassus matrix) and decreases from `mu` to `mu_min` when the
refinements stall. With `warm_start` it starts from the forces already in `lambda` (`impulse` for `impulse_dynamics`)
instead of zero; in a simulation loop the previous step's forces typically leave nothing to refine. The `Direct` solver
factors the mass matrix from CRBA on the tree's sparsity, forms the Delassus matrix from that factor and factors it,
exact whenever it is not singular; it ignores `warm_start`. `constrained_aba_jvp`, `_vjp` and `_derivatives` (and the
same for `impulse_dynamics`) are the derivatives of the converged solution by the implicit function theorem; the
references are constants. The dense `_derivatives` take their primal from the solver of the settings, and with
`Direct` from the factors they build anyway.

> [!TIP]
> **Pick `Direct` for the dense derivatives.** A dense derivative has one column per coordinate, and every column is a
> solve with the same constraint matrix, so the `_derivatives` functions always factor it (CRBA, the tree-sparse factor
> of the mass matrix, the Delassus matrix). With `Direct` the primal comes out of those factors almost for free; with
> `Recursive` (the default) the iterative solve runs first, so that the primal matches `constrained_aba` or
> `impulse_dynamics` with the same settings exactly, warm start included. That costs one extra iterative solve. For a
> single direction, the `_jvp` and `_vjp` functions (which `articulus.torch` uses) are much cheaper than a dense
> matrix, with either solver.

`simd::` takes the batch in both
layouts (references `[(contact * 7 + entry) * batch + robot]`, or robot-major), with the dense derivatives
coordinate-major only; `cuda::` runs on the batch's attached set and state, with each robot's status from
`Batch::download_constraint_status`.

> [!WARNING]
> **Redundant contacts.** When the contacts are redundant (for example four foot wrenches on flat ground, or a wrench
> and a point on the same frame) the Delassus matrix is singular: the accelerations are unique, the forces are not.
>
> - **Forces:** both solvers return the forces of **least norm in the contacts' frames**. For point contacts and for
>   `Local` or `LocalWorldAligned` wrenches that is also the least-norm `lambda`; for `World` wrenches it is not.
> - **Warm start:** the recursive solver keeps the guess's part along the redundancy: with `warm_start` the forces are
>   those **nearest the guess** in the contacts' frames, not those of least norm.
> - **Tangents:** `dlambda` is the least-norm solution of the linearized system. It omits the change of the forces
>   along the redundancy, which is nonzero when the redundancy turns with `q`. `Jc^T lambda` and the accelerations'
>   derivatives are exact.
> - **Cotangents:** the VJPs **project `lambda_bar`** onto what can change the least-norm forces (the range of the
>   frame-space Delassus matrix); without it the cotangent system has no solution. The VJPs stay the exact adjoints of
>   the JVPs.
> - **Accuracy:** the forces' error is about `tolerance` over the Delassus matrix's smallest nonzero eigenvalue.
>   `float` resolves condition numbers well below `1e5` only; at a kinematic singularity `float` does not converge and
>   `result.residual` stays above the tolerance.
> - **Roundoff:** the recursive solution carries a roundoff of about `epsilon / mu` of its size (`4e-11` on
>   accelerations of size 100 at the default `mu = 1e-4`). Finite-difference checks of it need `mu >= 1e-2` or a step
>   well above that; the analytic derivatives do not depend on it.

The math is in [articulus_math.pdf](articulus_math.pdf), Section "Constrained dynamics".

## Semi-implicit Euler steps

A step advances every robot by one semi-implicit Euler step, `v' = v + dt a` then `q' = integrate(q, v', dt)` (the
floating base on SE(3), every joint on its own group), with `a` from `aba` (given contact forces optional) or from
`constrained_aba`. Both take body-local wrenches (`external_forces`, in `aba`'s batch layout
`[(body * 6 + component) * batch_size + robot]`, in both namespaces), and the forces of a second contact set (the
`applied` forces) enter the constrained step as `tau + J_a^T f_a`. The JVPs and VJPs are those of the composition; tangents and cotangents of `q` are in the
tangent layout of `v`, as for `aba_vjp`.

```cpp
#include <articulus/algorithm/simd/step.hpp>

simd::step(model, ws, q, v, tau, dt, q_next, v_next);                     // outputs may be q and v
simd::step(model, ws, q, v, tau, dt, articulus::ContactForces<double> { &contacts, forces }, q_next, v_next);
simd::step_jvp(model, ws, q, v, tau, dq, dv, dtau, dt, q_next, v_next, dq_next, dv_next);
simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, tau_bar);
simd::step(model, ws, q, v, tau, dt, body_wrenches, &given, q_next, v_next);   // either may be null

const articulus::ContactForces<double> applied { &wrenches, wrench_values };    // optional
simd::constrained_step(model, ws, contacts, q, v, tau, dt, settings, q_next, v_next, lambda, references, &applied,
    body_wrenches);
simd::constrained_step_vjp(model, ws, contacts, q, v, tau, dt, v_next, q_next_bar, v_next_bar, lambda_bar, settings,
    lambda, q_bar, v_bar, tau_bar, references, &applied, body_wrenches);   // applied.cotangents receives f_a's
```

The VJPs take the step's own `v_next` and recompute the dynamics; a null `q_next_bar`, `v_next_bar` or `lambda_bar` is
zero. Given forces' tangents and cotangents go through `ContactForces::tangents` and `::cotangents`, as for `aba`; the
body wrenches' tangents are a JVP argument (`external_force_tangents`), and their cotangent is `J_i(q) tau_bar`, the
bodies' local velocities at `v = tau_bar` (`forward_velocities`), so no VJP returns it. With
`settings.warm_start`, `lambda` is also the solver's initial guess (pass the previous step's). `simd::robot_major::` has
the same functions (taking the contact forces by pointer, null for none); the scratch is allocated in the workspace on
the first call.

`cuda::step`, `step_jvp`, `step_vjp`, `constrained_step`, `constrained_step_jvp` and `constrained_step_vjp` run on the
batch's uploaded state, tangents and attached contact set, into device arrays of the caller in the batch layout (which
may be the batch's own `q_data()` and `v_data()`). They read the batch's uploaded body wrenches (and their tangents), as
`cuda::aba` and `cuda::constrained_aba` do. A batch holds one contact set, so applied forces go into `tau`: compute
`J_a^T f_a` with `cuda::contact_jacobian_transpose_matvec` on a batch holding their set and add it before uploading;
its cotangent is the step's `tau_bar`.

## Armature, damping and friction

These are off by default. A model can apply them to its joints, per velocity coordinate:

```cpp
const articulus::Model<double> geared = model.with_armature(armature)   // nv values
    .with_damping(damping)                                              // nv values
    .with_friction(friction, 0.1);                                      // nv values, velocity scale
```

Inverse dynamics is then

```text
tau = M(q) a + C(q, v) + g(q) + armature a + damping v + friction v / sqrt(v^2 + scale^2)
```

and every dynamics algorithm, derivative, JVP and VJP follows from it, on all backends: the mass matrix gains the
armature on its diagonal, and forward dynamics treats the damping and friction terms as torques that oppose the motion.
Friction is a smooth version of Coulomb friction, because a true sign function has no useful gradient. A smaller scale
is closer to Coulomb friction but stiffer: the largest slope is `friction / scale`, which can make gradients large and
explicit integration unstable. `with_friction` also takes one scale per coordinate.

Values on a model are shared by all robots of a batch, with no per-robot memory. A batch can give each robot its own,
in the layout of `q` and `v`:

```cpp
// values[coordinate * batch_size + robot]
batch.upload_armature(armature);
batch.upload_damping(damping);
batch.upload_friction(friction, velocity_scale);

// A reset of some robots: values[coordinate * robots.size() + i] for robots[i]
batch.upload_damping(robots, some_damping);

batch.clear_parameter_overrides(); // back to the model's values; frees the memory
```

A URDF `<dynamics>` tag fills in `joint_info()`, which is only descriptive until `model.with_joint_info_dynamics(scale)`
applies it. On a model with mimic joints, the values belong to the independent coordinates in `q` and `v`.

## Benchmarking

Configure with `ARTICULUS_BUILD_BENCHMARKS=ON` to build two executables:
`articulus_benchmarks` (the host backends: one scalar robot, SIMD, and
Pinocchio when built with it) and, with CUDA, `articulus_cuda_benchmarks`. Both
run the same benchmark *families* and accept the same options:

```sh
cmake -S . -B build-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_BENCHMARKS=ON
cmake --build build-bench
./build-bench/articulus_benchmarks --list
./build-bench/articulus_benchmarks --family dynamics --model arm --robots 1,32,4096
```

| Family | Rows |
|---|---|
| `dynamics` | RNEA, ABA, CRBA |
| `derivatives` | RNEA-deriv (dtau/dq, dtau/dv), Minv, ABA-deriv (da/dq, da/dv, da/dtau) |
| `jvp` | RNEA/ABA, `M`/`Minv` matvec, frame/COM Jacobian and integrate/difference/interpolate Jacobian-vector products, each against its dense baseline |
| `vjp` | the same as vector-Jacobian products, each against its baseline |
| `kinematics` | FK, frame poses, body/frame velocities and accelerations |
| `jacobian` | body/frame Jacobians (local `*-L`, world-aligned `*-W`), their time derivatives, the joint-column trees and the `-cached` queries |
| `center_of_mass` | COM, COM velocity/acceleration, COM Jacobian and its derivative |
| `centroidal` | nonlinear effects, gravity, Coriolis, energies, centroidal momentum/map/dynamics, their products and derivatives |
| `contacts` | the dynamics with contact forces, the contact Jacobian and residual, constrained ABA, impulse dynamics, Delassus |
| `simulation` | multi-step semi-implicit Euler rollouts (URDF robots only) |

Without `--family` every family runs; `--family dynamics,jvp` selects several,
and `--filter TEXT` keeps only the algorithms whose name contains `TEXT`
(`--filter RNEA`). `--backends cpu,simd,pinocchio` selects the host backends.
`--help` lists every option.

`--robots` takes one batch size or a list (`--robots 1,16,256,4096`): the
batched rows run once per batch size, the single-robot rows (CPU, Pinocchio)
once. Every cell is timed by `--samples N` samples (default 5) of about
`--sample-ms X` milliseconds each (default 2), after `--warmup-ms X` of warmup
(default 10); a sample repeats the call until it lasts `--sample-ms` (at least
one call), and the row reports the median sample. `--dump-samples on` adds
every sample to the CSV.

Unlike RNEA/ABA, CRBA's cost also depends on tree depth, not only on body
count; see the [CRBA section](benchmarks.md#crba) of the benchmarks for the
measurements and what is still open.

### Rows and modes

Every row names a backend, the robots it ran, the algorithm and a mode:

* `CPU`: one robot on the scalar implementation;
* `Pinocchio`: one robot on Pinocchio, when built with
  `ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`;
* `SIMD` (one worker thread) and `SIMD-<N>T` (`--threads N`): the batched host
  backend;
* `CPU-<N>T` and `Pinocchio-<N>T` (`--threads N`, dynamics and derivatives
  families): the scalar implementation or Pinocchio over the whole batch on `N`
  workers, one robot per call, each robot's result copied to a batch array;
* `CUDA-f64`, `CUDA-f32`: the device backend in double and single precision.

and the modes are

* `compute`: resident workspace and state, measuring algorithm execution;
* `end-to-end`: state copies (CPU), uploads (SIMD's state-owning `Batch`, CUDA),
  algorithm execution, and output copies or downloads;
* `rollout`: one simulation step, averaged over a rollout.

For SIMD, `compute` uses a non-owning `BatchView` over the benchmark state,
whereas `end-to-end` uses the copying, state-owning `Batch` façade. CUDA
`compute` timings use CUDA events around already-resident kernels; `end-to-end`
timings use a host wall clock around upload, kernels and download. The values
are nanoseconds per batch and per robot, intended for relative comparisons on
one machine; report the CPU/GPU, compiler and build flags with any result.

Every row also prints a checksum of robot 0's whole output (the sum of
`x + x^2` over its entries), computed once after timing. Every robot's input
depends only on its index, so one algorithm reports the same checksum on every
backend, in every process and at every batch size, Pinocchio included;
`scripts/benchmarks/make_tables.py` checks that. Rows whose output cannot be
compared (CUDA's joint-column trees, which stay on the device) print none.

The kinematics family distinguishes `FrameVelAll`/`FrameAccAll`, which populate
every registered frame, from `FrameVelTarget`/`FrameAccTarget`, which compute
and retrieve only the selected frame. The target rows are the correct
comparison with Pinocchio's single-frame getters; all-frame rows measure full
frame-cache production. Frame-only `compute` rows assume the corresponding body
state is already in the workspace; their `end-to-end` rows include body
propagation and output retrieval. Every model gets the same fixed tool frame so
frame rows are comparable across assets.

### Models, states and precision

`--model arm|a1|g1|go2|panda|talos|all` selects the models (`chain` is an alias
of `arm`). The arm is a small synthetic 7-DoF model; the others load the
URDF assets in `assets/urdf/` and need `ARTICULUS_BUILD_URDF=ON` (the default).
Go2 accepts `--pose neutral|standing|crouched|all` (`standing` is the default);
the other models use their neutral configuration. Fixed-joint components are
merged by default (`--merge-fixed on`), which matches Pinocchio's URDF loader;
`--merge-fixed off` benchmarks the original unmerged body topology.
`--free-floating-base on` synthesizes an `SE(3)` root for URDFs that do not
declare one (seven configuration values `w,x,y,z,tx,ty,tz` and six tangent
values `angular[3],linear[3]`); the Pinocchio rows then use a free-flyer.
`--parameters per-robot` runs the model's own inertias and gravity through the per-robot read path, so
the checksums stay the same (see [Per-robot parameters](benchmarks.md#per-robot-parameters)).

`--mimic constrain` loads URDF mimic joints as enforced constraints; Pinocchio
has no mimic constraints, so its rows are skipped in that mode.

`--joint-dynamics on` adds armature, damping and friction to every scalar joint, on
the model; with `--parameters per-robot` they also go through the per-robot read path.
Pinocchio's algorithms do not apply them, so its rows are skipped in that mode.

`--state fixed` (the default) gives every robot the selected pose and
deterministic velocities, accelerations and torques; `--state random --seed N`
gives every robot its own random valid configuration. `--precision
float|double|both` selects the scalar type; host rows of a float run carry the
same backend names, with `float` in the section header and CSV.

Host SIMD execution is serial by default for reproducible baseline timings.
`--threads N` (zero selects the hardware concurrency) sets the SIMD batch
workers; any value other than 1 runs only the SIMD rows, named `SIMD-<N>T`:

```sh
./build-bench/articulus_benchmarks --family dynamics --model go2 --robots 256 --threads 0
./build-bench/articulus_benchmarks --family dynamics,derivatives --model go2 \
  --robots 256 --precision float --threads 16
```

CUDA launch parallelism is selected automatically by default; use
`--threads-per-block N` to set the CUDA block size explicitly
(`articulus_cuda_benchmarks` rejects `--threads`, which is the host worker
count):

```sh
cmake -S . -B build-bench-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_CUDA=ON \
  -DARTICULUS_BUILD_BENCHMARKS=ON
cmake --build build-bench-cuda
./build-bench-cuda/articulus_cuda_benchmarks --model go2 --pose standing \
  --robots 4096 --precision both
```

For the optional single-robot Pinocchio reference rows:

```sh
cmake -S . -B build-bench-go2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_BENCHMARKS=ON \
  -DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON \
  -DARTICULUS_DEPENDENCY_MODE=PREBUILT \
  -DARTICULUS_PREBUILT_PREFIX="$PWD/build-dependencies/prefix"
cmake --build build-bench-go2
./build-bench-go2/articulus_benchmarks --model all --pose all
```

Pinocchio is a single-robot reference implementation, not a SIMD or CUDA batch
backend, and it is never linked into the CUDA executable.

### Simulation rollouts

The `simulation` family runs a multi-step rollout for every supported URDF
asset on the CPU and SIMD backends (and CUDA, Pinocchio when available). Each
step performs the selected control computation, ABA and semi-implicit Euler
integration. `--simulation-steps N` sets the rollout length; rollouts are timed
with the same samples as every other row, the initial state is reset before
each rollout, and reset time is excluded. The reported time is the average cost per step.
`--simulation-scenario all` (the default) runs zero-velocity gravity
compensation for fixed bases (`fixed-gravity-comp`), conservative sinusoidal
joint-space PID tracking for fixed bases (`fixed-pid-sine`), and floating-base
gravity compensation with model-solved balanced contact forces
(`floating-gravity-comp`). The floating-base contact wrench is solved once, at
the rollout's initial configuration, and held fixed for the whole rollout (see
[docs/benchmarks.md](benchmarks.md)'s "Multi-step simulation" section for that
modeling limit and the dependency-free contact solver in
`benchmarks/support/contact.hpp` that computes it). A rollout's checksum is the
sum of the final acceleration, velocity and tau over every degree of freedom of
robot 0; the text output also prints an explicit match/mismatch line for the
CPU row against SIMD and Pinocchio.

### Machine-readable output and the published report

`--output csv` writes one row per line (`family, model, pose, precision,
scenario, backend, robots, algorithm, mode, ns_per_batch, ns_per_robot,
checksum`, plus `samples` with `--dump-samples on`). To reproduce the published
report rather than a single run, use the scripts in `scripts/benchmarks/`:
`run_benchmarks.sh` runs every family in fresh, pinned processes (the
single-robot rows in 10 processes, the SIMD sweeps in 5, CUDA in 2, by default),
`make_tables.py` checks the checksums across every backend and batch size and
turns the processes into the medians and tables of
[docs/benchmarks.md](benchmarks.md), and `make_figures.py` draws its figures.
See that document's "Reproducing" section.

Each family is also a quick CTest smoke run (`ctest -L benchmark`), so a broken
benchmark fails the test suite.

## Testing the backends

The dependency-free tests cover scalar CPU and CPU SIMD:

```sh
ctest --test-dir build-bench --output-on-failure
```

With CUDA enabled, the same command adds `articulus_cuda_tests`. The CUDA test
is marked skippable when no usable device is available. The backend tests
compare batched results against scalar CPU results, including RNEA and ABA,
external forces, body/frame propagation, Jacobians, manifold configuration
operations, and non-multiple-of-width SIMD tails.

Optional URDF and Pinocchio comparison tests remain separate from the public
library and can be enabled with the private dependency prefix described in the
main README.
