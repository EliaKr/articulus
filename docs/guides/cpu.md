# One robot on the CPU

The scalar API computes one robot at a time. Every C++ function takes the model, a workspace, the inputs
and the outputs, in that order. [Tutorials 3 and 4](../tutorials/03-kinematics.md) are a gentler start.

## The workspace

=== "Python"

    ```python
    import articulus as arti

    model = arti.load_urdf("go2.urdf", free_floating_base=True)
    tau = arti.rnea(model, q, v, a)                  # the model's default workspace

    ws = arti.Workspace(model)                       # your own: one per thread, or to keep results
    tau = arti.rnea(model, q, v, a, workspace=ws)
    ```

=== "C++"

    ```cpp
    #include <articulus/articulus.hpp>

    articulus::Workspace<double> workspace(model); // once, outside the loop
    std::vector<double> tau(model.nv());
    articulus::rnea(model, workspace, q, v, a, tau.data());
    ```

- **What it holds:** the scratch of the algorithms and their cached results (poses, velocities, Jacobian
  columns). See [Workspaces](../concepts/workspaces.md).
- **No allocation:** after the workspace is built, no scalar algorithm allocates memory.
- **One per thread:** a model can be shared between threads, a workspace cannot. In Python each model has
  a default workspace; pass `workspace=` to use the model from several threads.
- **Derivatives** need a second workspace in C++: `DerivativeWorkspace`, `JvpWorkspace` or `VjpWorkspace`.

## Kinematics

=== "Python"

    ```python
    body_poses = arti.forward_kinematics(model, q)                       # (num_bodies, 4, 4)
    body_poses, frame_poses = arti.forward_frame_kinematics(model, q)     # + (num_frames, 4, 4)
    twists = arti.forward_velocities(model, q, v)                         # (num_bodies, 6)
    accelerations = arti.forward_accelerations(model, q, v, a)            # (num_bodies, 6)

    feet = [model.frame_index(name) for name in ("FL_foot", "FR_foot")]
    pose, velocity, acceleration = arti.frame_kinematics(                 # only these frames
        model, q, feet, v, a, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    ```

=== "C++"

    ```cpp
    std::vector<articulus::SE3<double>> bodies(model.num_bodies()), frames(model.num_frames());
    articulus::forward_frame_kinematics(model, workspace, q, bodies.data(), frames.data());

    articulus::forward_velocities(model, workspace, q, v); // body velocities, kept in the workspace
    const articulus::SpatialMotion<double> velocity = articulus::frame_velocity(
        model, workspace, foot, articulus::ReferenceFrame::LocalWorldAligned); // only this frame

    articulus::forward_accelerations(model, workspace, q, v, a);
    const articulus::SpatialMotion<double> acceleration = articulus::frame_acceleration(
        model, workspace, foot, articulus::ReferenceFrame::LocalWorldAligned);
    ```

| C++ function | Computes |
|---|---|
| `forward_kinematics(model, ws, q[, out])` | the body poses |
| `update_frames(model, ws[, out])` | the frame poses, from the body poses in the workspace |
| `forward_frame_kinematics(model, ws, q, bodies, frames)` | both |
| `forward_velocities(model, ws, q, v[, out, reference])` | the body velocities |
| `update_frame_velocities`, `forward_frame_velocities` | the frame velocities, as for the poses |
| `frame_velocity(model, ws, frame, reference)` | one frame's velocity, from the body velocities in the workspace |
| `forward_accelerations`, `update_frame_accelerations`, `forward_frame_accelerations`, `frame_acceleration` | the same for accelerations |

- **Velocities and accelerations** are `(angular, linear)`. The workspace keeps them in each body's own
  frame; `reference` picks the output's coordinates ([Frames and conventions](../concepts/frames.md)).
- **Accelerations** are spatial accelerations, with a zero acceleration of the fixed root (no gravity).
- **One frame:** `frame_velocity` and `frame_acceleration` transform only that frame. Use the `update_*`
  functions when you need all of them.

## Jacobians

=== "Python"

    ```python
    J = arti.frame_jacobian(model, q, foot, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)   # (6, nv)
    J_feet = arti.frame_jacobian(model, q, feet, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)  # (len(feet), 6, nv)
    J_body = arti.body_jacobian(model, q, body)                                        # LOCAL by default
    J_bodies = arti.body_jacobian(model, q, bodies)                                    # (len(bodies), 6, nv)
    dJ = arti.frame_jacobian_time_derivative(model, q, v, foot, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)

    ws = arti.Workspace(model)                       # reuse cached poses/columns across separate calls
    arti.compute_jacobians(model, q, workspace=ws)
    J_feet_cached = [arti.frame_jacobian(model, f, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=ws) for f in feet]
    ```

=== "C++"

    ```cpp
    std::vector<double> J(6 * model.nv()), dJ(6 * model.nv()); // column-major: J[6 * column + row]
    articulus::frame_jacobian(model, workspace, q, foot, J.data(), articulus::ReferenceFrame::LocalWorldAligned);
    articulus::frame_jacobian_time_derivative(model, workspace, q, v, foot, dJ.data(),
        articulus::ReferenceFrame::LocalWorldAligned);

    articulus::compute_jacobians(model, workspace, q); // several targets at one q
    for (int frame : feet) {
        articulus::frame_jacobian(model, workspace, frame, J.data(), articulus::ReferenceFrame::LocalWorldAligned);
    }
    ```

- **Layout:** 6 x `nv`, rows `(angular, linear)`. C++ stores it column-major; Python returns a `(6, nv)`
  array for one frame/body, or `(count, 6, nv)` when passed a list of frame/body indices (sharing one
  kinematic traversal across all targets; same for `frame_jacobian_jvp`/`_vjp` and `body_jacobian_jvp`/`_vjp`).
- **$\boldsymbol{J} \boldsymbol{v}$** is the body's or frame's velocity, and $\boldsymbol{J} \boldsymbol{a} + \dot{\boldsymbol{J}} \boldsymbol{v}$ its acceleration, in the same reference.
- **With `q`**, a call computes only the target's path to the root. **Without `q`**, it reads the poses
  already in the workspace.
- **`compute_jacobians`** caches every joint's column once. Each later Jacobian then costs only its own
  path. `compute_jacobians_time_derivative(q, v)` does the same for the time derivatives.
- **Mimic joints** are folded into their sources' columns.

## Center of mass

=== "Python"

    ```python
    mass = arti.total_mass(model)
    com, vcom, acom = arti.center_of_mass(model, q, v, a)            # world frame; v and a optional
    Jcom = arti.center_of_mass_jacobian(model, q)                     # (3, nv)
    dJcom = arti.center_of_mass_jacobian_time_derivative(model, q, v)
    ```

=== "C++"

    ```cpp
    const double mass = articulus::total_mass(model);
    articulus::Vec3<double> com, vcom, acom;
    articulus::center_of_mass(model, workspace, q, v, a, &com, &vcom, &acom); // v and a optional
    std::vector<double> Jcom(3 * model.nv()); // column-major: Jcom[3 * column + row]
    articulus::center_of_mass_jacobian(model, workspace, q, Jcom.data());
    ```

- **World frame.** The acceleration is the classical one, without gravity.
- **The universe has no mass:** links welded to the world (the root link of an arm's URDF) are not
  counted.

## Dynamics

=== "Python"

    ```python
    tau = arti.rnea(model, q, v, a)                         # inverse dynamics
    a = arti.aba(model, q, v, tau)                          # forward dynamics
    M = arti.crba(model, q)                                 # (nv, nv) mass matrix
    Minv = arti.inverse_mass_matrix(model, q)
    h = arti.nonlinear_effects(model, q, v)                 # C(q, v) v + g(q)
    g = arti.generalized_gravity(model, q)

    wrenches = np.zeros((model.num_bodies, 6))              # (torque, force) per body, in its frame
    a = arti.aba(model, q, v, tau, external_forces=wrenches)
    ```

=== "C++"

    ```cpp
    articulus::rnea(model, workspace, q, v, a, tau);
    articulus::aba(model, workspace, q, v, tau, a);
    std::vector<double> M(model.nv() * model.nv()); // row-major
    articulus::crba(model, workspace, q, M.data());
    articulus::inverse_mass_matrix(model, workspace, q, Minv.data()); // <articulus/algorithm/inverse_mass_matrix.hpp>

    std::vector<articulus::SpatialForce<double>> wrenches(model.num_bodies()); // per body, in its frame
    articulus::aba(model, workspace, q, v, tau, wrenches.data(), a);
    ```

| Function | Computes | Reads |
|---|---|---|
| `rnea` | $\boldsymbol{\tau} = \boldsymbol{M} \boldsymbol{a} + \boldsymbol{h} - \sum_B \boldsymbol{J}_B^{\mathsf T} \boldsymbol{\mathcal{F}}_B$ | `q`, `v`, `a`, external forces |
| `aba` | $\boldsymbol{a} = \boldsymbol{M}^{-1}(\boldsymbol{\tau} - \boldsymbol{h} + \sum_B \boldsymbol{J}_B^{\mathsf T} \boldsymbol{\mathcal{F}}_B)$ | `q`, `v`, `tau`, external forces |
| `crba` | $\boldsymbol{M}(\boldsymbol{q})$, row-major | `q` only |
| `inverse_mass_matrix` | $\boldsymbol{M}(\boldsymbol{q})^{-1}$, from the articulated-body recursion | `q` only |
| `nonlinear_effects`, `generalized_gravity` | $\boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v})$, $\boldsymbol{g}(\boldsymbol{q})$ | `q` (and `v`) |

- **External forces:** one `(torque, force)` wrench per body, the root included, in the body's frame.
- **Cost:** RNEA and ABA visit each body once. CRBA also walks every body's ancestors, so its cost grows
  with the tree's depth ([benchmarks](../benchmarks/algorithms.md#crba)).
- **ABA** needs every joint to move some inertia. Otherwise it throws with runtime validation on, and returns
  NaN without it ([Errors](errors.md)).
- **More:** the Coriolis matrix, energies and centroidal quantities are in
  [Nonlinear effects, Coriolis and centroidal dynamics](centroidal.md), the derivatives in
  [Differentiation](../differentiation/index.md).

## Configurations

=== "Python"

    ```python
    q = arti.neutral(model)                          # mid-range joints, identity base
    q = arti.random_configuration(model, seed=0)     # within the limits
    q_next = arti.integrate(model, q, v, dt)          # q (+) v dt, on each joint's manifold
    dq = arti.difference(model, q0, q1)               # the tangent from q0 to q1, nv entries
    q_half = arti.interpolate(model, q0, q1, 0.5)
    d = arti.distance(model, q0, q1)
    ok = arti.is_configuration_valid(model, q)
    ```

=== "C++"

    ```cpp
    articulus::neutral(model, q);
    std::mt19937_64 rng(0);
    articulus::random_configuration(model, rng, q);
    articulus::integrate(model, q, v, dt, q_next);
    articulus::difference(model, q0, q1, dq);
    articulus::interpolate(model, q0, q1, 0.5, q_half);
    const double d = articulus::distance(model, q0, q1);
    const bool ok = articulus::is_configuration_valid(model, q);
    ```

- **No workspace** is needed.
- **`neutral`** uses the middle of two-sided limits, zero (or the nearest limit) otherwise, and the
  identity for manifold joints. `zero` ignores the limits.
- **`random_configuration`** samples within the limits. Unbounded coordinates use `[-1, 1]` by default.
- **`interpolate`** extrapolates for $\alpha$ outside $[0, 1]$.
- [Configurations and manifolds](../concepts/configurations.md) has each joint's layout, and the
  derivatives of these functions.

## The model's joint data

- **Limits:** `lower_q_limits`, `upper_q_limits` (`nq` each), `velocity_limits`, `effort_limits` (`nv`
  each). A missing limit is the largest finite number.
- **`joint_info()`** (C++) keeps each joint's URDF name, limits, damping and friction.
- **None of these is applied** by the kinematics or dynamics automatically. Joint damping and friction are
  applied via `with_damping`, `with_friction`, or `with_joint_info_dynamics` (or `apply_joint_dynamics=True`
  when loading MJCF), and on batches via per-robot uploads ([Armature, damping and friction](parameters.md#armature-damping-and-friction)).

**C++ API reference:** [`articulus` kinematics](../reference/cpp/articulus/kinematics.md),
[`articulus` dynamics](../reference/cpp/articulus/dynamics.md),
[`articulus` configuration](../reference/cpp/articulus/configuration.md).
