# Kinematics

`frame_kinematics` computes the world poses, velocities and accelerations of a list of frames in one pass, the motions
in the frames' own axes or, with a last `reference` argument, `LocalWorldAligned` or `World` (as `express_motion`), and
`frame_kinematics_jvp` and `frame_kinematics_vjp` compute the closed-form tangents and cotangents in the requested
`reference` frame (defaulting to `Local`), without assembling a Jacobian. `center_of_mass_jvp` and `center_of_mass_vjp` compute the tangents and cotangents of the
center-of-mass position, velocity, and acceleration (with position-only `(q)`, fused `(q, v)`, and fused `(q, v, a)`
overloads); for position only, the VJP is $\boldsymbol{J}_{\mathrm{com}}(\boldsymbol{q})^{\mathsf T}\bar{\boldsymbol{c}}$ and the JVP is the center-of-mass velocity at `v = dq`.

=== "Python"

    ```python
    import articulus as arti

    frames = [left_foot, right_foot]
    q_bar, v_bar, a_bar = arti.frame_kinematics_vjp(
        model, q, frames, pose_bar=pose_bar, velocity_bar=velocity_bar,
        acceleration_bar=acceleration_bar, v=v, a=a)                        # any bar may be None
    J, dJ = arti.frame_jacobian_jvp(model, q, dq, left_foot)                # (6, nv) each
    q_bar = arti.frame_jacobian_vjp(model, q, left_foot, jacobian_bar)      # (nv,)
    q_bar = arti.center_of_mass_vjp(model, q, com_bar)                      # J_com(q)^T com_bar
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/frame_kinematics_vjp.hpp>

    const int frames[] = { left_foot, right_foot };
    articulus::frame_kinematics_vjp(model, workspace, vjp, q, v, a, frames, 2,
        pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);     // any bar may be nullptr
    ```

| Operation | Direction / cotangent | Result |
|---|---|---|
| `frame_kinematics_jvp` / `_vjp` | `(dq, dv, da)` or `(pose_bar, velocity_bar, acceleration_bar)` | frame tangents (`Local`, `LocalWorldAligned`, or `World`) or `(q_bar, v_bar, a_bar)` |
| `frame_jacobian_jvp` / `_vjp`, `body_jacobian_jvp` / `_vjp` | `dq` or `jacobian_bar` | `(J, dJ)` or `q_bar` in the requested `reference` frame (visits target ancestors only) |
| `center_of_mass_jvp` / `_vjp` | `(dq[, dv[, da]])` or `(com_bar[, com_vel_bar[, com_acc_bar]])` | COM position/velocity/acceleration tangents, or `(q_bar[, v_bar[, a_bar]])` |
| `center_of_mass_jacobian_jvp` / `_vjp` | `dq` or `jacobian_bar` | $\dot{\boldsymbol{J}}_{\mathrm{com}}$ at $\boldsymbol{v}=\delta\boldsymbol{q}$, or `q_bar` |

`frame_jacobian_jvp` and `frame_jacobian_vjp` give the tangent and cotangent of a frame's Jacobian (in `Local`,
`LocalWorldAligned`, or `World`, defaulting to `Local`) with no second-order tensor, and `body_jacobian_jvp` and
`body_jacobian_vjp` those of a body's. Only the target's ancestors are
visited. `center_of_mass_jacobian_jvp` and
`center_of_mass_jacobian_vjp` do the same for $\boldsymbol{J}_{\mathrm{com}}(\boldsymbol{q})$, over the whole tree: the tangent is
`center_of_mass_jacobian_time_derivative` at `v = dq`, and the cotangent is one pass from the root and one back.

On CUDA the center-of-mass cotangents are split by level: `center_of_mass_vjp` takes `com_bar` alone,
`center_of_mass_velocity_vjp` takes `(com_bar, velocity_bar)` and returns `(q_bar, v_bar)`, and
`center_of_mass_acceleration_vjp` takes `(com_bar, velocity_bar, acceleration_bar)` and returns
`(q_bar, v_bar, a_bar)` (in Python, the same names with the `_cuda` suffix).

A pose's tangent and cotangent live on the frame's local twist, angular first. `simd::` takes robot-major
`(batch, dims)` arrays, and `cuda::` takes device arrays in the same layout. As for RNEA, the
tangents are in `algorithm/frame_kinematics_jvp.hpp` and the cotangents in `algorithm/frame_kinematics_vjp.hpp`, with
the same names under `algorithm/simd/` and `algorithm/cuda/`.

**C++ API reference:** [`articulus`](../reference/cpp/articulus/kinematics.md), [`articulus::simd`](../reference/cpp/simd/kinematics.md), [`articulus::cuda`](../reference/cpp/cuda/kinematics.md).
