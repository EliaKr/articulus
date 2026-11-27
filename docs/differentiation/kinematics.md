# Kinematics

`frame_kinematics` computes the world poses, velocities and accelerations of a list of frames in one pass, the motions
in the frames' own axes or, with a last `reference` argument, `LocalWorldAligned` or `World` (as `express_motion`), and
`frame_kinematics_jvp` and `frame_kinematics_vjp` the closed-form tangents and cotangents of the local ones, without
assembling a Jacobian. `center_of_mass_vjp` is $\boldsymbol{J}_{\mathrm{com}}(\boldsymbol{q})^{\mathsf T}\bar{\boldsymbol{c}}$; its JVP is the center-of-mass velocity at `v = dq`.

```cpp
const int frames[] = { left_foot, right_foot };
articulus::frame_kinematics_vjp(model, workspace, vjp, q, v, a, frames, 2,
    pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);   // any bar may be nullptr
```

`frame_jacobian_jvp` and `frame_jacobian_vjp` give the tangent and cotangent of a frame's local Jacobian with no
second-order tensor, and `body_jacobian_jvp` and `body_jacobian_vjp` those of a body's. Only the target's ancestors are
visited. `center_of_mass_jacobian_jvp` and
`center_of_mass_jacobian_vjp` do the same for $\boldsymbol{J}_{\mathrm{com}}(\boldsymbol{q})$, over the whole tree: the tangent is
`center_of_mass_jacobian_time_derivative` at `v = dq`, and the cotangent is one pass from the root and one back.

A pose's tangent and cotangent live on the frame's local twist, angular first. `simd::` takes robot-major
`(batch, dims)` arrays, and `cuda::` takes device arrays in the same layout. As for RNEA, the
tangents are in `algorithm/frame_kinematics_jvp.hpp` and the cotangents in `algorithm/frame_kinematics_vjp.hpp`, with
the same names under `algorithm/simd/` and `algorithm/cuda/`.
