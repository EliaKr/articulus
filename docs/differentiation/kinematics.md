# Kinematics and manifold derivatives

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

## Configuration operations {#configuration}

The configuration operations have their own JVPs, VJPs and dense Jacobians, for custom
integrators ($\boldsymbol{q}\oplus \boldsymbol{v}\,\Delta t$ outside `step`) and for costs on configuration residuals
($\boldsymbol{q}_1\ominus \boldsymbol{q}_0$ in IK or trajectory optimization):

=== "Python"

    ```python
    import articulus as arti

    q_next, dq_next = arti.integrate_jvp(model, q, v, dt, dq, dv)
    q_bar, v_bar = arti.integrate_vjp(model, q, v, dt, q_next_bar)

    r, dr = arti.difference_jvp(model, q0, q1, dq0, dq1)
    q0_bar, q1_bar = arti.difference_vjp(model, q0, q1, r_bar)

    q0_bar, q1_bar, alpha_bar = arti.interpolate_vjp(model, q0, q1, alpha, q_bar_in)
    dv_dq0, dv_dq1 = arti.difference_derivatives(model, q0, q1)                # (nv, nv) each
    ```

=== "C++"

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
  the dense $n_v \times n_v$ row-major Jacobians (`dq_dalpha` is a vector). They are
  block-diagonal over the joints, so prefer the products when only products are needed.
* No workspace is needed; the functions have `ModelView` overloads usable in device code.
  Fixed and mimic joints own no coordinates and are skipped. `difference` is discontinuous
  where a joint's relative rotation reaches $\pi$; the derivatives there are those of the
  branch returned (see [the math document](../articulus_math.pdf), Section "Derivatives of the configuration
  operations").
* SIMD (headers `algorithm/simd/configuration_{jvp,vjp,derivatives}.hpp`): the same names on
  `(model, workspace, ...)` with robot-major arrays; `dt`, `alpha` and `dalpha` are shared by
  the batch, `alpha_bar` is one entry per robot. The dense Jacobians are in the layout of
  `simd::rnea_derivatives`.
* CUDA (headers `algorithm/cuda/configuration_{jvp,vjp,derivatives}.hpp`): `cuda::` versions
  taking `(model, batch, ...)` and device pointers in the batch layout, float and double,
  with an optional trailing `cudaStream_t`.

**C++ API reference:** [`articulus`](../reference/cpp/articulus/configuration.md), [`articulus::simd`](../reference/cpp/simd/configuration.md), [`articulus::cuda`](../reference/cpp/cuda/configuration.md).
