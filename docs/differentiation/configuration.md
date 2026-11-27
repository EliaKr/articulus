# Configuration operations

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
