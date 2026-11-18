#pragma once

// clang-format off
/**
 * @file configuration_derivatives.hpp
 * @brief CPU SIMD batch dense Jacobians of `integrate`, `difference` and `interpolate`.
 *
 * @details
 * The scalar `articulus::integrate_derivatives`, `difference_derivatives` and
 * `interpolate_derivatives` on every robot of the workspace's batch. Matrices are
 * @f$n_v\times n_v@f$, row-major per robot and robot-major over the batch like
 * `rnea_derivatives`': entry @f$(r,c)@f$ of a robot at `[(robot * nv + r) * nv + c]`;
 * `interpolate_derivatives`' `dq_dalpha` is `(batch, nv)`.
 *
 * @see articulus::integrate_derivatives, articulus::difference_derivatives,
 * articulus::interpolate_derivatives
 */
// clang-format on

#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief @f$\partial q'/\partial q@f$ and @f$\partial q'/\partial v@f$ of `integrate` for every
     * robot.
     * @see articulus::integrate_derivatives
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void integrate_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T dt, T* dq_next_dq, T* dq_next_dv)
    {
        const int nv = model.nv();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_finite(dt, "integration timestep");
        detail::validate_model_workspace(model, workspace);
        detail::require_robot_arrays(workspace, q, model.nq(), "q input");
        detail::require_robot_arrays(workspace, v, nv, "v input");
        detail::require_robot_arrays(workspace, dq_next_dq, nv * nv, "dq_next_dq output");
        detail::require_robot_arrays(workspace, dq_next_dv, nv * nv, "dq_next_dv output");
#else
        (void)q;
#endif
        const ModelView<T> view = model.view();
        detail::for_each_configuration_robot(workspace, [&](int robot) {
            articulus::detail::algorithm_core::integrate_derivatives(view,
                detail::robot_row(v, robot, nv), dt, detail::robot_row(dq_next_dq, robot, nv * nv),
                detail::robot_row(dq_next_dv, robot, nv * nv));
        });
    }

    // clang-format off
    /**
     * @brief @f$\partial v/\partial q_{\mathrm{from}}@f$ and @f$\partial v/\partial q_{\mathrm{to}}@f$
     * of `difference` for every robot.
     * @see articulus::difference_derivatives
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void difference_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q_from, const T* q_to, T* dv_dq_from, T* dv_dq_to)
    {
        const int nv = model.nv();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
        detail::require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
        detail::require_robot_arrays(workspace, dv_dq_from, nv * nv, "dv_dq_from output");
        detail::require_robot_arrays(workspace, dv_dq_to, nv * nv, "dv_dq_to output");
#endif
        const ModelView<T> view = model.view();
        const int nq = model.nq();
        detail::for_each_configuration_robot(workspace, [&](int robot) {
            articulus::detail::algorithm_core::difference_derivatives(view,
                detail::robot_row(q_from, robot, nq), detail::robot_row(q_to, robot, nq),
                detail::robot_row(dv_dq_from, robot, nv * nv),
                detail::robot_row(dv_dq_to, robot, nv * nv));
        });
    }

    // clang-format off
    /**
     * @brief @f$\partial q/\partial q_{\mathrm{from}}@f$, @f$\partial q/\partial q_{\mathrm{to}}@f$
     * and @f$\partial q/\partial\alpha@f$ of `interpolate` for every robot (`alpha` shared).
     * @see articulus::interpolate_derivatives
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void interpolate_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q_from, const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha)
    {
        const int nv = model.nv();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_finite(alpha, "interpolation parameter");
        detail::validate_model_workspace(model, workspace);
        detail::require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
        detail::require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
        detail::require_robot_arrays(workspace, dq_dq_from, nv * nv, "dq_dq_from output");
        detail::require_robot_arrays(workspace, dq_dq_to, nv * nv, "dq_dq_to output");
        detail::require_robot_arrays(workspace, dq_dalpha, nv, "dq_dalpha output");
#endif
        const ModelView<T> view = model.view();
        const int nq = model.nq();
        detail::for_each_configuration_robot(workspace, [&](int robot) {
            articulus::detail::algorithm_core::interpolate_derivatives(view,
                detail::robot_row(q_from, robot, nq), detail::robot_row(q_to, robot, nq), alpha,
                detail::robot_row(dq_dq_from, robot, nv * nv),
                detail::robot_row(dq_dq_to, robot, nv * nv),
                detail::robot_row(dq_dalpha, robot, nv));
        });
    }

} // namespace articulus::simd
