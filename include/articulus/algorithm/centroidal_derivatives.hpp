#pragma once

// clang-format off
/**
 * @file centroidal_derivatives.hpp
 * @brief The dense derivatives of the centroidal dynamics.
 */
// clang-format on

#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/detail/core/centroidal_derivatives.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The dense derivatives of the centroidal dynamics, each `array[column * 6 + entry]`:
     * @f$\partial h/\partial q@f$, and @f$\partial\dot h@f$ in @f$q@f$, @f$v@f$ and @f$a@f$ (the last is
     * @f$A_G@f$).
     * @complexity One forward and one backward pass.
     */
    // clang-format on
    template <class T>
    void centroidal_dynamics_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::require_coordinate_arrays(model, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            auto context = detail::dynamics_product_context<decltype(mimic)::value>(
                model, workspace, nullptr, nullptr, nullptr);
            detail::algorithm_core::centroidal_dynamics_derivatives(
                context, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @overload */
    template <class T>
    void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
        centroidal_dynamics_derivatives(
            model.view(), workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
    }

} // namespace articulus
