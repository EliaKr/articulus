#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief Tangents of the center-of-mass Jacobian.
 */
// clang-format on

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The center-of-mass Jacobian and, optionally, its analytical tangent along `dq`.
     *
     * Both are `array[column * 3 + component]`, in the world frame; pass `nullptr` for what is not
     * needed. The tangent is `center_of_mass_jacobian_time_derivative` at `v = dq`.
     *
     * @param dq Tangent of `q`, `nv` values; needed for `jacobian_tangent`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, T* jacobian, T* jacobian_tangent)
    {
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const std::size_t entries = static_cast<std::size_t>(model.nv) * 3;
        if (jacobian != nullptr) {
            std::fill(jacobian, jacobian + entries, T(0));
        }
        if (jacobian_tangent != nullptr) {
            std::fill(jacobian_tangent, jacobian_tangent + entries, T(0));
        }
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.dq_input = dq;
            detail::algorithm_core::center_of_mass_jacobian_columns(
                context, jacobian, jacobian_tangent);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, T* jacobian, T* jacobian_tangent)
    {
        center_of_mass_jacobian_jvp(model.view(), workspace, q, dq, jacobian, jacobian_tangent);
    }

} // namespace articulus
