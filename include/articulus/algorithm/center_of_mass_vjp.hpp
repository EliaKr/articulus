#pragma once

// clang-format off
/**
 * @file center_of_mass_vjp.hpp
 * @brief Cotangents of the center of mass and of its Jacobian.
 */
// clang-format on

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass_vjp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The `q` cotangent of the center of mass: `q_bar = J_com(q)^T com_bar`, without
     * assembling the Jacobian.
     *
     * The JVP needs no function of its own: `J_com(q) dq` is the center-of-mass velocity at
     * `v = dq`, which `center_of_mass` computes.
     *
     * @param com_bar World-frame cotangent, 3 values.
     * @param q_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void center_of_mass_vjp(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* com_bar, T* q_bar)
    {
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        std::fill(q_bar, q_bar + model.nv, T(0));
        if (model.nmimic > 0) {
            auto context = detail::center_of_mass_dynamics_context<true>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.q_bar_output = q_bar;
            detail::algorithm_core::center_of_mass_vjp(context, com_bar);
        } else {
            auto context = detail::center_of_mass_dynamics_context<false>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.q_bar_output = q_bar;
            detail::algorithm_core::center_of_mass_vjp(context, com_bar);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_vjp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* com_bar, T* q_bar)
    {
        center_of_mass_vjp(model.view(), workspace, q, com_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief The `q` cotangent of the center-of-mass Jacobian, without any second-order tensor.
     *
     * @param jacobian_bar `jacobian_bar[column * 3 + component]`.
     * @param q_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* jacobian_bar, T* q_bar)
    {
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        std::fill(q_bar, q_bar + model.nv, T(0));
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.q_bar_output = q_bar;
            detail::algorithm_core::center_of_mass_jacobian_vjp(context, jacobian_bar);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jacobian_vjp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* jacobian_bar, T* q_bar)
    {
        center_of_mass_jacobian_vjp(model.view(), workspace, q, jacobian_bar, q_bar);
    }

} // namespace articulus
