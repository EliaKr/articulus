#pragma once

// clang-format off
/**
 * @file center_of_mass_vjp.hpp
 * @brief Cotangents of the center of mass and of its Jacobian.
 */
// clang-format on

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass_vjp.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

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
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param com_bar World-frame cotangent, 3 values.
     * @param q_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void center_of_mass_vjp(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* com_bar, T* q_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(com_bar, 3, "com_bar input");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_vjp(model.view(), workspace, q, com_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of the center-of-mass position and velocity in `(q, v)`.
     *
     * Either `com_bar` or `velocity_bar` may be `nullptr` (treated as zero).
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param com_bar World-frame position cotangent, 3 values (or `nullptr`).
     * @param velocity_bar World-frame velocity cotangent, 3 values (or `nullptr`).
     * @param q_bar Output, `nv` values.
     * @param v_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void center_of_mass_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* com_bar, const T* velocity_bar, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, v, static_cast<const T*>(nullptr));
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            detail::algorithm_core::center_of_mass_motion_vjp<true, false>(
                context, com_bar, velocity_bar, static_cast<const T*>(nullptr));
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* com_bar, const T* velocity_bar, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_vjp(model.view(), workspace, q, v, com_bar, velocity_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of the center-of-mass position, velocity and classical acceleration in
     * `(q, v, a)`.
     *
     * Any of `com_bar`, `velocity_bar`, `acceleration_bar` may be `nullptr` (treated as zero).
     */
    // clang-format on
    template <class T>
    void center_of_mass_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const T* com_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar output");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        std::fill(a_bar, a_bar + model.nv, T(0));
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context
                = detail::center_of_mass_dynamics_context<HasMimic>(model, workspace, v, a);
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.velocity_cotangent_data = vjp.velocity_cotangent_data();
            context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
            context.force_cotangent_data = vjp.force_cotangent_data();
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            detail::algorithm_core::center_of_mass_motion_vjp<true, true>(
                context, com_bar, velocity_bar, acceleration_bar);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const T* com_bar, const T* velocity_bar,
        const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        center_of_mass_vjp(model.view(), workspace, vjp, q, v, a, com_bar, velocity_bar,
            acceleration_bar, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @brief The `q` cotangent of the center-of-mass Jacobian, without any second-order tensor.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param jacobian_bar `jacobian_bar[column * 3 + component]`.
     * @param q_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* jacobian_bar, T* q_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(
            jacobian_bar, static_cast<std::size_t>(model.nv) * 3, "jacobian_bar input");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian_vjp(model.view(), workspace, q, jacobian_bar, q_bar);
    }

} // namespace articulus
