#pragma once

// clang-format off
/**
 * @file nonlinear_effects_vjp.hpp
 * @brief Packed CPU SIMD cotangents of the nonlinear effects.
 */
// clang-format on

#include <articulus/algorithm/simd/nonlinear_effects.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* y_bar, T* y, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp>(
            model, workspace, q, arguments);
    }

    /** @overload */
    template <class T, int Width>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* y_bar, const T* external_forces, T* y, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp>(
            model, workspace, q, arguments, external_forces);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`, and
     * `contacts.cotangents` receiving @f$\bar\lambda@f$ in the same layout (or null). They add to
     * any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* h_bar, const T* external_forces, const ContactForces<T>& contacts,
        T* h, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, h_bar, h, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y_bar = h_bar;
        arguments.y = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp>(
            model, workspace, q, arguments, external_forces, &contacts);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void nonlinear_effects_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* y_bar, T* y, T* q_bar, T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.y_bar = y_bar;
            arguments.y = y;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
        // `contacts.cotangents` receiving @f$\bar\lambda@f$ in the same layout (or null).
        template <class T, int Width>
        void nonlinear_effects_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* h_bar, const ContactForces<T>& contacts, T* h,
            T* q_bar, T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, h_bar, h, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.y_bar = h_bar;
            arguments.y = h;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp,
                ArrayLayout::robot_major>(
                model, workspace, q, arguments, static_cast<const T*>(nullptr), &contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
