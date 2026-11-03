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

    } // namespace robot_major

} // namespace articulus::simd
