#pragma once

// clang-format off
/**
 * @file nonlinear_effects_jvp.hpp
 * @brief Packed CPU SIMD tangent of the nonlinear effects along @f$(\delta q,\delta v)@f$.
 */
// clang-format on

#include <articulus/algorithm/simd/nonlinear_effects.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h@f$ and its tangent along @f$(\delta q,\delta v)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments);
    }

    /** @overload */
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, const T* external_forces, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, h, dh);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments, external_forces);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* dq, const T* dv, T* y, T* dy)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv, y, dy);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.y = y;
            arguments.dy = dy;
            detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

    } // namespace robot_major

} // namespace articulus::simd
