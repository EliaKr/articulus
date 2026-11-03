#pragma once

// clang-format off
/**
 * @file nonlinear_effects.hpp
 * @brief Packed CPU SIMD nonlinear effects and their JVP and VJP.
 *
 * Same quantities and conventions as the scalar `algorithm/nonlinear_effects.hpp`, one robot per lane. Coordinate
 * arrays are `array[coordinate * batch + robot]`, 6-vectors `array[entry * batch + robot]` and
 * `6 x nv` matrices `array[(column * 6 + entry) * batch + robot]`; in `simd::robot_major`,
 * `array[robot * nv + coordinate]`, `array[robot * 6 + entry]` and
 * `array[robot * nv * 6 + column * 6 + entry]`. Per-robot parameters are honored.
 */
// clang-format on

#include <articulus/algorithm/simd/detail/dynamics_products.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: `articulus::nonlinear_effects` for every robot: RNEA at @f$a=0@f$.
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* y)
    {
        detail::require_coordinate_arrays(model, workspace, v, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, workspace, q, arguments);
    }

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

    // clang-format off
    /**
     * @overload
     * @brief With body-local wrenches, `forces[(body * 6 + component) * batch + robot]`, as `rnea`.
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* external_forces, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, h);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y = h;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, workspace, q, arguments, external_forces);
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

    // Batch and BatchView overload: q, v and the external wrenches come from the batch.
    template <class T, class BatchType>
    void nonlinear_effects(const Model<T>& model, BatchType& batch, T* h)
    {
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.y = h;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, batch.workspace(), batch.q_data(), arguments, batch.external_forces_data());
    }

    namespace robot_major
    {

        template <class T, int Width>
        void nonlinear_effects(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* y)
        {
            detail::require_coordinate_arrays(model, workspace, v, y);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.y = y;
            detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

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
