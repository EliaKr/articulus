#pragma once

// clang-format off
/**
 * @file nonlinear_effects.hpp
 * @brief Packed CPU SIMD nonlinear effects; their JVP and VJP are in `nonlinear_effects_jvp.hpp` and
 * `nonlinear_effects_vjp.hpp`.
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

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`. They add to any
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* external_forces, const ContactForces<T>& contacts, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, h);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y = h;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, workspace, q, arguments, external_forces, &contacts);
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

        // With contacts: `contacts.forces[robot * force_dimension + entry]`.
        template <class T, int Width>
        void nonlinear_effects(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const ContactForces<T>& contacts, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, h);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.y = h;
            detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects,
                ArrayLayout::robot_major>(
                model, workspace, q, arguments, static_cast<const T*>(nullptr), &contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
