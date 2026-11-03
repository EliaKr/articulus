#pragma once

// clang-format off
/**
 * @file energy_vjp.hpp
 * @brief Packed CPU SIMD cotangents: see `algorithm/energy_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_vjp.hpp>
#include <articulus/algorithm/simd/energy.hpp>

namespace articulus::simd
{

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity_vjp`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* g_bar, T* g, T* q_bar)
    {
        detail::require_coordinate_arrays(model, workspace, g_bar, g, q_bar);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity_vjp,
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, nullptr, nullptr, g_bar, g, nullptr, nullptr, q_bar, nullptr);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void generalized_gravity_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* g_bar, T* g, T* q_bar)
        {
            detail::require_coordinate_arrays(model, workspace, g_bar, g, q_bar);
            detail::energy_product<detail::DynamicsProduct::generalized_gravity_vjp,
                ArrayLayout::robot_major, T, Width>(
                model, workspace, q, nullptr, nullptr, g_bar, g, nullptr, nullptr, q_bar, nullptr);
        }

    } // namespace robot_major

} // namespace articulus::simd
