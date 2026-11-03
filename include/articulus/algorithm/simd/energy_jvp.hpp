#pragma once

// clang-format off
/**
 * @file energy_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/energy_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy.hpp>

namespace articulus::simd
{

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity_jvp`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, workspace, dq, g, dg);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity_jvp,
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, nullptr, dq, nullptr, g, dg, nullptr, nullptr, nullptr);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void generalized_gravity_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* g, T* dg)
        {
            detail::require_coordinate_arrays(model, workspace, dq, g, dg);
            detail::energy_product<detail::DynamicsProduct::generalized_gravity_jvp,
                ArrayLayout::robot_major, T, Width>(
                model, workspace, q, nullptr, dq, nullptr, g, dg, nullptr, nullptr, nullptr);
        }

    } // namespace robot_major

} // namespace articulus::simd
