#pragma once

// clang-format off
/**
 * @file energy_jvp.hpp
 * @brief The tangent of the generalized gravity along @f$\delta q@f$.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/energy.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$g(q)@f$ and its tangent along @f$\delta q@f$.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_jvp(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, dq, g, dg);
        detail::DynamicsProductArguments<T> arguments;
        arguments.dq = dq;
        arguments.y = g;
        arguments.dy = dg;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity_jvp>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        generalized_gravity_jvp(model.view(), workspace, q, dq, g, dg);
    }

} // namespace articulus
