#pragma once

// clang-format off
/**
 * @file energy_vjp.hpp
 * @brief The cotangent of the generalized gravity.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_vjp.hpp>
#include <articulus/algorithm/energy.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$g(q)@f$ and the gradient @f$\bar q@f$ of @f$\bar g^{\mathsf T} g(q)@f$, in one pass.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* g_bar, T* g, T* q_bar)
    {
        detail::require_coordinate_arrays(model, g_bar, g, q_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.y_bar = g_bar;
        arguments.y = g;
        arguments.q_bar = q_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity_vjp>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity_vjp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* g_bar, T* g, T* q_bar)
    {
        generalized_gravity_vjp(model.view(), workspace, q, g_bar, g, q_bar);
    }

} // namespace articulus
