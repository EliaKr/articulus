#pragma once

#include <articulus/algorithm/detail/core/energy.hpp>

// The cotangents of core/energy.hpp.
namespace articulus::detail::algorithm_core
{

    // y += g(q) and q_bar += the gradient of g_bar . g(q), in one pass.
    template <class Context>
    ARTICULUS_HD void generalized_gravity_vjp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* g_bar, typename Context::scalar_type* y,
        typename Context::scalar_type* q_bar)
    {
        add_world_momentum_cotangent(context, g_bar, root_acceleration, q_bar, y);
    }

} // namespace articulus::detail::algorithm_core
