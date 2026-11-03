#pragma once

#include <articulus/algorithm/detail/core/energy.hpp>

// The tangents of core/energy.hpp.
namespace articulus::detail::algorithm_core
{

    // y += g(q) and dy += its tangent along dq.
    template <class Context>
    ARTICULUS_HD void generalized_gravity_jvp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* dq, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        add_world_map_transpose(context, root_acceleration, y);
        add_world_rate_transpose(context, dq, root_acceleration, dy);
    }

} // namespace articulus::detail::algorithm_core
