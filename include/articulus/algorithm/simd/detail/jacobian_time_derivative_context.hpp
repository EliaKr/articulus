#pragma once

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>
#include <articulus/algorithm/simd/detail/jacobian_context.hpp>

namespace articulus::simd::detail
{

    // Packed context of the Jacobian time derivatives: the Jacobian context plus the cached
    // body-local velocities.
    template <class T, int Width, bool HasMimic = false>
    struct JacobianDerivativeContext : JacobianContext<T, Width, HasMimic>
    {
        using base = JacobianContext<T, Width, HasMimic>;
        using value_type = Pack<T, Width>;
        using motion_type = SpatialMotion<value_type>;

        JacobianDerivativeContext(
            const Model<T>& model, Workspace<T, Width>& workspace, int packed_robot) :
            base { model, workspace, nullptr, packed_robot }
        {
        }

        motion_type velocity(int body) const
        {
            return this->workspace.v_data()[this->workspace.body_index(body, this->packed_robot)];
        }
    };

} // namespace articulus::simd::detail
