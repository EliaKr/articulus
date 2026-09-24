#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>

namespace articulus::detail::algorithm_core
{

    // World-frame kinematics shared by the algorithms that run their column
    // recursions in the world frame (crba_world, Minv passes, RNEA
    // derivatives): each body's world->body motion transform
    // (minv_world_transform) and, per own velocity coordinate, the joint
    // motion subspace column expressed in the world frame (world_subspace).
    template <class Context> ARTICULUS_HD void compute_world_frame(Context& context)
    {
        using T = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.minv_world_transform(body) = parent < 0
                ? context.xup(body)
                : SpatialTransform<T>::compose(
                      context.xup(body), context.minv_world_transform(parent));

            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            const auto& world = context.minv_world_transform(body);
            for (int column = 0; column < dimension; ++column) {
                context.world_subspace(vi + column)
                    = world.apply_motion_to_parent(context.joint_subspace(body, column));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
