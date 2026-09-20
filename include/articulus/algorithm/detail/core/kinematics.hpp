#pragma once

#include <articulus/config.hpp>
#include <articulus/spatial/transform.hpp>

namespace articulus::detail::algorithm_core
{

    // The backend context owns execution-specific state.  It supplies a
    // value_type (T for scalar/CUDA and Pack<T, Width> for SIMD), a
    // compose_joint_transform(body) operation, and references to the
    // transform/pose storage.  The tree traversal itself is shared by every
    // primal backend and remains suitable for later analytical derivative
    // passes.
    template <class Context> ARTICULUS_HD void compute_transforms(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            context.xup(body) = context.compose_joint_transform(body);
        }
    }

    template <class Context> ARTICULUS_HD void forward_kinematics(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            context.xup(body) = context.compose_joint_transform(body);
            const int parent = context.parent(body);
            const auto local = context.xup(body).to_pose();
            context.pose(body) = parent >= 0 ? context.pose(parent) * local : local;
        }
    }

    template <class Context> ARTICULUS_HD void update_frames(Context& context)
    {
        for (int frame = 0; frame < context.frame_count(); ++frame) {
            const int parent = context.frame_parent(frame);
            context.frame_pose(frame)
                = context.pose(parent) * context.frame_transform(frame).to_pose();
        }
    }

    // Compute only the target body's support path. This is the shared path
    // used by target-specific Jacobian and frame queries.
    template <class Context> ARTICULUS_HD void forward_kinematics_path(Context& context, int body)
    {
        const int parent = context.parent(body);
        if (parent >= 0) {
            forward_kinematics_path(context, parent);
        }
        context.xup(body) = context.compose_joint_transform(body);
        const auto local = context.xup(body).to_pose();
        context.pose(body) = parent >= 0 ? context.pose(parent) * local : local;
    }

} // namespace articulus::detail::algorithm_core
