#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/exec.hpp>

namespace articulus::detail::algorithm_core
{

    // World-frame kinematics shared by the algorithms that run their column
    // recursions in the world-aligned frame (crba_world, Minv passes, RNEA
    // derivatives, Coriolis, dense derivatives): each body's shifted-world->body
    // motion transform (minv_world_transform) and, per own velocity coordinate,
    // the joint motion subspace column expressed in the shifted world frame
    // (world_subspace).
    //
    // Shifts the common reference origin to the first actuated body's world
    // position in-place during the single forward sweep (zero extra transform
    // registers), keeping all body translations O(link length) so origin-referenced
    // inertias do not lose float precision when the robot is far from (0, 0, 0).
    // After this call, the subtracted origin is recoverable as
    // `context.xup(0).r - context.minv_world_transform(0).r`.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void compute_world_frame(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        const int count = context.body_count();
        if (count == 0) {
            return;
        }
        if (exec.is_leader()) {
            Vec3<T> origin { };
            if (count > 1) {
                if (context.joint_dimension(1) > 0) {
                    origin = context.xup(1).r;
                } else {
                    // Rare path: fixed root link(s) before the first actuated joint. Reuse
                    // minv_world_transform() to find the first actuated body's world position.
                    context.minv_world_transform(0) = context.xup(0);
                    for (int body = 1; body < count; ++body) {
                        context.minv_world_transform(body) = SpatialTransform<T>::compose(
                            context.xup(body), context.minv_world_transform(context.parent(body)));
                        if (context.joint_dimension(body) > 0) {
                            origin = context.minv_world_transform(body).r;
                            break;
                        }
                    }
                }
            }
            const auto& root = context.xup(0);
            context.minv_world_transform(0) = { root.E, root.r - origin };
        }
        exec.sync();

        exec.dag_fwd_from_level1(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int parent = context.parent(body);
            context.minv_world_transform(body) = SpatialTransform<T>::compose(
                context.xup(body), context.minv_world_transform(parent));

            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            const auto& world = context.minv_world_transform(body);
            for (int column = 0; column < dimension; ++column) {
                context.world_subspace(vi + column)
                    = world.apply_motion_to_parent(context.joint_subspace(body, column));
            }
        });
    }

    // Per-evaluation reference origin for centroidal passes that compute their own
    // minv_world_transform() without calling compute_world_frame().
    template <class Context>
    ARTICULUS_HD Vec3<typename Context::value_type> world_frame_origin(Context& context)
    {
        using T = typename Context::value_type;
        const int count = context.body_count();
        if (count <= 1) {
            return { };
        }
        int anchor = 1;
        for (int body = 1; body < count; ++body) {
            if (context.joint_dimension(body) > 0) {
                anchor = body;
                break;
            }
        }
        SpatialTransform<T> chain = context.xup(anchor);
        for (int p = context.parent(anchor); p >= 0; p = context.parent(p)) {
            chain = SpatialTransform<T>::compose(chain, context.xup(p));
        }
        return chain.r;
    }

} // namespace articulus::detail::algorithm_core
