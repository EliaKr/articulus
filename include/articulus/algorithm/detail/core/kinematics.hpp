#pragma once

#include <articulus/algorithm/detail/exec.hpp>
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
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void compute_transforms(
        Context& context, const Exec& exec = { })
    {
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            context.xup(body) = context.compose_joint_transform(body);
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void forward_kinematics(Context& context, const Exec& exec = { })
    {
        if constexpr (Exec::is_serial) {
            for (int body = 0; body < context.body_count(); ++body) {
                context.xup(body) = context.compose_joint_transform(body);
                const int parent = context.parent(body);
                const auto local = context.xup(body).to_pose();
                context.pose(body) = parent >= 0 ? context.pose(parent) * local : local;
            }
        } else {
            compute_transforms(context, exec);
            exec.dag_fwd(context, [&](int body) {
                const int parent = context.parent(body);
                const auto local = context.xup(body).to_pose();
                context.pose(body) = parent >= 0 ? context.pose(parent) * local : local;
            });
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void update_frames(
        Context& context, const Exec& exec = { })
    {
        exec.par_for(context.frame_count(), [&](int frame) ARTICULUS_HOST_LAMBDA_INLINE {
            const int parent = context.frame_parent(frame);
            context.frame_pose(frame)
                = context.pose(parent) * context.frame_transform(frame).to_pose();
        });
        exec.sync();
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

    // Device-friendly support-path traversal. It avoids recursion, which is
    // not suitable for CUDA device kernels because a deep robot tree can
    // exhaust the device call stack. The path is short for articulated
    // robots; recomputing its ancestors keeps this routine allocation-free.
    template <class Context>
    ARTICULUS_HD void forward_kinematics_path_iterative(Context& context, int body)
    {
        int depth = 0;
        for (int current = body; current >= 0; current = context.parent(current)) {
            ++depth;
        }

        for (int level = depth - 1; level >= 0; --level) {
            int current = body;
            for (int ancestor = 0; ancestor < level; ++ancestor) {
                current = context.parent(current);
            }
            context.xup(current) = context.compose_joint_transform(current);
            const auto local = context.xup(current).to_pose();
            const int parent = context.parent(current);
            context.pose(current) = parent >= 0 ? context.pose(parent) * local : local;
        }
    }

} // namespace articulus::detail::algorithm_core
