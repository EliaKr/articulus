#pragma once

#include <articulus/algorithm/detail/exec.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/config.hpp>
#include <articulus/spatial/reference.hpp>
#include <articulus/spatial/transform.hpp>

namespace articulus::detail::algorithm_core
{

    template <class Context>
    ARTICULUS_HD auto world_joint_motion(Context& context, int body, int column) ->
        typename Context::motion_type
    {
        const auto world_from_body = SpatialTransform<typename Context::value_type>::from_pose(
            context.pose(body).inverse());
        return world_from_body.apply_motion(context.joint_subspace(body, column));
    }

    // Compute and cache one world-expressed motion subspace block per joint.
    // Target Jacobians can then transform only the relevant support path.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void compute_joint_jacobians(Context& context, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;

        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const auto world_from_body
                = SpatialTransform<value_type>::from_pose(context.pose(body).inverse());
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.joint_jacobian(body, column)
                    = world_from_body.apply_motion(context.joint_subspace(body, column));
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (context.body_is_mimic(body)) {
                    context.joint_jacobian(body, 0)
                        = world_from_body.apply_motion(context.joint_subspace(body, 0));
                }
            }
        });
        exec.sync();
    }

    template <class Context>
    ARTICULUS_HD void clear_jacobian(
        Context& context, typename Context::scalar_type* output, int column_offset = 0)
    {
        for (int column = 0; column < context.velocity_dimension(); ++column) {
            context.clear_jacobian_column(output, column_offset + column);
        }
    }

    // Assemble one body or frame Jacobian from either the cached world joint
    // blocks or the world joint motions computed directly from body poses.
    // The output reference is local at the target, world-aligned at the
    // target origin, or world axes at the world origin.
    template <class Context>
    ARTICULUS_HD void compute_target_jacobian(Context& context, int target_body, int target_frame,
        typename Context::scalar_type* output, ReferenceFrame reference)
    {
        using value_type = typename Context::value_type;

        clear_jacobian(context, output);

        const int body = target_frame >= 0 ? context.frame_parent(target_frame) : target_body;
        const auto body_pose = context.pose(body);
        const auto body_from_world = SpatialTransform<value_type>::from_pose(body_pose);
        const auto target_from_world = target_frame >= 0
            ? SpatialTransform<value_type>::compose(
                  context.frame_transform(target_frame), body_from_world)
            : body_from_world;
        const auto target_pose = target_frame >= 0
            ? body_pose * context.frame_transform(target_frame).to_pose()
            : body_pose;

        for (int current = body; current >= 0; current = context.parent(current)) {
            const int velocity_index = context.velocity_index(current);
            const int dimension = context.joint_dimension(current);
            for (int column = 0; column < dimension; ++column) {
                const auto world_value = context.has_jacobians()
                    ? context.joint_jacobian(current, column)
                    : world_joint_motion(context, current, column);
                const auto target_value = target_from_world.apply_motion(world_value);
                // World columns are the world-origin motions themselves; the
                // other conventions start from the target-local column.
                const auto value = reference == ReferenceFrame::World
                    ? world_value
                    : articulus::express_motion(target_value, target_pose, reference);
                context.store_jacobian(output, velocity_index + column, value);
            }
        }

        if constexpr (context_supports_mimic<Context>::value) {
            // A mimic joint moves whenever its source does: its column, scaled
            // by the multiplier, adds to the source's column. This is a second
            // pass because a mimic body is visited before its source, whose
            // own column is written (not accumulated) by the first pass.
            for (int current = body; current >= 0; current = context.parent(current)) {
                if (!context.body_is_mimic(current)) {
                    continue;
                }
                const auto world_value = context.has_jacobians()
                    ? context.joint_jacobian(current, 0)
                    : world_joint_motion(context, current, 0);
                const auto target_value = target_from_world.apply_motion(world_value);
                const auto value = reference == ReferenceFrame::World
                    ? world_value
                    : articulus::express_motion(target_value, target_pose, reference);
                context.add_jacobian(output, context.mimic_source_velocity_index(current),
                    value * context.mimic_multiplier(current));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
