#pragma once

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

namespace articulus::detail::algorithm_core
{

    // The tangents of frame_kinematics (core/frame_kinematics.hpp). A pose's tangent is the frame's
    // local twist, so it follows the recursion of a velocity with v = dq and no dependence on q:
    // t_i = X_i . t_parent + S_i . dq_i. The velocity and acceleration parts reuse rnea_jvp's
    // forward passes.

    // pose_tangent reads dq, velocity_tangent reads dq and dv, acceleration_tangent reads all of
    // dq, dv and da; a null da reads as zero. The pose tangents use tangent_force as motion
    // storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, typename Context::scalar_type* pose_tangent,
        typename Context::scalar_type* velocity_tangent,
        typename Context::scalar_type* acceleration_tangent)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (velocity_tangent != nullptr || acceleration_tangent != nullptr) {
                forward_velocity_of_body(context, body);
                forward_velocity_jvp_of_body(context, body);
            }
            if (acceleration_tangent != nullptr) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
                forward_acceleration_jvp_of_body(context, body);
            }
            if (pose_tangent != nullptr) {
                const int parent = context.parent(body);
                SpatialMotion<value_type> twist = context.joint_motion_tangent(body);
                if (parent >= 0) {
                    const auto& above = context.tangent_force(parent);
                    twist += context.xup(body).apply_motion(
                        SpatialMotion<value_type> { above.torque, above.force });
                }
                context.tangent_force(body)
                    = SpatialForce<value_type> { twist.angular, twist.linear };
            }
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            if (pose_tangent != nullptr) {
                const auto& twist = context.tangent_force(parent);
                context.store_frame_motion(pose_tangent, index,
                    context.frame_transform(frame).apply_motion(
                        SpatialMotion<value_type> { twist.torque, twist.force }));
            }
            if (velocity_tangent != nullptr) {
                context.store_frame_motion(velocity_tangent, index,
                    context.frame_transform(frame).apply_motion(context.tangent_velocity(parent)));
            }
            if (acceleration_tangent != nullptr) {
                context.store_frame_motion(acceleration_tangent, index,
                    context.frame_transform(frame).apply_motion(
                        context.tangent_acceleration(parent)));
            }
        }
    }

    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_columns(Context& context, const Target& target,
        const int* support, int support_count, typename Context::scalar_type* jacobian,
        typename Context::scalar_type* jacobian_tangent)
    {
        using value_type = typename Context::value_type;
        auto transform = target.transform(context);
        SpatialMotion<value_type> xi { };
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const int coordinate = context.jacobian_coordinate(body, column);
                const value_type weight = context.jacobian_weight(body);
                const auto J = transform.apply_motion(context.joint_subspace(body, column));
                if (jacobian != nullptr) {
                    context.add_frame_motion(jacobian, coordinate, J * weight);
                }
                if (jacobian_tangent != nullptr) {
                    context.add_frame_motion(
                        jacobian_tangent, coordinate, cross_motion(J, xi) * weight);
                }
            }
            if (jacobian_tangent != nullptr) {
                xi += transform.apply_motion(context.joint_motion_tangent(body));
            }
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
    }

} // namespace articulus::detail::algorithm_core
