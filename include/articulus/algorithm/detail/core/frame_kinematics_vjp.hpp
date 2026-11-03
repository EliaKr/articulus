#pragma once

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

namespace articulus::detail::algorithm_core
{

    // The cotangents of frame_kinematics (core/frame_kinematics.hpp). The adjoint of the pose
    // tangent is a reduction from the frames to the root, q_bar_i += S_i^T . w_i,
    // w_parent += X_i^T . w_i. The velocity and acceleration parts reuse rnea_vjp's reverse passes,
    // seeded at the frames rather than from the force recursion.

    // The cotangents are (angular, linear) on each frame's local tangent. The q_bar, v_bar and
    // a_bar outputs must be zero-initialized. The pose cotangents use force_cotangent as storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_vjp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, const typename Context::scalar_type* pose_bar,
        const typename Context::scalar_type* velocity_bar,
        const typename Context::scalar_type* acceleration_bar)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            context.velocity_cotangent(body) = SpatialForce<value_type> { };
            context.acceleration_cotangent(body) = SpatialForce<value_type> { };
            context.force_cotangent(body) = SpatialMotion<value_type> { };
            if (velocity_bar != nullptr || acceleration_bar != nullptr) {
                forward_velocity_of_body(context, body);
            }
            if (acceleration_bar != nullptr) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
            }
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            const auto transform = context.frame_transform(frame);
            if (pose_bar != nullptr) {
                const auto seed
                    = transform.apply_force_to_parent(context.load_frame_force(pose_bar, index));
                context.force_cotangent(parent)
                    += SpatialMotion<value_type> { seed.torque, seed.force };
            }
            if (velocity_bar != nullptr) {
                context.velocity_cotangent(parent) += transform.apply_force_to_parent(
                    context.load_frame_force(velocity_bar, index));
            }
            if (acceleration_bar != nullptr) {
                context.acceleration_cotangent(parent) += transform.apply_force_to_parent(
                    context.load_frame_force(acceleration_bar, index));
            }
        }
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            if (acceleration_bar != nullptr) {
                reverse_forward_acceleration_of_body(context, body);
            }
            if (velocity_bar != nullptr || acceleration_bar != nullptr) {
                reverse_forward_velocity_of_body(context, body);
            }
            if (pose_bar != nullptr) {
                const auto& stored = context.force_cotangent(body);
                const SpatialForce<value_type> cotangent { stored.angular, stored.linear };
                const int vjp_dimension = context.vjp_dimension(body);
                for (int column = 0; column < vjp_dimension; ++column) {
                    context.accumulate_q_bar(body, column,
                        motion_force_dot(context.joint_subspace(body, column), cotangent));
                }
                const int parent = context.parent(body);
                if (parent >= 0) {
                    const auto pushed = context.xup(body).apply_force_to_parent(cotangent);
                    context.force_cotangent(parent)
                        += SpatialMotion<value_type> { pushed.torque, pushed.force };
                }
            }
        }
    }

    // The per-chain scratch: minv_world_transform(body) holds X_f<-body while going up. q_bar must
    // be zero-initialized.
    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_vjp(Context& context, const Target& target,
        const int* support, int support_count, const typename Context::scalar_type* jacobian_bar)
    {
        using value_type = typename Context::value_type;
        auto transform = target.transform(context);
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            context.minv_world_transform(body) = transform;
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
        SpatialForce<value_type> above { };
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            const auto& to_frame = context.minv_world_transform(body);
            const int dimension = context.vjp_dimension(body);
            SpatialForce<value_type> own { };
            for (int column = 0; column < dimension; ++column) {
                const auto J = to_frame.apply_motion(context.joint_subspace(body, column));
                context.accumulate_q_bar(body, column, motion_force_dot(J, above));
                const value_type weight = context.jacobian_weight(body);
                auto cotangent = context.load_frame_force(
                    jacobian_bar, context.jacobian_coordinate(body, column));
                cotangent.torque = cotangent.torque * weight;
                cotangent.force = cotangent.force * weight;
                const auto contribution = cross_force(J, cotangent);
                own.torque -= contribution.torque;
                own.force -= contribution.force;
            }
            above += own;
        }
    }

} // namespace articulus::detail::algorithm_core
