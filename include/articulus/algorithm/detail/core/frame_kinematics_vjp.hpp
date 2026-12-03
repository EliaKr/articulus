#pragma once

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

namespace articulus::detail::algorithm_core
{

    // The cotangents of frame_kinematics (core/frame_kinematics.hpp). The adjoint of the pose
    // tangent is a reduction from the frames to the root, q_bar_i += S_i^T . w_i,
    // w_parent += X_i^T . w_i. The velocity and acceleration parts reuse rnea_vjp's reverse passes,
    // seeded at the frames rather than from the force recursion.

    // The cotangents are (angular, linear) on each frame's local twist (pose_bar) and on the
    // velocities/accelerations expressed in `reference`. The q_bar, v_bar and a_bar outputs must
    // be zero-initialized. The pose cotangents use force_cotangent as storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_vjp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, const typename Context::scalar_type* pose_bar,
        const typename Context::scalar_type* velocity_bar,
        const typename Context::scalar_type* acceleration_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        const bool need_pose_bar = pose_bar != nullptr
            || (expressed && (velocity_bar != nullptr || acceleration_bar != nullptr));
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
            if (!expressed) {
                if (pose_bar != nullptr) {
                    const auto seed = transform.apply_force_to_parent(
                        context.load_frame_force(pose_bar, index));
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
                continue;
            }
            SpatialForce<value_type> twist_bar
                = (pose_bar != nullptr) ? context.load_frame_force(pose_bar, index)
                                        : SpatialForce<value_type> { };
            if (velocity_bar != nullptr || acceleration_bar != nullptr) {
                const auto world = frame_world_pose(context, frame);
                if (velocity_bar != nullptr) {
                    const auto v_local = transform.apply_motion(context.velocity(parent));
                    const auto [v_bar_local, v_twist_bar] = express_motion_cotangent(
                        v_local, context.load_frame_force(velocity_bar, index), world, reference);
                    context.velocity_cotangent(parent)
                        += transform.apply_force_to_parent(v_bar_local);
                    twist_bar += v_twist_bar;
                }
                if (acceleration_bar != nullptr) {
                    const auto a_local = transform.apply_motion(context.acceleration(parent));
                    const auto [a_bar_local, a_twist_bar] = express_motion_cotangent(a_local,
                        context.load_frame_force(acceleration_bar, index), world, reference);
                    context.acceleration_cotangent(parent)
                        += transform.apply_force_to_parent(a_bar_local);
                    twist_bar += a_twist_bar;
                }
            }
            if (need_pose_bar) {
                const auto seed = transform.apply_force_to_parent(twist_bar);
                context.force_cotangent(parent)
                    += SpatialMotion<value_type> { seed.torque, seed.force };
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
            if (need_pose_bar) {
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
    // be zero-initialized. `jacobian_bar` is the cotangent of the target Jacobian in `reference`.
    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_vjp(Context& context, const Target& target,
        const int* support, int support_count, const typename Context::scalar_type* jacobian_bar,
        ReferenceFrame reference = ReferenceFrame::Local, int column_offset = 0)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        auto transform = target.transform(context);
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            context.minv_world_transform(body) = transform;
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
        const auto world = expressed ? transform.to_pose() : SE3<value_type> { };
        SpatialForce<value_type> above { };
        SpatialForce<value_type> total_twist_bar { };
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
                    jacobian_bar, column_offset + context.jacobian_coordinate(body, column));
                cotangent.torque = cotangent.torque * weight;
                cotangent.force = cotangent.force * weight;
                if (expressed) {
                    const auto [local_bar, twist_bar]
                        = express_motion_cotangent(J, cotangent, world, reference);
                    cotangent = local_bar;
                    total_twist_bar += twist_bar;
                }
                const auto contribution = cross_force(J, cotangent);
                own.torque -= contribution.torque;
                own.force -= contribution.force;
            }
            above += own;
        }
        if (expressed && support_count > 0) {
            auto w = target.transform(context).apply_force_to_parent(total_twist_bar);
            for (int index = support_count - 1; index >= 0; --index) {
                const int body = support[index];
                const int dimension = context.vjp_dimension(body);
                for (int column = 0; column < dimension; ++column) {
                    context.accumulate_q_bar(body, column,
                        motion_force_dot(context.joint_subspace(body, column), w));
                }
                if (index > 0) {
                    w = context.xup(body).apply_force_to_parent(w);
                }
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void frames_jacobian_vjp(Context& context, const int* frames, int frame_count,
        const int* chain_offsets, const int* chain_bodies, int nv,
        const typename Context::scalar_type* jacobian_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        for (int f = 0; f < frame_count; ++f) {
            const int start = chain_offsets[f];
            const int len = chain_offsets[f + 1] - start;
            target_jacobian_vjp(context, JacobianFrameTarget { frames[f] }, chain_bodies + start,
                len, jacobian_bar, reference, f * nv);
        }
    }

    template <class Context>
    ARTICULUS_HD void bodies_jacobian_vjp(Context& context, const int* bodies, int body_count,
        const int* chain_offsets, const int* chain_bodies, int nv,
        const typename Context::scalar_type* jacobian_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        for (int b = 0; b < body_count; ++b) {
            const int start = chain_offsets[b];
            const int len = chain_offsets[b + 1] - start;
            target_jacobian_vjp(context, JacobianBodyTarget { bodies[b] }, chain_bodies + start,
                len, jacobian_bar, reference, b * nv);
        }
    }

} // namespace articulus::detail::algorithm_core
