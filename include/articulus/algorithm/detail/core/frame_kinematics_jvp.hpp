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
    // dq, dv and da; a null da reads as zero. Optional primal outputs (pose, velocity,
    // acceleration) share the same support pass and express motions and motion tangents in
    // `reference`. The pose tangents use tangent_force as motion storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, typename Context::scalar_type* pose_tangent,
        typename Context::scalar_type* velocity_tangent,
        typename Context::scalar_type* acceleration_tangent,
        typename Context::scalar_type* pose = nullptr,
        typename Context::scalar_type* velocity = nullptr,
        typename Context::scalar_type* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        const bool need_velocity = velocity != nullptr || acceleration != nullptr
            || velocity_tangent != nullptr || acceleration_tangent != nullptr;
        const bool need_velocity_jvp
            = velocity_tangent != nullptr || acceleration_tangent != nullptr;
        const bool need_acceleration = acceleration != nullptr || acceleration_tangent != nullptr;
        const bool need_acceleration_jvp = acceleration_tangent != nullptr;
        const bool need_twist = pose_tangent != nullptr
            || (expressed && (velocity_tangent != nullptr || acceleration_tangent != nullptr));
        const bool need_world = pose != nullptr
            || (expressed
                && (velocity != nullptr || acceleration != nullptr || velocity_tangent != nullptr
                    || acceleration_tangent != nullptr));
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (need_velocity) {
                forward_velocity_of_body(context, body);
            }
            if (need_velocity_jvp) {
                forward_velocity_jvp_of_body(context, body);
            }
            if (need_acceleration) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
            }
            if (need_acceleration_jvp) {
                forward_acceleration_jvp_of_body(context, body);
            }
            if (need_twist) {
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
            const auto frame_xf = context.frame_transform(frame);
            SpatialMotion<value_type> twist { };
            if (need_twist) {
                const auto& body_twist = context.tangent_force(parent);
                twist = frame_xf.apply_motion(
                    SpatialMotion<value_type> { body_twist.torque, body_twist.force });
                if (pose_tangent != nullptr) {
                    context.store_frame_motion(pose_tangent, index, twist);
                }
            }
            if (!need_world) {
                if (velocity != nullptr) {
                    context.store_frame_motion(
                        velocity, index, frame_xf.apply_motion(context.velocity(parent)));
                }
                if (acceleration != nullptr) {
                    context.store_frame_motion(
                        acceleration, index, frame_xf.apply_motion(context.acceleration(parent)));
                }
                if (velocity_tangent != nullptr) {
                    context.store_frame_motion(velocity_tangent, index,
                        frame_xf.apply_motion(context.tangent_velocity(parent)));
                }
                if (acceleration_tangent != nullptr) {
                    context.store_frame_motion(acceleration_tangent, index,
                        frame_xf.apply_motion(context.tangent_acceleration(parent)));
                }
                continue;
            }
            const auto world = frame_world_pose(context, frame);
            if (pose != nullptr) {
                context.store_frame_pose(pose, index, world);
            }
            if (velocity != nullptr || velocity_tangent != nullptr) {
                const auto v_local = frame_xf.apply_motion(context.velocity(parent));
                if (velocity != nullptr) {
                    context.store_frame_motion(
                        velocity, index, express_motion(v_local, world, reference));
                }
                if (velocity_tangent != nullptr) {
                    const auto dv_local = frame_xf.apply_motion(context.tangent_velocity(parent));
                    context.store_frame_motion(velocity_tangent, index,
                        express_motion_tangent(v_local, dv_local, twist, world, reference));
                }
            }
            if (acceleration != nullptr || acceleration_tangent != nullptr) {
                const auto a_local = frame_xf.apply_motion(context.acceleration(parent));
                if (acceleration != nullptr) {
                    context.store_frame_motion(
                        acceleration, index, express_motion(a_local, world, reference));
                }
                if (acceleration_tangent != nullptr) {
                    const auto da_local
                        = frame_xf.apply_motion(context.tangent_acceleration(parent));
                    context.store_frame_motion(acceleration_tangent, index,
                        express_motion_tangent(a_local, da_local, twist, world, reference));
                }
            }
        }
    }

    // Non-mutating primal/tangent split of frame_kinematics_jvp for multi-tangent groups.
    // frame_kinematics_jvp_primal populates primal velocity/acceleration on `support` and stores
    // optional primal outputs; frame_kinematics_jvp_tangent reads primal state without mutating it.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp_primal(Context& context, const int* frames,
        int frame_count, const int* support, int support_count, bool need_velocity,
        bool need_acceleration, typename Context::scalar_type* pose,
        typename Context::scalar_type* velocity, typename Context::scalar_type* acceleration,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        const bool need_world
            = pose != nullptr || (expressed && (velocity != nullptr || acceleration != nullptr));
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (need_velocity) {
                forward_velocity_of_body(context, body);
            }
            if (need_acceleration) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
            }
        }
        if (pose == nullptr && velocity == nullptr && acceleration == nullptr) {
            return;
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            const auto frame_xf = context.frame_transform(frame);
            if (!need_world) {
                if (velocity != nullptr) {
                    context.store_frame_motion(
                        velocity, index, frame_xf.apply_motion(context.velocity(parent)));
                }
                if (acceleration != nullptr) {
                    context.store_frame_motion(
                        acceleration, index, frame_xf.apply_motion(context.acceleration(parent)));
                }
                continue;
            }
            const auto world = frame_world_pose(context, frame);
            if (pose != nullptr) {
                context.store_frame_pose(pose, index, world);
            }
            if (velocity != nullptr) {
                const auto v_local = frame_xf.apply_motion(context.velocity(parent));
                context.store_frame_motion(
                    velocity, index, express_motion(v_local, world, reference));
            }
            if (acceleration != nullptr) {
                const auto a_local = frame_xf.apply_motion(context.acceleration(parent));
                context.store_frame_motion(
                    acceleration, index, express_motion(a_local, world, reference));
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp_tangent(Context& context, const int* frames,
        int frame_count, const int* support, int support_count,
        typename Context::scalar_type* pose_tangent,
        typename Context::scalar_type* velocity_tangent,
        typename Context::scalar_type* acceleration_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        const bool need_velocity_jvp
            = velocity_tangent != nullptr || acceleration_tangent != nullptr;
        const bool need_acceleration_jvp = acceleration_tangent != nullptr;
        const bool need_twist = pose_tangent != nullptr
            || (expressed && (velocity_tangent != nullptr || acceleration_tangent != nullptr));
        const bool need_world
            = expressed && (velocity_tangent != nullptr || acceleration_tangent != nullptr);
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (need_velocity_jvp) {
                forward_velocity_jvp_of_body(context, body);
            }
            if (need_acceleration_jvp) {
                forward_acceleration_jvp_of_body(context, body);
            }
            if (need_twist) {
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
            const auto frame_xf = context.frame_transform(frame);
            SpatialMotion<value_type> twist { };
            if (need_twist) {
                const auto& body_twist = context.tangent_force(parent);
                twist = frame_xf.apply_motion(
                    SpatialMotion<value_type> { body_twist.torque, body_twist.force });
                if (pose_tangent != nullptr) {
                    context.store_frame_motion(pose_tangent, index, twist);
                }
            }
            if (!need_world) {
                if (velocity_tangent != nullptr) {
                    context.store_frame_motion(velocity_tangent, index,
                        frame_xf.apply_motion(context.tangent_velocity(parent)));
                }
                if (acceleration_tangent != nullptr) {
                    context.store_frame_motion(acceleration_tangent, index,
                        frame_xf.apply_motion(context.tangent_acceleration(parent)));
                }
                continue;
            }
            const auto world = frame_world_pose(context, frame);
            if (velocity_tangent != nullptr) {
                const auto v_local = frame_xf.apply_motion(context.velocity(parent));
                const auto dv_local = frame_xf.apply_motion(context.tangent_velocity(parent));
                context.store_frame_motion(velocity_tangent, index,
                    express_motion_tangent(v_local, dv_local, twist, world, reference));
            }
            if (acceleration_tangent != nullptr) {
                const auto a_local = frame_xf.apply_motion(context.acceleration(parent));
                const auto da_local = frame_xf.apply_motion(context.tangent_acceleration(parent));
                context.store_frame_motion(acceleration_tangent, index,
                    express_motion_tangent(a_local, da_local, twist, world, reference));
            }
        }
    }

    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_columns(Context& context, const Target& target,
        const int* support, int support_count, typename Context::scalar_type* jacobian,
        typename Context::scalar_type* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local, int column_offset = 0)
    {
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        SE3<value_type> world { };
        SpatialMotion<value_type> total_twist { };
        if (expressed) {
            auto world_xf = target.transform(context);
            for (int index = support_count - 1; index >= 0; --index) {
                const int body = support[index];
                if (jacobian_tangent != nullptr) {
                    total_twist += world_xf.apply_motion(context.joint_motion_tangent(body));
                }
                world_xf = decltype(world_xf)::compose(world_xf, context.xup(body));
            }
            world = world_xf.to_pose();
        }
        auto transform = target.transform(context);
        SpatialMotion<value_type> xi { };
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const int coordinate = column_offset + context.jacobian_coordinate(body, column);
                const value_type weight = context.jacobian_weight(body);
                const auto J = transform.apply_motion(context.joint_subspace(body, column));
                if (jacobian != nullptr) {
                    const auto out = expressed ? express_motion(J, world, reference) : J;
                    context.add_frame_motion(jacobian, coordinate, out * weight);
                }
                if (jacobian_tangent != nullptr) {
                    const auto dJ = cross_motion(J, xi);
                    const auto out = expressed
                        ? express_motion_tangent(J, dJ, total_twist, world, reference)
                        : dJ;
                    context.add_frame_motion(jacobian_tangent, coordinate, out * weight);
                }
            }
            if (jacobian_tangent != nullptr) {
                xi += transform.apply_motion(context.joint_motion_tangent(body));
            }
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
    }

    template <class Context>
    ARTICULUS_HD void frames_jacobian_columns(Context& context, const int* frames, int frame_count,
        const int* chain_offsets, const int* chain_bodies, int nv,
        typename Context::scalar_type* jacobian, typename Context::scalar_type* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        for (int f = 0; f < frame_count; ++f) {
            const int start = chain_offsets[f];
            const int len = chain_offsets[f + 1] - start;
            target_jacobian_columns(context, JacobianFrameTarget { frames[f] },
                chain_bodies + start, len, jacobian, jacobian_tangent, reference, f * nv);
        }
    }

    template <class Context>
    ARTICULUS_HD void bodies_jacobian_columns(Context& context, const int* bodies, int body_count,
        const int* chain_offsets, const int* chain_bodies, int nv,
        typename Context::scalar_type* jacobian, typename Context::scalar_type* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        for (int b = 0; b < body_count; ++b) {
            const int start = chain_offsets[b];
            const int len = chain_offsets[b + 1] - start;
            target_jacobian_columns(context, JacobianBodyTarget { bodies[b] }, chain_bodies + start,
                len, jacobian, jacobian_tangent, reference, b * nv);
        }
    }

} // namespace articulus::detail::algorithm_core
