#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

namespace articulus::detail::algorithm_core
{

    // The poses, velocities and accelerations of some frames, with their JVPs and VJPs, all in the
    // local frame and without gravity (like forward_accelerations). A null array skips that
    // quantity. Requires context.xup() already populated (compute_dynamics_kinematics()).
    //
    // A pose's tangent is the frame's local twist, so it follows the recursion of a velocity with
    // v = dq and no dependence on q: t_i = X_i . t_parent + S_i . dq_i. Its adjoint is a reduction
    // from the frames to the root, q_bar_i += S_i^T . w_i, w_parent += X_i^T . w_i. The velocity
    // and acceleration parts reuse rnea_jvp's forward passes and rnea_vjp's reverse passes, seeded
    // at the frames rather than from the force recursion.

    // Pose of a frame in the world, composed along its support path.
    template <class Context> ARTICULUS_HD auto frame_world_pose(Context& context, int frame)
    {
        auto pose = context.frame_transform(frame).to_pose();
        for (int body = context.frame_parent(frame); body >= 0; body = context.parent(body)) {
            pose = context.xup(body).to_pose() * pose;
        }
        return pose;
    }

    template <class Context>
    ARTICULUS_HD void frame_kinematics(Context& context, const int* frames, int frame_count,
        typename Context::scalar_type* pose, typename Context::scalar_type* velocity,
        typename Context::scalar_type* acceleration)
    {
        if (velocity != nullptr || acceleration != nullptr) {
            forward_velocities(context);
        }
        if (acceleration != nullptr) {
            forward_accelerations(context);
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            if (pose != nullptr) {
                context.store_frame_pose(pose, index, frame_world_pose(context, frame));
            }
            if (velocity != nullptr) {
                context.store_frame_motion(velocity, index,
                    context.frame_transform(frame).apply_motion(context.velocity(parent)));
            }
            if (acceleration != nullptr) {
                context.store_frame_motion(acceleration, index,
                    context.frame_transform(frame).apply_motion(context.acceleration(parent)));
            }
        }
    }

    // pose_tangent reads dq, velocity_tangent reads dq and dv, acceleration_tangent reads all of
    // dq, dv and da; a null da reads as zero. The pose tangents use tangent_force as motion
    // storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp(Context& context, const int* frames, int frame_count,
        typename Context::scalar_type* pose_tangent,
        typename Context::scalar_type* velocity_tangent,
        typename Context::scalar_type* acceleration_tangent)
    {
        using value_type = typename Context::value_type;
        if (velocity_tangent != nullptr || acceleration_tangent != nullptr) {
            forward_velocities(context);
            forward_velocities_jvp(context);
        }
        if (acceleration_tangent != nullptr) {
            forward_accelerations(context);
            forward_accelerations_jvp(context);
        }
        if (pose_tangent != nullptr) {
            for (int body = 0; body < context.body_count(); ++body) {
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

    // The cotangents are (angular, linear) on each frame's local tangent. velocity_cotangent,
    // acceleration_cotangent and force_cotangent must be zero at every body, and q_bar, v_bar and
    // a_bar outputs zero-initialized. The pose cotangents use force_cotangent as storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_vjp(Context& context, const int* frames, int frame_count,
        const typename Context::scalar_type* pose_bar,
        const typename Context::scalar_type* velocity_bar,
        const typename Context::scalar_type* acceleration_bar)
    {
        using value_type = typename Context::value_type;
        if (velocity_bar != nullptr || acceleration_bar != nullptr) {
            forward_velocities(context);
        }
        if (acceleration_bar != nullptr) {
            forward_accelerations(context);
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
        if (acceleration_bar != nullptr) {
            reverse_forward_accelerations(context);
        }
        if (velocity_bar != nullptr || acceleration_bar != nullptr) {
            reverse_forward_velocities(context);
        }
        if (pose_bar != nullptr) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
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

    // q_bar = J_com(q)^T com_bar for a world-frame cotangent on the center of mass: the torques of
    // a uniform acceleration com_bar / total_mass applied at the root, which is what the mass of
    // each body feels through its own Jacobian. Velocities and accelerations do not enter. The
    // q_bar output must be zero-initialized.
    template <class Context>
    ARTICULUS_HD void center_of_mass_vjp(
        Context& context, const typename Context::scalar_type* com_bar)
    {
        using value_type = typename Context::value_type;
        value_type total_mass { };
        for (int body = 0; body < context.body_count(); ++body) {
            total_mass += context.inertia(body).mass;
        }
        const value_type inverse = value_type(1) / total_mass;
        const SpatialMotion<value_type> root { { },
            { context.load_vector_entry(com_bar, 0) * inverse,
                context.load_vector_entry(com_bar, 1) * inverse,
                context.load_vector_entry(com_bar, 2) * inverse } };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.acceleration(body)
                = context.xup(body).apply_motion(parent >= 0 ? context.acceleration(parent) : root);
            context.force(body) = context.inertia(body).mul(context.acceleration(body));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int vjp_dimension = context.vjp_dimension(body);
            for (int column = 0; column < vjp_dimension; ++column) {
                context.accumulate_q_bar(body, column,
                    motion_force_dot(context.joint_subspace(body, column), context.force(body)));
            }
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
