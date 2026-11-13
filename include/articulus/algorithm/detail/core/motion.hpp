#pragma once

#include <articulus/config.hpp>
#include <articulus/spatial/transform.hpp>

namespace articulus::detail::algorithm_core
{

    template <class T>
    ARTICULUS_HD T motion_force_dot(const SpatialMotion<T>& motion, const SpatialForce<T>& force)
    {
        return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
    }

    // Same value as motion_force_dot, but skips the half of the dot product
    // that `kind` (see SubspaceKind) guarantees is zero. Callers that
    // evaluate this once per (body, ancestor) pair, such as CRBA's ancestor
    // walk, get real savings from not multiplying out a term that motion's
    // own zero-initialized Vec3 already made a no-op arithmetically, just
    // not for free in instruction count.
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE T motion_force_dot_typed(
        SubspaceKind kind, const SpatialMotion<T>& motion, const SpatialForce<T>& force)
    {
        switch (kind) {
        case SubspaceKind::AngularOnly:
            return motion.angular.dot(force.torque);
        case SubspaceKind::LinearOnly:
            return motion.linear.dot(force.force);
        default:
            return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
        }
    }

    // The motion context supplies joint motion values and references to the
    // backend's body/frame motion storage. The recursion is identical for
    // scalar, packed, and device execution.
    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void forward_velocity_of_body(Context& context, int body)
    {
        const auto joint_velocity = context.joint_velocity(body);
        const int parent = context.parent(body);
        const auto parent_velocity = parent >= 0 ? context.velocity(parent)
                                                 : SpatialMotion<typename Context::value_type> { };
        context.velocity(body) = context.xup(body).apply_motion(parent_velocity) + joint_velocity;
        context.c(body) = cross_motion(context.velocity(body), joint_velocity);
    }

    template <class Context> ARTICULUS_HD void forward_velocities(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            forward_velocity_of_body(context, body);
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void forward_acceleration_of_body(Context& context, int body,
        const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        const auto joint_acceleration = context.joint_acceleration(body);
        const int parent = context.parent(body);
        const auto parent_acceleration
            = parent >= 0 ? context.acceleration(parent) : root_acceleration;
        context.acceleration(body) = context.xup(body).apply_motion(parent_acceleration)
            + joint_acceleration + context.c(body);
    }

    template <class Context>
    ARTICULUS_HD void forward_accelerations(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration
        = SpatialMotion<typename Context::value_type> { })
    {
        for (int body = 0; body < context.body_count(); ++body) {
            forward_acceleration_of_body(context, body, root_acceleration);
        }
    }

    template <class Context> ARTICULUS_HD void update_frame_velocity(Context& context, int frame)
    {
        const int parent = context.frame_parent(frame);
        context.frame_velocity(frame)
            = context.frame_transform(frame).apply_motion(context.velocity(parent));
    }

    template <class Context> ARTICULUS_HD void update_frame_velocities(Context& context)
    {
        for (int frame = 0; frame < context.frame_count(); ++frame) {
            update_frame_velocity(context, frame);
        }
    }

    template <class Context>
    ARTICULUS_HD void update_frame_acceleration(Context& context, int frame)
    {
        const int parent = context.frame_parent(frame);
        context.frame_acceleration(frame)
            = context.frame_transform(frame).apply_motion(context.acceleration(parent));
    }

    template <class Context> ARTICULUS_HD void update_frame_accelerations(Context& context)
    {
        for (int frame = 0; frame < context.frame_count(); ++frame) {
            update_frame_acceleration(context, frame);
        }
    }

} // namespace articulus::detail::algorithm_core
