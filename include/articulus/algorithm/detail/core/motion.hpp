#pragma once

#include <articulus/algorithm/detail/exec.hpp>
#include <articulus/config.hpp>
#include <articulus/spatial/transform.hpp>

#include <type_traits>

namespace articulus::detail::algorithm_core
{

    // Safe reciprocal for total mass: returns 1 / mass when mass > 0 and 0 otherwise,
    // avoiding 1/0 -> inf/NaN on zero-mass models or per-robot parameter overrides.
    template <class Value, class Scalar = Value>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Value safe_inverse_mass(const Value& mass)
    {
        if constexpr (std::is_arithmetic_v<Value>) {
            return mass > Value(0) ? Value(1) / mass : Value(0);
        } else {
            const auto positive = mass > Value(0);
            const Value safe = select(positive, mass, Value(Scalar(1)));
            return select(positive, Value(Scalar(1)) / safe, Value(Scalar(0)));
        }
    }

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

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void forward_velocities(
        Context& context, const Exec& exec = { })
    {
        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            forward_velocity_of_body(context, body);
        });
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

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void forward_accelerations(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration
        = SpatialMotion<typename Context::value_type> { },
        const Exec& exec = { })
    {
        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            forward_acceleration_of_body(context, body, root_acceleration);
        });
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
