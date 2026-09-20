#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>

namespace articulus::detail::algorithm_core
{

    template <class T>
    ARTICULUS_HD T motion_force_dot(const SpatialMotion<T>& motion, const SpatialForce<T>& force)
    {
        return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
    }

    template <class Context> ARTICULUS_HD void initialize_rnea_forces(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            const auto& velocity = context.velocity(body);
            const auto momentum = context.inertia(body).momentum(velocity);
            context.force(body) = context.inertia(body).mul(context.acceleration(body))
                + cross_force(velocity, momentum);

            const auto external = context.external_force(body);
            context.force(body).torque -= external.torque;
            context.force(body).force -= external.force;
        }
    }

    template <class Context> ARTICULUS_HD void propagate_rnea_forces(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto value
                    = motion_force_dot(context.joint_subspace(body, column), context.force(body));
                context.store_torque(body, column, value);
            }

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void rnea(
        Context& context, const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        forward_velocities(context);
        forward_accelerations(context, root_acceleration);
        initialize_rnea_forces(context);
        propagate_rnea_forces(context);
    }

} // namespace articulus::detail::algorithm_core
