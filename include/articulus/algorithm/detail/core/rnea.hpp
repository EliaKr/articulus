#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/mimic.hpp>

namespace articulus::detail::algorithm_core
{

    template <class Context, class = void> struct has_external_forces_query : std::false_type
    {
    };
    template <class Context>
    struct has_external_forces_query<Context,
        std::void_t<decltype(std::declval<const Context&>().has_external_forces())>>
        : std::true_type
    {
    };

    template <class Context> ARTICULUS_HD bool context_has_external_forces(const Context& c)
    {
        if constexpr (has_external_forces_query<Context>::value) {
            return c.has_external_forces();
        }
        return true;
    }

    template <class Context> ARTICULUS_HD void initialize_rnea_forces(Context& context)
    {
        contact_wrenches_hook(context);
        const bool has_external = context_has_external_forces(context);
        for (int body = 0; body < context.body_count(); ++body) {
            const auto& velocity = context.velocity(body);
            const auto& inertia = context.inertia(body);
            const auto momentum = inertia.momentum(velocity);
            context.force(body)
                = inertia.mul(context.acceleration(body)) + cross_force(velocity, momentum);

            if (has_external) {
                const auto external = context.external_force(body);
                context.force(body).torque -= external.torque;
                context.force(body).force -= external.force;
            }
        }
    }

    template <class Context> ARTICULUS_HD void propagate_rnea_forces(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto value = motion_force_dot_typed(context.subspace_kind(body, column),
                    context.joint_subspace(body, column), context.force(body));
                context.store_torque(body, column, value);
            }

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
    }

    // Backward pass has already stored every independent joint's torque; add
    // the mimic bodies' reflected forces (tau_s += kappa * s_m . f_m). This is
    // a separate pass because a mimic body is visited before its source.
    template <class Context> ARTICULUS_HD void project_mimic_torques(Context& context)
    {
        if constexpr (context_supports_mimic<Context>::value) {
            for (int index = 0; index < context.mimic_count(); ++index) {
                context.accumulate_mimic_torque(index);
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
        project_mimic_torques(context);
        add_joint_dynamics_torque(context);
    }

} // namespace articulus::detail::algorithm_core
