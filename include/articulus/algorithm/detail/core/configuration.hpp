#pragma once

#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    template <class Context>
    ARTICULUS_HD void integrate_configuration(Context& context, typename Context::value_type dt)
    {
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                context.integrate_joint(joint, dt);
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void interpolate_configuration(
        Context& context, typename Context::value_type alpha)
    {
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                context.interpolate_joint(joint, alpha);
            }
        }
    }

    template <class Context> ARTICULUS_HD void difference_configuration(Context& context)
    {
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                context.difference_joint(joint);
            }
        }
    }

    template <class Context>
    ARTICULUS_HD typename Context::value_type distance_configuration(Context& context)
    {
        typename Context::value_type squared_distance { };
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                squared_distance += context.joint_distance_squared(joint);
            }
        }
        return context.sqrt_value(squared_distance);
    }

    template <class Context> ARTICULUS_HD void zero_configuration(Context& context)
    {
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                context.zero_joint(joint);
            }
        }
    }

    template <class Context> ARTICULUS_HD void neutral_configuration(Context& context)
    {
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                context.neutral_joint(joint);
            }
        }
    }

} // namespace articulus::detail::algorithm_core
