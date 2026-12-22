#pragma once

#include <articulus/algorithm/detail/exec.hpp>
#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    // Configuration-space operations accept the same `Exec` policy parameter as the
    // rest of `algorithm_core` for API uniformity. CUDA `configuration.cu` intentionally
    // dispatches only `ThreadPerItem` (`SerialExec`), since these are O(nv) elementwise
    // operations that are launch-bound at low batch sizes.

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void integrate_configuration(
        Context& context, typename Context::value_type dt, const Exec& exec = { })
    {
        exec.par_for(context.joint_count(), [&](int joint) ARTICULUS_HOST_LAMBDA_INLINE {
            if (context.q_index(joint) >= 0) {
                context.integrate_joint(joint, dt);
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void interpolate_configuration(
        Context& context, typename Context::value_type alpha, const Exec& exec = { })
    {
        exec.par_for(context.joint_count(), [&](int joint) ARTICULUS_HOST_LAMBDA_INLINE {
            if (context.q_index(joint) >= 0) {
                context.interpolate_joint(joint, alpha);
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void difference_configuration(Context& context, const Exec& exec = { })
    {
        exec.par_for(context.joint_count(), [&](int joint) ARTICULUS_HOST_LAMBDA_INLINE {
            if (context.q_index(joint) >= 0) {
                context.difference_joint(joint);
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD typename Context::value_type distance_configuration(
        Context& context, const Exec& = { })
    {
        static_assert(Exec::is_serial,
            "distance_configuration is an elementwise reduction; use SerialExec (ThreadPerItem)");
        typename Context::value_type squared_distance { };
        for (int joint = 0; joint < context.joint_count(); ++joint) {
            if (context.q_index(joint) >= 0) {
                squared_distance += context.joint_distance_squared(joint);
            }
        }
        return context.sqrt_value(squared_distance);
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void zero_configuration(Context& context, const Exec& exec = { })
    {
        exec.par_for(context.joint_count(), [&](int joint) ARTICULUS_HOST_LAMBDA_INLINE {
            if (context.q_index(joint) >= 0) {
                context.zero_joint(joint);
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void neutral_configuration(Context& context, const Exec& exec = { })
    {
        exec.par_for(context.joint_count(), [&](int joint) ARTICULUS_HOST_LAMBDA_INLINE {
            if (context.q_index(joint) >= 0) {
                context.neutral_joint(joint);
            }
        });
        exec.sync();
    }

} // namespace articulus::detail::algorithm_core
