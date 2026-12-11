#pragma once

// clang-format off
/**
 * @file parameter_hooks.hpp
 * @brief Backend-agnostic SFINAE hooks connecting the shared algorithm_core JVP/VJP templates
 * (`rnea_jvp`, `rnea_vjp`, `aba_vjp`, `joint_dynamics`, `contacts_*`, `constrained_aba_*`) to
 * optional `ParameterTangents` and `ParameterCotangents` on a context, with zero overhead when
 * unused or absent.
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>

#include <type_traits>

namespace articulus::detail::algorithm_core
{

    template <class Context, class = void> struct context_has_param_tangents : std::false_type
    {
    };
    template <class Context>
    struct context_has_param_tangents<Context,
        std::void_t<decltype(std::declval<const Context&>().has_parameter_tangents())>>
        : std::true_type
    {
    };

    template <class Context, class = void> struct context_has_param_cotangents : std::false_type
    {
    };
    template <class Context>
    struct context_has_param_cotangents<Context,
        std::void_t<decltype(std::declval<const Context&>().has_parameter_cotangents())>>
        : std::true_type
    {
    };

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool has_placement_tangents_hook(const Context& context)
    {
        if constexpr (context_has_param_tangents<Context>::value) {
            return context.has_placement_tangents();
        }
        return false;
    }

    // Total body-local transport twist: S_i * dq_i + placement_motion_tangent(body).
    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<typename Context::value_type>
    transport_motion_tangent(const Context& context, int body)
    {
        auto result = context.joint_motion_tangent(body);
        if constexpr (context_has_param_tangents<Context>::value) {
            if (context.has_placement_tangents()) {
                result += context.placement_motion_tangent(body);
            }
        }
        return result;
    }

    // Root acceleration tangent [0; -d_gravity] when gravity tangents are active.
    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<typename Context::value_type>
    root_acceleration_tangent(const Context& context)
    {
        if constexpr (context_has_param_tangents<Context>::value) {
            if (context.has_gravity_tangent()) {
                return context.root_acceleration_tangent_value();
            }
        }
        return SpatialMotion<typename Context::value_type> { };
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool has_inertia_tangents_hook(const Context& context)
    {
        if constexpr (context_has_param_tangents<Context>::value) {
            return context.has_inertia_tangents();
        }
        return false;
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void add_inertia_tangent_force_hook(Context& context,
        int body, const SpatialMotion<typename Context::value_type>& velocity,
        const SpatialMotion<typename Context::value_type>& acceleration)
    {
        if constexpr (context_has_param_tangents<Context>::value) {
            context.tangent_force(body)
                += context.inertia_tangent_force(body, velocity, acceleration);
        } else {
            (void)context;
            (void)body;
            (void)velocity;
            (void)acceleration;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void add_parameter_joint_dynamics_tangent_hook(
        Context& context)
    {
        if constexpr (context_has_param_tangents<Context>::value) {
            if (context.has_parameter_joint_dynamics_tangents()) {
                context.add_parameter_joint_dynamics_tangents();
            }
        } else {
            (void)context;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool wants_placement_cotangents_hook(const Context& context)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            return context.has_placement_cotangents();
        }
        return false;
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool has_inertia_cotangents_hook(const Context& context)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            return context.has_inertia_cotangents();
        }
        return false;
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void accumulate_inertia_cotangent_hook(Context& context,
        int body, const SpatialMotion<typename Context::value_type>& velocity,
        const SpatialMotion<typename Context::value_type>& acceleration,
        const SpatialMotion<typename Context::value_type>& force_bar)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            context.accumulate_inertia_cotangent(body, velocity, acceleration, force_bar);
        } else {
            (void)context;
            (void)body;
            (void)velocity;
            (void)acceleration;
            (void)force_bar;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void accumulate_placement_cotangent_hook(
        Context& context, int body, const SpatialForce<typename Context::value_type>& xi_bar)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            if (context.has_placement_cotangents()) {
                context.accumulate_placement_cotangent(body, xi_bar);
            }
        } else {
            (void)context;
            (void)body;
            (void)xi_bar;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void accumulate_gravity_cotangent_hook(Context& context,
        int body, const SpatialForce<typename Context::value_type>& acceleration_bar)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            if (context.has_gravity_cotangent()) {
                context.accumulate_gravity_cotangent(body, acceleration_bar);
            }
        } else {
            (void)context;
            (void)body;
            (void)acceleration_bar;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void accumulate_parameter_joint_dynamics_cotangents_hook(
        Context& context)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            if (context.has_parameter_joint_dynamics_cotangents()) {
                context.accumulate_parameter_joint_dynamics_cotangents();
            }
        } else {
            (void)context;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void negate_parameter_cotangents_hook(Context& context)
    {
        if constexpr (context_has_param_cotangents<Context>::value) {
            if (context.has_parameter_cotangents()) {
                context.negate_all_parameter_cotangents();
            }
        } else {
            (void)context;
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void set_parameter_gravity_and_passive_hook(
        Context& context, bool gravity_active, bool passive_active)
    {
        if constexpr (context_has_param_tangents<Context>::value
            || context_has_param_cotangents<Context>::value) {
            context.set_parameter_gravity_and_passive(gravity_active, passive_active);
        } else {
            (void)context;
            (void)gravity_active;
            (void)passive_active;
        }
    }

} // namespace articulus::detail::algorithm_core
