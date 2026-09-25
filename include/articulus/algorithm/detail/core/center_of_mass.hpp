#pragma once

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/config.hpp>
#include <articulus/math/vec3.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/reference.hpp>
#include <articulus/spatial/transform.hpp>

// Center of mass and its Jacobian, and their time derivatives.
//
// Everything is expressed in the world frame unless stated otherwise. The universe (body 0) is
// fixed and never contributes mass. A backend context supplies:
//   value_type                   scalar (T, or a SIMD pack) of the arithmetic
//   body_count(), parent(i)      tree, parents before children
//   mass(i), center(i)           link mass and COM in the body frame
//   pose(i)                      body-to-world pose
//   velocity(i), acceleration(i) cached body-local spatial motions (only where used)
//                                (velocity(i) as in core/jacobian_time_derivative.hpp)
//   subtree_mass(i), subtree_moment(i), subtree_moment_rate(i)   per-body scratch
//   clear_com_jacobian(out), add_com_column(out, k, Vec3)   3 x nv output
// plus the Jacobian hooks of JacobianContext (joint columns, mimic hooks, output stores).
namespace articulus::detail::algorithm_core
{

    // World velocity of the COM point of body `i` (body-local motion `v`, COM `c`).
    template <class Context>
    ARTICULUS_HD Vec3<typename Context::value_type> com_point_velocity(
        Context& context, int body)
    {
        const auto velocity = context.velocity(body);
        return context.pose(body).rotation.act(
            velocity.linear + velocity.angular.cross(context.center(body)));
    }

    // Total mass, COM position and (optionally) COM velocity and classical acceleration.
    //
    // The COM point of a body has, in body axes,
    //   v_p = v + w x c,        a_p = A + w x v + alpha x c + w x (w x c)
    // where (w, v) is the body's spatial velocity, (alpha, A) its spatial acceleration and c the
    // COM in the body frame; the world values rotate these by the body orientation.
    template <class Context, bool WithVelocity, bool WithAcceleration>
    ARTICULUS_HD void center_of_mass_state(Context& context, Vec3<typename Context::value_type>& com,
        Vec3<typename Context::value_type>* com_velocity,
        Vec3<typename Context::value_type>* com_acceleration)
    {
        using value_type = typename Context::value_type;
        using vec3 = Vec3<value_type>;

        value_type total(0);
        vec3 moment { value_type(0), value_type(0), value_type(0) };
        vec3 velocity_moment = moment;
        vec3 acceleration_moment = moment;

        for (int body = 1; body < context.body_count(); ++body) {
            const value_type mass = context.mass(body);
            const auto center = context.center(body);
            const auto pose = context.pose(body);
            total = total + mass;
            moment += (pose.translation + pose.rotation.act(center)) * mass;
            if constexpr (WithVelocity) {
                const auto motion = context.velocity(body);
                const vec3 point_velocity = motion.linear + motion.angular.cross(center);
                velocity_moment += pose.rotation.act(point_velocity) * mass;
                if constexpr (WithAcceleration) {
                    const auto acceleration = context.acceleration(body);
                    const vec3 point_acceleration = acceleration.linear
                        + motion.angular.cross(motion.linear)
                        + acceleration.angular.cross(center)
                        + motion.angular.cross(motion.angular.cross(center));
                    acceleration_moment += pose.rotation.act(point_acceleration) * mass;
                }
            }
        }

        const value_type inverse = value_type(1) / total;
        com = moment * inverse;
        if constexpr (WithVelocity) {
            *com_velocity = velocity_moment * inverse;
            if constexpr (WithAcceleration) {
                *com_acceleration = acceleration_moment * inverse;
            }
        }
    }

    // Subtree mass m_j and mass-weighted COM moment  sum_{i in subtree(j)} m_i p_i  (world), and
    // with `WithVelocity` the moment rate  sum m_i dp_i/dt. Returns the total mass.
    template <bool WithVelocity, class Context>
    ARTICULUS_HD typename Context::value_type subtree_moments(Context& context)
    {
        using value_type = typename Context::value_type;
        const int count = context.body_count();
        value_type total(0);
        for (int body = 1; body < count; ++body) {
            const value_type mass = context.mass(body);
            const auto pose = context.pose(body);
            total = total + mass;
            context.subtree_mass(body) = mass;
            context.subtree_moment(body)
                = (pose.translation + pose.rotation.act(context.center(body))) * mass;
            if constexpr (WithVelocity) {
                context.subtree_moment_rate(body) = com_point_velocity(context, body) * mass;
            }
        }
        for (int body = count - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            if (parent >= 1) {
                context.subtree_mass(parent)
                    = context.subtree_mass(parent) + context.subtree_mass(body);
                context.subtree_moment(parent) += context.subtree_moment(body);
                if constexpr (WithVelocity) {
                    context.subtree_moment_rate(parent) += context.subtree_moment_rate(body);
                }
            }
        }
        return total;
    }

    // COM Jacobian, 3 x nv column-major (`output[3 * k + r]`). A joint column s = (w, v0) (world
    // origin) moves every body of the joint's subtree, so the COM moves with
    //   dcom/dq_k = (1/M) sum_{i in subtree} m_i (v0 + w x p_i) = (m_sub v0 + w x moment_sub) / M .
    // A mimic joint adds its own column, scaled by the multiplier, to its source's column.
    template <class Context>
    ARTICULUS_HD void compute_com_jacobian(Context& context, typename Context::scalar_type* output)
    {
        using value_type = typename Context::value_type;

        const value_type inverse = value_type(1) / subtree_moments<false>(context);
        context.clear_com_jacobian(output);
        for (int body = 1; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            const value_type mass = context.subtree_mass(body) * inverse;
            const auto moment = context.subtree_moment(body) * inverse;
            for (int column = 0; column < dimension; ++column) {
                const auto s = world_column(context, body, column);
                context.add_com_column(output, context.velocity_index(body) + column,
                    s.linear * mass + s.angular.cross(moment));
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (context.body_is_mimic(body)) {
                    const auto s = world_column(context, body, 0);
                    context.add_com_column(output, context.mimic_source_velocity_index(body),
                        (s.linear * mass + s.angular.cross(moment))
                            * context.mimic_multiplier(body));
                }
            }
        }
    }

    // Time derivative of the COM Jacobian. A world column moves as d s/dt = V_j x s with V_j the
    // world-origin velocity of its body, so
    //   d/dt (m_sub v0 + w x moment) = m_sub dv0 + dw x moment + w x moment_rate .
    template <class Context>
    ARTICULUS_HD void compute_com_jacobian_derivative(
        Context& context, typename Context::scalar_type* output)
    {
        using value_type = typename Context::value_type;

        const value_type inverse = value_type(1) / subtree_moments<true>(context);
        context.clear_com_jacobian(output);
        for (int body = 1; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            bool mimic = false;
            if constexpr (context_supports_mimic<Context>::value) {
                mimic = context.body_is_mimic(body);
            }
            if (dimension == 0 && !mimic) {
                continue;
            }
            const value_type mass = context.subtree_mass(body) * inverse;
            const auto moment = context.subtree_moment(body) * inverse;
            const auto moment_rate = context.subtree_moment_rate(body) * inverse;
            typename Context::motion_type velocity { };
            if (!context.has_jacobian_rates()) {
                velocity = world_body_velocity(context, body);
            }
            for (int column = 0; column < dimension; ++column) {
                const auto s = world_column(context, body, column);
                const auto rate = world_column_rate(context, body, column, s, velocity);
                context.add_com_column(output, context.velocity_index(body) + column,
                    rate.linear * mass + rate.angular.cross(moment) + s.angular.cross(moment_rate));
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (mimic) {
                    const auto s = world_column(context, body, 0);
                    const auto rate = world_column_rate(context, body, 0, s, velocity);
                    context.add_com_column(output, context.mimic_source_velocity_index(body),
                        (rate.linear * mass + rate.angular.cross(moment)
                            + s.angular.cross(moment_rate))
                            * context.mimic_multiplier(body));
                }
            }
        }
    }

} // namespace articulus::detail::algorithm_core
