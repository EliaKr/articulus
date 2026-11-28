#pragma once

#include <articulus/algorithm/detail/core/coriolis.hpp>

// The cotangents of core/coriolis.hpp.
namespace articulus::detail::algorithm_core
{

    // y += C x, and the gradients of y_bar . C x onto q_bar, v_bar and x_bar. Primal arrays as in
    // coriolis_forward; force_cotangent() = Fbar_i, velocity_cotangent() = vbar_i,
    // articulated_bias() = ybar_i, acceleration_cotangent() = abar_i.
    template <class Context>
    ARTICULUS_HD void coriolis_matvec_vjp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* x, const typename Context::scalar_type* y_bar,
        typename Context::scalar_type* y, typename Context::scalar_type* q_bar,
        typename Context::scalar_type* v_bar, typename Context::scalar_type* x_bar)
    {
        using value_type = typename Context::value_type;
        coriolis_forward(context, v, x);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            add_column_products(context, body, context.force(body), y);
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
        // F_p += X^T F_c and (C x)_k = S_k . F, from the root.
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            SpatialMotion<value_type> cotangent = input_motion(context, body, y_bar);
            if (parent >= 0) {
                const auto pushed = context.xup(body).apply_motion(context.force_cotangent(parent));
                add_transport_cotangent(context, body, pushed, context.force(body), q_bar);
                cotangent += pushed;
            }
            context.force_cotangent(body) = cotangent;
            const auto& inertia = context.inertia(body);
            const auto imu = inertia.mul(cotangent);
            const auto& vel = context.velocity(body);
            const auto& y_i = context.c(body);
            context.acceleration_cotangent(body) = imu;
            context.velocity_cotangent(body)
                = force_negated(half_force<Context>(cross_force(cotangent, inertia.mul(y_i))
                    + cross_force(y_i, imu) + inertia.mul(cross_motion(y_i, cotangent))));
            context.articulated_bias(body) = half_force<Context>(force_difference(
                force_difference(cross_force(vel, imu), inertia.mul(cross_motion(vel, cotangent))),
                cross_force(cotangent, inertia.mul(vel))));
        }
        // The three forward recursions, from the leaves.
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int parent = context.parent(body);
            const auto joint_x = input_motion(context, body, x);
            const auto& velocity = context.velocity(body);
            const auto& abar = context.acceleration_cotangent(body);
            add_column_products(context, body,
                force_difference(context.articulated_bias(body), cross_force(velocity, abar)),
                x_bar);
            context.velocity_cotangent(body) += cross_force(joint_x, abar);
            add_column_products(context, body, context.velocity_cotangent(body), v_bar);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                const auto q_force = force_negated(
                    cross_force(context.acceleration(body) - cross_motion(velocity, joint_x), abar)
                    + cross_force(
                        velocity - input_motion(context, body, v), context.velocity_cotangent(body))
                    + cross_force(context.c(body) - joint_x, context.articulated_bias(body)));
                add_column_products(context, body, q_force, q_bar);
                context.acceleration_cotangent(parent) += X.apply_force_to_parent(abar);
                context.velocity_cotangent(parent)
                    += X.apply_force_to_parent(context.velocity_cotangent(body));
                context.articulated_bias(parent)
                    += X.apply_force_to_parent(context.articulated_bias(body));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
