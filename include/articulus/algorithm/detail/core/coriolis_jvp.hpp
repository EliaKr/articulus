#pragma once

#include <articulus/algorithm/detail/core/coriolis.hpp>

// The tangents of core/coriolis.hpp.
namespace articulus::detail::algorithm_core
{

    // y += C x and dy += the tangent along (dq, dv, dx). Tangents of v_i, y_i, a_i and F_i in
    // tangent_velocity(), articulated_bias(), tangent_acceleration() and tangent_force().
    template <class Context>
    ARTICULUS_HD void coriolis_matvec_jvp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* x, const typename Context::scalar_type* dq,
        const typename Context::scalar_type* dv, const typename Context::scalar_type* dx,
        typename Context::scalar_type* y, typename Context::scalar_type* dy)
    {
        using motion = SpatialMotion<typename Context::value_type>;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto s = input_motion(context, body, dq);
            const auto joint_v = input_motion(context, body, v);
            const auto joint_x = input_motion(context, body, x);
            const auto joint_dx = input_motion(context, body, dx);
            const motion above_v
                = parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { };
            const motion above_y = parent >= 0 ? X.apply_motion(context.c(parent)) : motion { };
            const motion above_a
                = parent >= 0 ? X.apply_motion(context.acceleration(parent)) : motion { };
            const motion velocity = above_v + joint_v;
            const motion field = above_y + joint_x;
            const motion accel = above_a + cross_motion(velocity, joint_x);
            motion tangent_v = input_motion(context, body, dv) - cross_motion(s, above_v);
            motion tangent_y = joint_dx - cross_motion(s, above_y);
            motion tangent_a = -cross_motion(s, above_a);
            if (parent >= 0) {
                tangent_v += X.apply_motion(context.tangent_velocity(parent));
                tangent_y += X.apply_motion(as_motion(context.articulated_bias(parent)));
                tangent_a += X.apply_motion(context.tangent_acceleration(parent));
            }
            tangent_a += cross_motion(tangent_v, joint_x) + cross_motion(velocity, joint_dx);
            context.velocity(body) = velocity;
            context.c(body) = field;
            context.acceleration(body) = accel;
            context.tangent_velocity(body) = tangent_v;
            context.articulated_bias(body) = as_force(tangent_y);
            context.tangent_acceleration(body) = tangent_a;
            const auto& inertia = context.inertia(body);
            const auto Iv = inertia.mul(velocity);
            const auto Iy = inertia.mul(field);
            const auto Idv = inertia.mul(tangent_v);
            const auto Idy = inertia.mul(tangent_y);
            context.force(body) = inertia.mul(accel)
                + half_force<Context>(force_difference(cross_force(velocity, Iy),
                                          inertia.mul(cross_motion(velocity, field)))
                    + cross_force(field, Iv));
            context.tangent_force(body) = inertia.mul(tangent_a)
                + half_force<Context>(
                    force_difference(cross_force(tangent_v, Iy) + cross_force(field, Idv)
                            + cross_force(velocity, Idy) + cross_force(tangent_y, Iv),
                        inertia.mul(
                            cross_motion(tangent_v, field) + cross_motion(velocity, tangent_y))));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            add_column_products(context, body, context.force(body), y);
            add_column_products(context, body, context.tangent_force(body), dy);
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                context.tangent_force(parent) += X.apply_force_to_parent(context.tangent_force(body)
                    + cross_force(input_motion(context, body, dq), context.force(body)));
                context.force(parent) += X.apply_force_to_parent(context.force(body));
            }
        }
    }

    // y += C^T x and dy += the tangent along (dq, dv, dx). Tangents of v_i and y_i in
    // tangent_velocity() and tangent_acceleration(), of Q_i in tangent_force() and of R_i in
    // acceleration().
    template <class Context>
    ARTICULUS_HD void coriolis_transpose_matvec_jvp(Context& context,
        const typename Context::scalar_type* v, const typename Context::scalar_type* x,
        const typename Context::scalar_type* dq, const typename Context::scalar_type* dv,
        const typename Context::scalar_type* dx, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        using motion = SpatialMotion<typename Context::value_type>;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto s = input_motion(context, body, dq);
            const motion above_v
                = parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { };
            const motion above_y = parent >= 0 ? X.apply_motion(context.c(parent)) : motion { };
            const motion velocity = above_v + input_motion(context, body, v);
            const motion field = above_y + input_motion(context, body, x);
            motion tangent_v = input_motion(context, body, dv) - cross_motion(s, above_v);
            motion tangent_y = input_motion(context, body, dx) - cross_motion(s, above_y);
            if (parent >= 0) {
                tangent_v += X.apply_motion(context.tangent_velocity(parent));
                tangent_y += X.apply_motion(context.tangent_acceleration(parent));
            }
            context.velocity(body) = velocity;
            context.c(body) = field;
            context.tangent_velocity(body) = tangent_v;
            context.tangent_acceleration(body) = tangent_y;
            const auto& inertia = context.inertia(body);
            const auto If = inertia.mul(field);
            const auto Idf = inertia.mul(tangent_y);
            const auto Iv = inertia.mul(velocity);
            const auto Idv = inertia.mul(tangent_v);
            context.force(body) = If;
            context.tangent_force(body) = Idf;
            context.articulated_bias(body) = half_force<Context>(
                force_difference(force_difference(cross_force(velocity, If),
                                     inertia.mul(cross_motion(velocity, field))),
                    cross_force(field, Iv)));
            context.acceleration(body) = as_motion(half_force<Context>(
                force_difference(cross_force(tangent_v, If) + cross_force(velocity, Idf),
                    cross_force(field, Idv) + cross_force(tangent_y, Iv)
                        + inertia.mul(
                            cross_motion(tangent_v, field) + cross_motion(velocity, tangent_y)))));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const auto& velocity = context.velocity(body);
            add_column_products(context, body,
                force_difference(
                    context.articulated_bias(body), cross_force(velocity, context.force(body))),
                y);
            add_column_products(context, body,
                force_difference(
                    force_difference(as_force(context.acceleration(body)),
                        cross_force(context.tangent_velocity(body), context.force(body))),
                    cross_force(velocity, context.tangent_force(body))),
                dy);
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                const auto s = input_motion(context, body, dq);
                context.tangent_force(parent) += X.apply_force_to_parent(
                    context.tangent_force(body) + cross_force(s, context.force(body)));
                context.acceleration(parent)
                    += as_motion(X.apply_force_to_parent(as_force(context.acceleration(body))
                        + cross_force(s, context.articulated_bias(body))));
                context.force(parent) += X.apply_force_to_parent(context.force(body));
                context.articulated_bias(parent)
                    += X.apply_force_to_parent(context.articulated_bias(body));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
