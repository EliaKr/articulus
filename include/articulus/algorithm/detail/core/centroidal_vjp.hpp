#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>

// The cotangents of core/centroidal.hpp.
namespace articulus::detail::algorithm_core
{

    // h, and the gradients of f . h: q_bar in q, x_bar = A_G^T f in x.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_vjp(Context& context,
        const typename Context::scalar_type* x, const typename Context::scalar_type* f_input,
        typename Context::scalar_type* h, typename Context::scalar_type* q_bar,
        typename Context::scalar_type* x_bar)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, nullptr);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const auto wrench = add_world_momentum_cotangent<true>(
            context, x, twist_at_origin(f, center.com), q_bar, x_bar);
        store_wrench(context, h, wrench_at_center(wrench, center.com));
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        add_world_translation_transpose(context, f.torque.cross(wrench.force) * inverse, q_bar);
    }

    // centroidal_momentum(), also storing (c, l / M), the center of mass and its velocity along
    // x, in `center` (one 6-vector in the frame arrays' layout): all that
    // centroidal_momentum_vjp_from_center needs of the forward.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_keep_center(Context& context,
        const typename Context::scalar_type* x, typename Context::scalar_type* h,
        typename Context::scalar_type* center)
    {
        using value_type = typename Context::value_type;
        const auto composite = composite_center(context, nullptr);
        const auto wrench = world_momentum(context, x);
        store_wrench(context, h, wrench_at_center(wrench, composite.com));
        const value_type inverse = value_type(typename Context::scalar_type(1)) / composite.mass;
        store_wrench(
            context, center, SpatialForce<value_type> { composite.com, wrench.force * inverse });
    }

    // centroidal_momentum_vjp's q_bar and x_bar from what centroidal_momentum_keep_center stored
    // for the same q and x: no composite center and no momentum sweeps.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_vjp_from_center(Context& context,
        const typename Context::scalar_type* x, const typename Context::scalar_type* center,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* q_bar,
        typename Context::scalar_type* x_bar)
    {
        using value_type = typename Context::value_type;
        const SpatialForce<value_type> kept = context.load_frame_force(center, 0);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        add_world_momentum_cotangent(context, x, twist_at_origin(f, kept.torque), q_bar, x_bar);
        add_world_translation_transpose(context, f.torque.cross(kept.force), q_bar);
    }

    // y += A_G(q)^T f, also storing (c, (1 / M, 0, 0)) in `center` (one 6-vector in the frame
    // arrays' layout): all that centroidal_map_transpose_matvec_vjp_from_center needs of the
    // forward.
    template <class Context>
    ARTICULUS_HD void centroidal_map_transpose_matvec_keep_center(Context& context,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* y,
        typename Context::scalar_type* center)
    {
        using value_type = typename Context::value_type;
        const auto composite = composite_center(context, nullptr);
        add_world_map_transpose(
            context, twist_at_origin(context.load_frame_force(f_input, 0), composite.com), y);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / composite.mass;
        store_wrench(context, center,
            SpatialForce<value_type> {
                composite.com, Vec3<value_type> { inverse, value_type { }, value_type { } } });
    }

    // The cotangents (q_bar, f_bar = A_G y_bar) of y = A_G(q)^T f from what
    // centroidal_map_transpose_matvec_keep_center stored for the same q: no composite center sweep
    // and no recomputation of y.
    template <class Context>
    ARTICULUS_HD void centroidal_map_transpose_matvec_vjp_from_center(Context& context,
        const typename Context::scalar_type* center, const typename Context::scalar_type* f_input,
        const typename Context::scalar_type* y_bar, typename Context::scalar_type* q_bar,
        typename Context::scalar_type* f_bar)
    {
        using value_type = typename Context::value_type;
        const SpatialForce<value_type> kept = context.load_frame_force(center, 0);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const auto wrench = add_world_momentum_cotangent<true>(
            context, y_bar, twist_at_origin(f, kept.torque), q_bar, nullptr);
        store_wrench(context, f_bar, wrench_at_center(wrench, kept.torque));
        add_world_translation_transpose(
            context, f.torque.cross(wrench.force) * kept.force.x, q_bar);
    }

    // y = dA_G(q, w) x and the gradients of f . y onto q_bar, w_bar and x_bar: the program at the
    // top of this file reversed. velocity() = V_i, c() = E_i, force() = F_i,
    // articulated_bias() = K_i, acceleration() = Kbar_i, force_cotangent() = Fbar_i,
    // acceleration_cotangent() = Ebar_i, velocity_cotangent() = Vbar_i.
    template <class Context>
    ARTICULUS_HD void centroidal_map_rate_matvec_vjp(Context& context,
        const typename Context::scalar_type* w, const typename Context::scalar_type* x,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* y,
        typename Context::scalar_type* q_bar, typename Context::scalar_type* w_bar,
        typename Context::scalar_type* x_bar)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        const auto center = composite_center(context, w);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto t = input_motion(context, body, w);
            motion u { }, transported_E { };
            if (parent >= 0) {
                u = X.apply_motion(context.velocity(parent));
                transported_E = X.apply_motion(context.c(parent));
            }
            context.velocity(body) = u + input_motion(context, body, x);
            context.c(body) = transported_E - cross_motion(t, u);
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                context.force(body) = inertia.mul(context.velocity(body));
                context.articulated_bias(body) = inertia.mul(context.c(body));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body)
                    + cross_force(input_motion(context, body, w), context.force(body)));
            context.force(parent) += X.apply_force_to_parent(context.force(body));
        }
        const auto& root = context.xup(0);
        const auto F = root.apply_force_to_parent(context.force(0));
        const auto K = root.apply_force_to_parent(context.articulated_bias(0));
        const auto& rate = center.rate;
        store_wrench(context, y,
            SpatialForce<value_type> {
                K.torque - center.com.cross(K.force) - rate.cross(F.force), K.force });

        // K_p += X^T (K_c + t_c x* F_c) and F_p += X^T F_c, from the root.
        context.acceleration(0) = root.apply_motion(twist_at_origin(f, center.com));
        context.force_cotangent(0) = root.apply_motion(translation_twist(rate.cross(f.torque)));
        context.acceleration_cotangent(0) = SpatialForce<value_type> { };
        context.velocity_cotangent(0) = SpatialForce<value_type> { };
        for (int body = 1; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto t = input_motion(context, body, w);
            const auto& body_force = context.force(body);
            const auto pushed_K = X.apply_motion(context.acceleration(parent));
            const auto pushed_F = X.apply_motion(context.force_cotangent(parent));
            const auto q_force = force_negated(
                cross_force(pushed_K, context.articulated_bias(body) + cross_force(t, body_force))
                + cross_force(pushed_F, body_force));
            add_column_products(context, body, q_force, q_bar);
            add_transport_cotangent(context, body, pushed_K, body_force, w_bar);
            context.acceleration(body) = pushed_K;
            context.force_cotangent(body) = pushed_F - cross_motion(t, pushed_K);
            const auto& inertia = context.inertia(body);
            context.acceleration_cotangent(body) = inertia.mul(pushed_K);
            context.velocity_cotangent(body) = inertia.mul(context.force_cotangent(body));
        }
        // E_i = X_i E_p - t_i x u_i and V_i = u_i + S_i x_i, from the leaves.
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto t = input_motion(context, body, w);
            const auto u = context.velocity(body) - input_motion(context, body, x);
            const auto& Ebar = context.acceleration_cotangent(body);
            const auto& Vbar = context.velocity_cotangent(body);
            const auto through_u = Vbar + cross_force(t, Ebar);
            const auto q_force
                = force_negated(cross_force(context.c(body) + cross_motion(t, u), Ebar)
                    + cross_force(u, through_u));
            add_column_products(context, body, q_force, q_bar);
            add_transport_cotangent(context, body, u, Ebar, w_bar);
            add_column_products(context, body, Vbar, x_bar);
            context.acceleration_cotangent(parent) += X.apply_force_to_parent(Ebar);
            context.velocity_cotangent(parent) += X.apply_force_to_parent(through_u);
        }
        // The moving center and the moving rate of the center: dc . (f_k x K_l) and
        // g . l(q, w) with g = (f_k x l(q, x)) / M, fused in one sweep over the tree.
        const Vec3<value_type> g_K = f.torque.cross(K.force) * inverse;
        const Vec3<value_type> g_F = f.torque.cross(F.force) * inverse;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body)
                = (parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { })
                + input_motion(context, body, w);
            const Vec3<value_type> mF_lin
                = X.E * (parent >= 0 ? context.acceleration(parent).linear : g_F);
            const Vec3<value_type> mK_lin = X.E * (parent >= 0 ? context.c(parent).linear : g_K);
            context.acceleration(body).linear = mF_lin;
            context.c(body).linear = mK_lin;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                const auto& V_i = context.velocity(body);
                const Vec3<value_type> fF = mF_lin * inertia.mass;
                const SpatialForce<value_type> pF { inertia.center.cross(fF), fF };
                const Vec3<value_type> fK = mK_lin * inertia.mass;
                const SpatialForce<value_type> pK { inertia.center.cross(fK), fK };
                const SpatialMotion<value_type> mF { Vec3<value_type> { }, mF_lin };
                context.force(body) = pF;
                context.articulated_bias(body) = force_difference(
                    pK, cross_force(mF, inertia.mul(V_i)) + cross_force(V_i, pF));
            } else {
                context.force(0) = SpatialForce<value_type> { };
                context.articulated_bias(0) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            context.articulated_bias(body)
                += cross_force(input_motion(context, body, w), context.force(body));
            add_column_products(context, body, context.articulated_bias(body), q_bar);
            add_column_products(context, body, context.force(body), w_bar);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.force(parent) += X.apply_force_to_parent(context.force(body));
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
        }
    }

    // dh/dt, and the gradients of f . dh/dt onto the context's q_bar, v_bar and a_bar outputs.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation_vjp(Context& context,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* dh)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, nullptr);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const auto rate = world_momentum_rate(context);
        store_wrench(context, dh, wrench_at_center(rate, center.com));
        const auto twist = twist_at_origin(f, center.com);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity_cotangent(body) = SpatialForce<value_type> { };
            context.acceleration_cotangent(body) = SpatialForce<value_type> { };
            const auto pushed = context.xup(body).apply_motion(
                parent >= 0 ? context.force_cotangent(parent) : twist);
            if (parent >= 0) {
                add_transport_cotangent(
                    context, body, pushed, context.force(body), context.q_bar_output);
            }
            context.force_cotangent(body) = pushed;
        }
        reverse_initialize_rnea_forces(context);
        reverse_forward_accelerations(context);
        reverse_forward_velocities(context);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        add_world_translation_transpose(
            context, f.torque.cross(rate.force) * inverse, context.q_bar_output);
    }

    // dh/dt (without computing h), also storing (c, dl / M) in `center` (one 6-vector).
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation_keep_center(
        Context& context, typename Context::scalar_type* dh, typename Context::scalar_type* center)
    {
        using value_type = typename Context::value_type;
        const auto composite = composite_center(context, nullptr);
        const auto rate = world_momentum_rate(context);
        store_wrench(context, dh, wrench_at_center(rate, composite.com));
        const value_type inverse = value_type(typename Context::scalar_type(1)) / composite.mass;
        store_wrench(
            context, center, SpatialForce<value_type> { composite.com, rate.force * inverse });
    }

    // centroidal_momentum_time_variation_vjp's cotangents from what
    // centroidal_momentum_time_variation_keep_center stored in `center` (skips composite_center
    // and dh store).
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation_vjp_from_center(Context& context,
        const typename Context::scalar_type* center, const typename Context::scalar_type* f_input)
    {
        using value_type = typename Context::value_type;
        const SpatialForce<value_type> kept = context.load_frame_force(center, 0);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        world_momentum_rate(context);
        const auto twist = twist_at_origin(f, kept.torque);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity_cotangent(body) = SpatialForce<value_type> { };
            context.acceleration_cotangent(body) = SpatialForce<value_type> { };
            const auto pushed = context.xup(body).apply_motion(
                parent >= 0 ? context.force_cotangent(parent) : twist);
            if (parent >= 0) {
                add_transport_cotangent(
                    context, body, pushed, context.force(body), context.q_bar_output);
            }
            context.force_cotangent(body) = pushed;
        }
        reverse_initialize_rnea_forces(context);
        reverse_forward_accelerations(context);
        reverse_forward_velocities(context);
        add_world_translation_transpose(context, f.torque.cross(kept.force), context.q_bar_output);
    }

} // namespace articulus::detail::algorithm_core
