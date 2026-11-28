#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>

// The tangents of core/centroidal.hpp.
namespace articulus::detail::algorithm_core
{

    // H(q, input) and its tangent D_q H(q, input)[dq] + H(q, dinput). velocity() = V_i,
    // tangent_velocity() = its tangent, force() = F_i, tangent_force() = its tangent.
    template <class Context>
    ARTICULUS_HD void world_momentum_jvp(Context& context,
        const typename Context::scalar_type* input, const typename Context::scalar_type* dq,
        const typename Context::scalar_type* dinput,
        SpatialForce<typename Context::value_type>& wrench,
        SpatialForce<typename Context::value_type>& wrench_tangent)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const motion above
                = parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { };
            motion tangent = input_motion(context, body, dinput)
                - cross_motion(input_motion(context, body, dq), above);
            if (parent >= 0) {
                tangent += X.apply_motion(context.tangent_velocity(parent));
            }
            context.velocity(body) = above + input_motion(context, body, input);
            context.tangent_velocity(body) = tangent;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                context.force(body) = inertia.mul(context.velocity(body));
                context.tangent_force(body) = inertia.mul(tangent);
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.tangent_force(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.tangent_force(parent) += X.apply_force_to_parent(context.tangent_force(body)
                + cross_force(input_motion(context, body, dq), context.force(body)));
            context.force(parent) += X.apply_force_to_parent(context.force(body));
        }
        wrench = context.xup(0).apply_force_to_parent(context.force(0));
        wrench_tangent = context.xup(0).apply_force_to_parent(context.tangent_force(0));
    }

    // h and its tangent along (dq, dx).
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_jvp(Context& context,
        const typename Context::scalar_type* x, const typename Context::scalar_type* dq,
        const typename Context::scalar_type* dx, typename Context::scalar_type* h,
        typename Context::scalar_type* dh)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, dq);
        SpatialForce<value_type> wrench, tangent;
        world_momentum_jvp(context, x, dq, dx, wrench, tangent);
        store_wrench(context, h, wrench_at_center(wrench, center.com));
        store_wrench(context, dh,
            SpatialForce<value_type> {
                tangent.torque - center.rate.cross(wrench.force) - center.com.cross(tangent.force),
                tangent.force });
    }

    // Fused y += A_W^T twist and dy += dA_W(q, dq)^T twist + A_W^T twist_tangent in one forward
    // and one backward sweep. velocity() = T_i, acceleration() = m_i, c() = dm_i, force() = P_i,
    // articulated_bias() = W_i + dP_i.
    template <class Context>
    ARTICULUS_HD void add_world_map_transpose_jvp(Context& context,
        const typename Context::scalar_type* dq,
        const SpatialMotion<typename Context::value_type>& twist,
        const SpatialMotion<typename Context::value_type>& twist_tangent,
        typename Context::scalar_type* y, typename Context::scalar_type* dy)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body) = (parent >= 0 ? X.apply_motion(context.velocity(parent))
                                                  : SpatialMotion<value_type> { })
                + input_motion(context, body, dq);
            context.acceleration(body)
                = X.apply_motion(parent >= 0 ? context.acceleration(parent) : twist);
            context.c(body) = X.apply_motion(parent >= 0 ? context.c(parent) : twist_tangent);
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                const auto& T_i = context.velocity(body);
                const auto& m_i = context.acceleration(body);
                const auto p = inertia.mul(m_i);
                context.force(body) = p;
                context.articulated_bias(body)
                    = cross_force(T_i, p) + inertia.mul(context.c(body) - cross_motion(T_i, m_i));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& P = context.force(body);
            add_column_products(context, body, P, y);
            add_column_products(context, body,
                force_difference(
                    context.articulated_bias(body), cross_force(context.velocity(body), P)),
                dy);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.force(parent) += X.apply_force_to_parent(P);
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
        }
    }

    // Specialized version of add_world_map_transpose_jvp for pure-translation twists
    // (0, linear) and (0, dlinear): transports only 3D linear vectors and avoids inertia.mul.
    template <class Context>
    ARTICULUS_HD void add_world_translation_transpose_jvp(Context& context,
        const typename Context::scalar_type* dq, const Vec3<typename Context::value_type>& linear,
        const Vec3<typename Context::value_type>& dlinear, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body) = (parent >= 0 ? X.apply_motion(context.velocity(parent))
                                                  : SpatialMotion<value_type> { })
                + input_motion(context, body, dq);
            const Vec3<value_type> g
                = X.E * (parent >= 0 ? context.acceleration(parent).linear : linear);
            const Vec3<value_type> dg = X.E * (parent >= 0 ? context.c(parent).linear : dlinear);
            context.acceleration(body).linear = g;
            context.c(body).linear = dg;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                const auto& T_i = context.velocity(body);
                const Vec3<value_type> f_g = g * inertia.mass;
                const SpatialForce<value_type> p { inertia.center.cross(f_g), f_g };
                const Vec3<value_type> f_u = (dg - T_i.angular.cross(g)) * inertia.mass;
                const SpatialForce<value_type> pu { inertia.center.cross(f_u), f_u };
                context.force(body) = p;
                context.articulated_bias(body) = cross_force(T_i, p) + pu;
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& P = context.force(body);
            add_column_products(context, body, P, y);
            add_column_products(context, body,
                force_difference(
                    context.articulated_bias(body), cross_force(context.velocity(body), P)),
                dy);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.force(parent) += X.apply_force_to_parent(P);
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
        }
    }

    // y += A_G^T f, and dy += its tangent along (dq, df): dA_G(q, dq)^T f + A_G^T df.
    template <class Context>
    ARTICULUS_HD void centroidal_map_transpose_matvec_jvp(Context& context,
        const typename Context::scalar_type* f_input, const typename Context::scalar_type* dq,
        const typename Context::scalar_type* df_input, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, dq);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const SpatialForce<value_type> df = context.load_frame_force(df_input, 0);
        add_world_map_transpose_jvp(context, dq, twist_at_origin(f, center.com),
            SpatialMotion<value_type> {
                df.torque, df.force + center.rate.cross(f.torque) + center.com.cross(df.torque) },
            y, dy);
    }

    // y = dA_G(q, w) x and dy its tangent along (dq, dw, dx), which is second order in q: the
    // program at the top of this file with a tangent at every step. velocity() = V_i,
    // tangent_velocity() = dV_i, c() = E_i, tangent_acceleration() = dE_i, force() = F_i,
    // tangent_force() = dF_i, articulated_bias() = K_i, acceleration() = dK_i.
    template <class Context>
    ARTICULUS_HD void centroidal_map_rate_matvec_jvp(Context& context,
        const typename Context::scalar_type* w, const typename Context::scalar_type* x,
        const typename Context::scalar_type* dq, const typename Context::scalar_type* dw,
        const typename Context::scalar_type* dx, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        const auto center = composite_center(context, dq);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        SpatialForce<value_type> momentum_w, momentum_w_tangent;
        world_momentum_jvp(context, w, dq, dw, momentum_w, momentum_w_tangent);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto t = input_motion(context, body, w);
            const auto s = input_motion(context, body, dq);
            motion u { }, dV { }, transported_E { }, dE { };
            if (parent >= 0) {
                u = X.apply_motion(context.velocity(parent));
                dV = X.apply_motion(context.tangent_velocity(parent));
                transported_E = X.apply_motion(context.c(parent));
                dE = X.apply_motion(context.tangent_acceleration(parent));
            }
            dV = dV - cross_motion(s, u);
            dE = dE - cross_motion(s, transported_E)
                - cross_motion(input_motion(context, body, dw), u) - cross_motion(t, dV);
            context.velocity(body) = u + input_motion(context, body, x);
            context.tangent_velocity(body) = dV + input_motion(context, body, dx);
            context.c(body) = transported_E - cross_motion(t, u);
            context.tangent_acceleration(body) = dE;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                context.force(body) = inertia.mul(context.velocity(body));
                context.tangent_force(body) = inertia.mul(context.tangent_velocity(body));
                context.articulated_bias(body) = inertia.mul(context.c(body));
                context.acceleration(body) = as_motion(inertia.mul(dE));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.tangent_force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
                context.acceleration(body) = motion { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto t = input_motion(context, body, w);
            const auto s = input_motion(context, body, dq);
            const auto& F = context.force(body);
            const auto& dF = context.tangent_force(body);
            const auto G = context.articulated_bias(body) + cross_force(t, F);
            context.acceleration(parent) += as_motion(
                X.apply_force_to_parent(as_force(context.acceleration(body)) + cross_force(s, G)
                    + cross_force(input_motion(context, body, dw), F) + cross_force(t, dF)));
            context.articulated_bias(parent) += X.apply_force_to_parent(G);
            context.tangent_force(parent) += X.apply_force_to_parent(dF + cross_force(s, F));
            context.force(parent) += X.apply_force_to_parent(F);
        }
        const auto& root = context.xup(0);
        const auto F = root.apply_force_to_parent(context.force(0));
        const auto dF = root.apply_force_to_parent(context.tangent_force(0));
        const auto K = root.apply_force_to_parent(context.articulated_bias(0));
        const auto dK = root.apply_force_to_parent(as_force(context.acceleration(0)));
        const auto rate = momentum_w.force * inverse;
        store_wrench(context, y,
            SpatialForce<value_type> {
                K.torque - center.com.cross(K.force) - rate.cross(F.force), K.force });
        store_wrench(context, dy,
            SpatialForce<value_type> { dK.torque - center.rate.cross(K.force)
                    - center.com.cross(dK.force)
                    - (momentum_w_tangent.force * inverse).cross(F.force) - rate.cross(dF.force),
                dK.force });
    }

    // y += dA_G(q, w)^T f and dy += its tangent along (dq, dw, df). velocity() = T_i,
    // tangent_velocity() = dT_i, acceleration() = m_i, tangent_acceleration() = dm_i,
    // force() = P_i, tangent_force() = dP_i, articulated_bias() = W_i, c() = dW_i.
    template <class Context>
    ARTICULUS_HD void centroidal_map_rate_transpose_matvec_jvp(Context& context,
        const typename Context::scalar_type* w, const typename Context::scalar_type* f_input,
        const typename Context::scalar_type* dq, const typename Context::scalar_type* dw,
        const typename Context::scalar_type* df_input, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        const auto center = composite_center(context, dq);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const SpatialForce<value_type> df = context.load_frame_force(df_input, 0);
        SpatialForce<value_type> momentum_w, momentum_w_tangent;
        world_momentum_jvp(context, w, dq, dw, momentum_w, momentum_w_tangent);
        const auto rate = momentum_w.force * inverse;
        const auto rate_tangent = momentum_w_tangent.force * inverse;
        const auto twist = twist_at_origin(f, center.com);
        const motion twist_tangent { df.torque,
            df.force + center.rate.cross(f.torque) + center.com.cross(df.torque) };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto s = input_motion(context, body, dq);
            motion above { }, dT { };
            motion m = X.apply_motion(parent >= 0 ? context.acceleration(parent) : twist);
            motion dm = X.apply_motion(
                parent >= 0 ? context.tangent_acceleration(parent) : twist_tangent);
            if (parent >= 0) {
                above = X.apply_motion(context.velocity(parent));
                dT = X.apply_motion(context.tangent_velocity(parent));
            }
            dT = dT - cross_motion(s, above) + input_motion(context, body, dw);
            dm = dm - cross_motion(s, m);
            const motion T = above + input_motion(context, body, w);
            context.velocity(body) = T;
            context.tangent_velocity(body) = dT;
            context.acceleration(body) = m;
            context.tangent_acceleration(body) = dm;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                const auto p = inertia.mul(m);
                const auto dp = inertia.mul(dm);
                context.force(body) = p;
                context.tangent_force(body) = dp;
                context.articulated_bias(body)
                    = force_difference(cross_force(T, p), inertia.mul(cross_motion(T, m)));
                context.c(body)
                    = as_motion(force_difference(cross_force(dT, p) + cross_force(T, dp),
                        inertia.mul(cross_motion(dT, m) + cross_motion(T, dm))));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.tangent_force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
                context.c(body) = motion { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& T = context.velocity(body);
            const auto& P = context.force(body);
            const auto& dP = context.tangent_force(body);
            add_column_products(context, body,
                force_difference(context.articulated_bias(body), cross_force(T, P)), y);
            add_column_products(context, body,
                force_difference(force_difference(as_force(context.c(body)),
                                     cross_force(context.tangent_velocity(body), P)),
                    cross_force(T, dP)),
                dy);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto s = input_motion(context, body, dq);
            context.c(parent) += as_motion(X.apply_force_to_parent(
                as_force(context.c(body)) + cross_force(s, context.articulated_bias(body))));
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
            context.tangent_force(parent) += X.apply_force_to_parent(dP + cross_force(s, P));
            context.force(parent) += X.apply_force_to_parent(P);
        }
        add_world_translation_transpose_jvp(context, dq, rate.cross(f.torque),
            rate_tangent.cross(f.torque) + rate.cross(df.torque), y, dy);
    }

    // dh/dt and its tangent along the context's (dq, dv, da).
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation_jvp(
        Context& context, typename Context::scalar_type* dh, typename Context::scalar_type* ddh)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, context.dq_input);
        const auto rate = world_momentum_rate(context);
        const auto tangent = world_momentum_rate_tangent(context);
        store_wrench(context, dh, wrench_at_center(rate, center.com));
        store_wrench(context, ddh,
            SpatialForce<value_type> {
                tangent.torque - center.rate.cross(rate.force) - center.com.cross(tangent.force),
                tangent.force });
    }

} // namespace articulus::detail::algorithm_core
