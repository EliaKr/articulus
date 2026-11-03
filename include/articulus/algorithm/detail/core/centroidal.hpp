#pragma once

#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

// Centroidal dynamics, its map and their products, at the center of mass in world axes, angular
// first in every 6-vector. The universe
// (body 0) is at rest and never contributes mass.
//
// With H(q, x) = sum_i X_i^T I_i V_i(x) the momentum about the world origin of the velocity field
// x, c the center of mass and M the total mass, the centroidal map and momentum are
//
//   A_G(q) x = h(q, x) = (k - c x l, l),   (k, l) = H(q, x)
//
// A velocity field w moves the composite: dc = l(q, w) / M. So the map's time variation at v = w is
// a directional derivative in q of the momentum of a fixed x,
//
//   dA_G(q, w) x = D_q h(q, x)[w] = (dk - c x dl - (l(q, w) / M) x l(q, x), dl),
//   (dk, dl) = D_q H(q, x)[w]
//
// with the right trivialization of core/rnea_jvp.hpp. This is what makes every first derivative of
// A_G x or A_G^T f one of three faces of the same trilinear form f . dA_G(q, w) x:
//
//   in x (dA_G^T f),  in w (the adjoint of a momentum, in q),  in f (dA_G x).
//
// For a cotangent f = (f_k, f_l) on h, the world-origin twist it pairs with H is
// m = (f_k, f_l + c x f_k). In the world frame, with T_i the twist of w, V_i that of x, s_k a world
// column and b(k) its body,
//
//   D_q H(q, x)[w] = sum_i (T_i x* I_i V_i - I_i sum_{k above i} (T_i - T_b(k)) x s_k x_k)
//
// Collecting the coefficient of x_k gives the adjoint in x, and that of T_j the adjoint in w:
//
//   x_bar_k = S_k . (W_b - T_b x* P_b),   q_bar_k = S_k . G_b
//   P_i = sum_{j in sub(i)} I_j m_j
//   W_i = sum_{j in sub(i)} (T_j x* (I_j m_j) - I_j (T_j x m_j))
//   G_i = sum_{j in sub(i)} (-m_j x* (I_j V_j) - V_j x* (I_j m_j) + (S_j x_j) x* P_j)
//
// all of which are one forward and one backward pass in the bodies' own frames, with m_j = X_j m_p
// a rigid twist. The tangents and the second-order adjoints below follow from these and from the
// primal program of D_q H:
//
//   V_i = X_i V_p + S_i x_i                 u_i = X_i V_p
//   E_i = X_i E_p - t_i x u_i               t_i = S_i w_i
//   F_i = I_i V_i + sum_c X_c^T F_c
//   K_i = I_i E_i + sum_c X_c^T (K_c + t_c x* F_c),    D_q H(q, x)[w] = K_root
namespace articulus::detail::algorithm_core
{

    template <class Value> struct CompositeCenter
    {
        Value mass { };
        Vec3<Value> com { };
        Vec3<Value> rate { };
    };

    // The total mass, center of mass, and the center's rate along the velocity field `direction`
    // (J_com direction; zero for a null field). Scratch: acceleration() and force().
    template <class Context>
    ARTICULUS_HD CompositeCenter<typename Context::value_type> composite_center(
        Context& context, const typename Context::scalar_type* direction)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.acceleration(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.acceleration(parent))
                               : SpatialMotion<value_type> { })
                + input_motion(context, body, direction);
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            if (body == 0) {
                context.force(0) = SpatialForce<value_type> { };
                context.acceleration(0).linear = Vec3<value_type> { };
                continue;
            }
            const auto inertia = context.inertia(body);
            const auto moment = inertia.center * inertia.mass;
            const auto& twist = context.acceleration(body);
            context.force(body) = SpatialForce<value_type> {
                twist.linear * inertia.mass + twist.angular.cross(moment), moment
            };
            context.acceleration(body).linear
                = Vec3<value_type> { inertia.mass, value_type { }, value_type { } };
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto pose = context.xup(body).to_pose();
            const value_type mass = context.acceleration(body).linear.x;
            context.acceleration(parent).linear.x = context.acceleration(parent).linear.x + mass;
            context.force(parent).torque += pose.rotation.act(context.force(body).torque);
            context.force(parent).force
                += pose.rotation.act(context.force(body).force) + pose.translation * mass;
        }
        const auto root = context.xup(0).to_pose();
        const value_type mass = context.acceleration(0).linear.x;
        const value_type inverse = value_type(typename Context::scalar_type(1)) / mass;
        return { mass, root.rotation.act(context.force(0).force) * inverse + root.translation,
            root.rotation.act(context.force(0).torque) * inverse };
    }

    // h from H: a world-origin wrench at the center of mass.
    template <class T>
    ARTICULUS_HD SpatialForce<T> wrench_at_center(const SpatialForce<T>& wrench, const Vec3<T>& com)
    {
        return { wrench.torque - com.cross(wrench.force), wrench.force };
    }

    // The twist at the world origin that pairs with H as f pairs with h.
    template <class T>
    ARTICULUS_HD SpatialMotion<T> twist_at_origin(const SpatialForce<T>& f, const Vec3<T>& com)
    {
        return { f.torque, f.force + com.cross(f.torque) };
    }

    // H(q, input). velocity() = V_i, force() = F_i.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> world_momentum(
        Context& context, const typename Context::scalar_type* input)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.velocity(parent))
                               : SpatialMotion<value_type> { })
                + input_motion(context, body, input);
            context.force(body) = body >= 1 ? context.inertia(body).mul(context.velocity(body))
                                            : SpatialForce<value_type> { };
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            context.force(context.parent(body))
                += context.xup(body).apply_force_to_parent(context.force(body));
        }
        return context.xup(0).apply_force_to_parent(context.force(0));
    }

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
                const auto inertia = context.inertia(body);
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

    // output += A_W^T twist, A_W the map of H: the rigid twist through the subtree inertias, which
    // is J_com^T for a pure translation. Scratch: acceleration() and force().
    template <class Context>
    ARTICULUS_HD void add_world_map_transpose(Context& context,
        const SpatialMotion<typename Context::value_type>& twist,
        typename Context::scalar_type* output)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.acceleration(body) = context.xup(body).apply_motion(
                parent >= 0 ? context.acceleration(parent) : twist);
            context.force(body) = body >= 1 ? context.inertia(body).mul(context.acceleration(body))
                                            : SpatialForce<value_type> { };
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            add_column_products(context, body, context.force(body), output);
            context.force(context.parent(body))
                += context.xup(body).apply_force_to_parent(context.force(body));
        }
    }

    // output += dA_W(q, w)^T twist. velocity() = T_i, acceleration() = m_i, force() = P_i,
    // articulated_bias() = W_i.
    template <class Context>
    ARTICULUS_HD void add_world_rate_transpose(Context& context,
        const typename Context::scalar_type* w,
        const SpatialMotion<typename Context::value_type>& twist,
        typename Context::scalar_type* output)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body) = (parent >= 0 ? X.apply_motion(context.velocity(parent))
                                                  : SpatialMotion<value_type> { })
                + input_motion(context, body, w);
            context.acceleration(body)
                = X.apply_motion(parent >= 0 ? context.acceleration(parent) : twist);
            if (body >= 1) {
                const auto inertia = context.inertia(body);
                const auto& T_i = context.velocity(body);
                const auto& m_i = context.acceleration(body);
                const auto p = inertia.mul(m_i);
                context.force(body) = p;
                context.articulated_bias(body)
                    = force_difference(cross_force(T_i, p), inertia.mul(cross_motion(T_i, m_i)));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            add_column_products(context, body,
                force_difference(context.articulated_bias(body),
                    cross_force(context.velocity(body), context.force(body))),
                output);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.force(parent) += X.apply_force_to_parent(context.force(body));
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
        }
    }

    // q_bar += the gradient in q of twist . H(q, input), and, when not null, x_bar += A_W^T twist.
    // velocity() = V_i, acceleration() = m_i, force() = P_i, articulated_bias() = G_i.
    template <class Context>
    ARTICULUS_HD void add_world_momentum_cotangent(Context& context,
        const typename Context::scalar_type* input,
        const SpatialMotion<typename Context::value_type>& twist,
        typename Context::scalar_type* q_bar, typename Context::scalar_type* x_bar)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body) = (parent >= 0 ? X.apply_motion(context.velocity(parent))
                                                  : SpatialMotion<value_type> { })
                + input_motion(context, body, input);
            context.acceleration(body)
                = X.apply_motion(parent >= 0 ? context.acceleration(parent) : twist);
            if (body >= 1) {
                const auto inertia = context.inertia(body);
                const auto& V_i = context.velocity(body);
                const auto& m_i = context.acceleration(body);
                const auto p = inertia.mul(m_i);
                context.force(body) = p;
                context.articulated_bias(body)
                    = force_negated(cross_force(m_i, inertia.mul(V_i)) + cross_force(V_i, p));
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            context.articulated_bias(body)
                += cross_force(input_motion(context, body, input), context.force(body));
            add_column_products(context, body, context.articulated_bias(body), q_bar);
            add_column_products(context, body, context.force(body), x_bar);
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.force(parent) += X.apply_force_to_parent(context.force(body));
            context.articulated_bias(parent)
                += X.apply_force_to_parent(context.articulated_bias(body));
        }
    }

    // A pure translation twist.
    template <class T> ARTICULUS_HD SpatialMotion<T> translation_twist(const Vec3<T>& linear)
    {
        return { Vec3<T> { }, linear };
    }

    template <class Context>
    ARTICULUS_HD void store_wrench(Context& context, typename Context::scalar_type* output,
        const SpatialForce<typename Context::value_type>& wrench)
    {
        if (output != nullptr) {
            context.store_frame_motion(output, 0, as_motion(wrench));
        }
    }

    // h = A_G(q) x. Also the matrix-free map product.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum(
        Context& context, const typename Context::scalar_type* x, typename Context::scalar_type* h)
    {
        const auto center = composite_center(context, nullptr);
        store_wrench(context, h, wrench_at_center(world_momentum(context, x), center.com));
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
        const auto wrench = world_momentum(context, x);
        store_wrench(context, h, wrench_at_center(wrench, center.com));
        add_world_momentum_cotangent(context, x, twist_at_origin(f, center.com), q_bar, x_bar);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        add_world_map_transpose(
            context, translation_twist(f.torque.cross(wrench.force) * inverse), q_bar);
    }

    // y += A_G(q)^T f.
    template <class Context>
    ARTICULUS_HD void centroidal_map_transpose_matvec(Context& context,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* y)
    {
        const auto center = composite_center(context, nullptr);
        add_world_map_transpose(
            context, twist_at_origin(context.load_frame_force(f_input, 0), center.com), y);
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
        const auto twist = twist_at_origin(f, center.com);
        add_world_map_transpose(context, twist, y);
        add_world_rate_transpose(context, dq, twist, dy);
        add_world_map_transpose(context,
            SpatialMotion<value_type> {
                df.torque, df.force + center.rate.cross(f.torque) + center.com.cross(df.torque) },
            dy);
    }

    // y += dA_G(q, w)^T f = dA_W(q, w)^T m + A_W^T (0, dc x f_k).
    template <class Context>
    ARTICULUS_HD void centroidal_map_rate_transpose_matvec(Context& context,
        const typename Context::scalar_type* w, const typename Context::scalar_type* f_input,
        typename Context::scalar_type* y)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, w);
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        add_world_rate_transpose(context, w, twist_at_origin(f, center.com), y);
        add_world_map_transpose(context, translation_twist(center.rate.cross(f.torque)), y);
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
                const auto inertia = context.inertia(body);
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
        const auto center = composite_center(context, nullptr);
        const value_type inverse = value_type(typename Context::scalar_type(1)) / center.mass;
        const SpatialForce<value_type> f = context.load_frame_force(f_input, 0);
        const auto momentum_w = world_momentum(context, w).force;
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
                const auto inertia = context.inertia(body);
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
        const auto rate = momentum_w * inverse;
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
            add_transport_cotangent(context, body, pushed_K,
                context.articulated_bias(body) + cross_force(t, body_force), q_bar);
            add_transport_cotangent(context, body, pushed_K, body_force, w_bar);
            add_transport_cotangent(context, body, pushed_F, body_force, q_bar);
            context.acceleration(body) = pushed_K;
            context.force_cotangent(body) = pushed_F - cross_motion(t, pushed_K);
            const auto inertia = context.inertia(body);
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
            add_transport_cotangent(
                context, body, context.c(body) + cross_motion(t, u), Ebar, q_bar);
            add_transport_cotangent(context, body, u, Ebar, w_bar);
            add_transport_cotangent(context, body, u, through_u, q_bar);
            add_column_products(context, body, Vbar, x_bar);
            context.acceleration_cotangent(parent) += X.apply_force_to_parent(Ebar);
            context.velocity_cotangent(parent) += X.apply_force_to_parent(through_u);
        }
        // The moving center and the moving rate of the center: dc . (f_k x K_l) and
        // g . l(q, w) with g = (f_k x l(q, x)) / M.
        add_world_map_transpose(
            context, translation_twist(f.torque.cross(K.force) * inverse), q_bar);
        add_world_momentum_cotangent(
            context, w, translation_twist(f.torque.cross(F.force) * inverse), q_bar, w_bar);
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
                const auto inertia = context.inertia(body);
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
        const auto rate_twist = translation_twist(rate.cross(f.torque));
        add_world_map_transpose(context, rate_twist, y);
        add_world_rate_transpose(context, dq, rate_twist, dy);
        add_world_map_transpose(
            context, translation_twist(rate_tangent.cross(f.torque) + rate.cross(df.torque)), dy);
    }

    // The time variation of the momentum: RNEA's forces without gravity, summed at the root. The
    // center's own motion does not enter, since dc x l = 0 for l = M dc.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> world_momentum_rate(Context& context)
    {
        forward_velocities(context);
        forward_accelerations(context);
        initialize_rnea_forces(context);
        for (int body = context.body_count() - 1; body >= 1; --body) {
            context.force(context.parent(body))
                += context.xup(body).apply_force_to_parent(context.force(body));
        }
        return context.xup(0).apply_force_to_parent(context.force(0));
    }

    // The tangent of world_momentum_rate along the context's (dq, dv, da).
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> world_momentum_rate_tangent(
        Context& context)
    {
        forward_velocities_jvp(context);
        forward_accelerations_jvp(context);
        initialize_rnea_forces_jvp(context);
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& X = context.xup(body);
            context.tangent_force(context.parent(body))
                += X.apply_force_to_parent(context.tangent_force(body)
                    + cross_force(context.joint_motion_tangent(body), context.force(body)));
        }
        return context.xup(0).apply_force_to_parent(context.tangent_force(0));
    }

    // h and dh/dt from the context's v_input and a_input.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation(
        Context& context, typename Context::scalar_type* h, typename Context::scalar_type* dh)
    {
        const auto center = composite_center(context, nullptr);
        store_wrench(
            context, h, wrench_at_center(world_momentum(context, context.v_input), center.com));
        store_wrench(context, dh, wrench_at_center(world_momentum_rate(context), center.com));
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
        add_world_map_transpose(
            context, translation_twist(f.torque.cross(rate.force) * inverse), context.q_bar_output);
    }

    // The time derivative of an inertia in world axes, written in a body's frame, is symmetric with
    // no mass term: [[dI, [dh]x], [-[dh]x, 0]] for dh the rate of the first moment and dI that of
    // the inertia about the origin. So nine numbers hold it, in `center` and `inertia_com`. For a
    // body of mass m, first moment h and inertia I about its origin, moving with (w, u),
    //
    //   dh = w x h + m u,   dI = [w]x I - I [w]x + 2 (h . u) 1 - h u^T - u h^T
    template <class T>
    ARTICULUS_HD SpatialInertia<T> inertia_rate_of_body(
        const SpatialInertia<T>& inertia, const SpatialMotion<T>& motion)
    {
        const Vec3<T> h = inertia.center * inertia.mass;
        const Mat3<T> origin = inertia.inertia_origin();
        const Mat3<T> skew = Mat3<T>::skew(motion.angular);
        const Mat3<T> left = skew * origin;
        const Mat3<T> right = origin * skew;
        const T twice = h.dot(motion.linear) + h.dot(motion.linear);
        SpatialInertia<T> rate;
        rate.center = motion.angular.cross(h) + motion.linear * inertia.mass;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                T entry = left(row, column) - right(row, column) - h[row] * motion.linear[column]
                    - motion.linear[row] * h[column];
                if (row == column) {
                    entry = entry + twice;
                }
                rate.inertia_com(row, column) = entry;
            }
        }
        return rate;
    }

    template <class T>
    ARTICULUS_HD SpatialForce<T> inertia_rate_mul(
        const SpatialInertia<T>& rate, const SpatialMotion<T>& motion)
    {
        return { rate.inertia_com * motion.angular + rate.center.cross(motion.linear),
            motion.angular.cross(rate.center) };
    }

    // parent += X^T rate X: dh' = E^T dh, dI' = E^T dI E + 2 (dh' . r) 1 - r dh'^T - dh' r^T.
    template <class T>
    ARTICULUS_HD void add_inertia_rate_to_parent(
        SpatialInertia<T>& parent, const SpatialInertia<T>& rate, const SpatialTransform<T>& X)
    {
        const Mat3<T> Et = X.E.transpose();
        const Vec3<T> h = Et * rate.center;
        const Mat3<T> rotated = (Et * rate.inertia_com) * X.E;
        const T twice = h.dot(X.r) + h.dot(X.r);
        parent.center += h;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                T entry = rotated(row, column) - X.r[row] * h[column] - h[row] * X.r[column];
                if (row == column) {
                    entry = entry + twice;
                }
                parent.inertia_com(row, column) = parent.inertia_com(row, column) + entry;
            }
        }
    }

    // A 6 x nv or 6 x 6 frame array's row count of a robot-major output.
    template <class Context> ARTICULUS_HD void set_frame_array_size(Context& context, int count)
    {
        if (context.frame_major_count > 0) {
            context.frame_major_count = count;
        }
    }

    // A_G, and with `rate_output` dA_G(q, v), one column per coordinate as
    // array[column * 6 + component], from the local composite Ic_b and its rate dIc_b:
    //
    //   column k = X_b^T (Ic_b S_k),  rate k = X_b^T (dIc_b S_k + Ic_b (v_b x S_k))
    //
    // shifted to the center of mass, as is `inertia_output`, array[row * 6 + column], the 6 x 6
    // inertia there. The composite is in articulated_inertia(), its rate in
    // crba_composite_inertia(), and minv_world_transform() is the world-to-body transform. Outputs
    // must start at zero.
    template <class Context>
    ARTICULUS_HD void centroidal_map_columns(Context& context,
        const typename Context::scalar_type* v, typename Context::scalar_type* map_output,
        typename Context::scalar_type* rate_output, typename Context::scalar_type* inertia_output)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, v);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.velocity(parent))
                               : SpatialMotion<value_type> { })
                + input_motion(context, body, v);
            context.minv_world_transform(body) = parent < 0
                ? context.xup(body)
                : SpatialTransform<value_type>::compose(
                      context.xup(body), context.minv_world_transform(parent));
            context.set_articulated_inertia(
                body, body >= 1 ? context.inertia_matrix(body) : SpatialMatrix6<value_type> { });
            if (rate_output != nullptr) {
                context.set_crba_composite_inertia(body,
                    body >= 1 ? inertia_rate_of_body(context.inertia(body), context.velocity(body))
                              : SpatialInertia<value_type> { });
            }
        }
        set_frame_array_size(context, context.velocity_dimension());
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& composite = context.articulated_inertia(body);
            const auto& world = context.minv_world_transform(body);
            const value_type weight = context.jacobian_weight(body);
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto S = context.joint_subspace(body, column);
                const int coordinate = context.jacobian_coordinate(body, column);
                const auto wrench = world.apply_force_to_parent(composite.mul(S));
                if (map_output != nullptr) {
                    context.add_frame_motion(map_output, coordinate,
                        as_motion(wrench_at_center(wrench, center.com)) * weight);
                }
                if (rate_output != nullptr) {
                    const auto local = composite.mul(cross_motion(context.velocity(body), S))
                        + inertia_rate_mul(context.crba_composite_inertia(body), S);
                    const auto rate = world.apply_force_to_parent(local);
                    context.add_frame_motion(rate_output, coordinate,
                        SpatialMotion<value_type> { rate.torque - center.com.cross(rate.force)
                                - center.rate.cross(wrench.force),
                            rate.force }
                            * weight);
                }
            }
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.articulated_inertia(parent) += composite.transform_symmetric_to_parent(X);
            if (rate_output != nullptr) {
                add_inertia_rate_to_parent(context.crba_composite_inertia(parent),
                    context.crba_composite_inertia(body), X);
            }
        }
        if (inertia_output != nullptr) {
            set_frame_array_size(context, 6);
            const auto composite
                = context.articulated_inertia(0).transform_symmetric_to_parent(context.xup(0));
            const auto& c = center.com;
            const value_type squared = c.dot(c);
            for (int row = 0; row < 6; ++row) {
                SpatialMotion<value_type> entries { };
                if (row < 3) {
                    for (int column = 0; column < 3; ++column) {
                        entries.angular[column] = composite(row, column)
                            + center.mass * c[row] * c[column]
                            - (row == column ? center.mass * squared : value_type { });
                    }
                } else {
                    entries.linear[row - 3] = center.mass;
                }
                context.store_frame_motion(inertia_output, row, entries);
            }
        }
    }

    // The dense derivatives of h and dh/dt, each array[column * 6 + component]: d h / d q and
    // d(dh/dt) / d(q, v, a), in one forward and one backward pass. A coordinate k of body b moves
    // only the subtree of b, rigidly along S_k, so with the subtree sums in b's frame of the
    // inertia Ic, its rate dIc, the momentum P and the gravity-free RNEA force F, u = X_b v_p and
    // a' = X_b a_p, the root sums change by X_b^T of
    //
    //   dP/dq_k = S_k x* P + Ic dv,                      dv = -S_k x u
    //   dF/dq_k = S_k x* F + Ic c0 + dIc dv + dv x* P,   c0 = -S_k x a' - dv x u
    //   dF/dv_k = dIc S_k + S_k x* P + Ic ((u + v_b) x S_k),   dF/da_k = Ic S_k
    //
    // the composite form of the world-frame terms in core/rnea_derivatives.hpp, where
    // Cc x = dIc x + x x* P. Shifting to the center moves it by dc = (X_b^T Ic S_k).linear / M in
    // q; dc x dl/dt does not enter, since dc/dt x l = 0 everywhere. Scratch: velocity(),
    // acceleration(), c(), force() = F, articulated_bias() = P, articulated_inertia() = Ic,
    // crba_composite_inertia() = dIc, minv_world_transform().
    template <class Context>
    ARTICULUS_HD void centroidal_dynamics_derivatives(Context& context,
        const typename Context::scalar_type* v, const typename Context::scalar_type* a,
        typename Context::scalar_type* dh_dq, typename Context::scalar_type* dhdot_dq,
        typename Context::scalar_type* dhdot_dv, typename Context::scalar_type* dhdot_da)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, v);
        context.v_input = v;
        context.a_input = a;
        forward_velocities(context);
        forward_accelerations(context);
        initialize_rnea_forces(context);
        SpatialForce<value_type> rate { };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.minv_world_transform(body) = parent < 0
                ? context.xup(body)
                : SpatialTransform<value_type>::compose(
                      context.xup(body), context.minv_world_transform(parent));
            rate += context.minv_world_transform(body).apply_force_to_parent(context.force(body));
            const bool massive = body >= 1;
            context.articulated_bias(body) = massive
                ? context.inertia(body).mul(context.velocity(body))
                : SpatialForce<value_type> { };
            context.set_articulated_inertia(
                body, massive ? context.inertia_matrix(body) : SpatialMatrix6<value_type> { });
            context.set_crba_composite_inertia(body,
                massive ? inertia_rate_of_body(context.inertia(body), context.velocity(body))
                        : SpatialInertia<value_type> { });
        }
        const int nv = context.velocity_dimension();
        set_frame_array_size(context, nv);
        for (int k = 0; k < nv; ++k) {
            context.store_frame_motion(dh_dq, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_dq, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_dv, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_da, k, SpatialMotion<value_type> { });
        }
        const value_type inverse_mass = value_type(typename Context::scalar_type(1)) / center.mass;
        const Vec3<value_type> momentum = center.rate * center.mass;
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto& world = context.minv_world_transform(body);
            const auto& composite = context.articulated_inertia(body);
            const auto& composite_rate = context.crba_composite_inertia(body);
            const auto& P = context.articulated_bias(body);
            const auto& F = context.force(body);
            const auto& velocity = context.velocity(body);
            const auto u = X.apply_motion(context.velocity(parent));
            const auto transported = X.apply_motion(context.acceleration(parent));
            const value_type weight = context.jacobian_weight(body);
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto S = context.joint_subspace(body, column);
                const int coordinate = context.jacobian_coordinate(body, column);
                const auto dv = -cross_motion(S, u);
                const auto c0 = -cross_motion(S, transported) - cross_motion(dv, u);
                const auto map = world.apply_force_to_parent(composite.mul(S));
                const auto dc = map.force * inverse_mass;
                const auto dP = world.apply_force_to_parent(cross_force(S, P) + composite.mul(dv));
                const auto dF_dq = world.apply_force_to_parent(cross_force(S, F) + composite.mul(c0)
                    + inertia_rate_mul(composite_rate, dv) + cross_force(dv, P));
                const auto dF_dv = world.apply_force_to_parent(inertia_rate_mul(composite_rate, S)
                    + cross_force(S, P) + composite.mul(cross_motion(u + velocity, S)));
                context.add_frame_motion(dh_dq, coordinate,
                    SpatialMotion<value_type> {
                        dP.torque - dc.cross(momentum) - center.com.cross(dP.force), dP.force }
                        * weight);
                context.add_frame_motion(dhdot_dq, coordinate,
                    SpatialMotion<value_type> {
                        dF_dq.torque - dc.cross(rate.force) - center.com.cross(dF_dq.force),
                        dF_dq.force }
                        * weight);
                context.add_frame_motion(
                    dhdot_dv, coordinate, as_motion(wrench_at_center(dF_dv, center.com)) * weight);
                context.add_frame_motion(
                    dhdot_da, coordinate, as_motion(wrench_at_center(map, center.com)) * weight);
            }
            context.articulated_inertia(parent) += composite.transform_symmetric_to_parent(X);
            add_inertia_rate_to_parent(context.crba_composite_inertia(parent), composite_rate, X);
            context.force(parent) += X.apply_force_to_parent(F);
            context.articulated_bias(parent) += X.apply_force_to_parent(P);
        }
    }

} // namespace articulus::detail::algorithm_core
