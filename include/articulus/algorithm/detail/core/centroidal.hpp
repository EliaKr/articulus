#pragma once

#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>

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
        if (context.body_count() == 0) {
            return { value_type { }, Vec3<value_type> { }, Vec3<value_type> { } };
        }
        if (direction != nullptr) {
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
                const auto& inertia = context.inertia(body);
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
                context.acceleration(parent).linear.x
                    = context.acceleration(parent).linear.x + mass;
                context.force(parent).torque += pose.rotation.act(context.force(body).torque);
                context.force(parent).force
                    += pose.rotation.act(context.force(body).force) + pose.translation * mass;
            }
            const auto root = context.xup(0).to_pose();
            const value_type mass = context.acceleration(0).linear.x;
            const value_type inverse
                = safe_inverse_mass<value_type, typename Context::scalar_type>(mass);
            return { mass, root.rotation.act(context.force(0).force) * inverse + root.translation,
                root.rotation.act(context.force(0).torque) * inverse };
        }
        context.force(0).force = Vec3<value_type> { };
        context.acceleration(0).linear.x = value_type { };
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const auto& inertia = context.inertia(body);
            context.force(body).force = inertia.center * inertia.mass;
            context.acceleration(body).linear.x = inertia.mass;
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto pose = context.xup(body).to_pose();
            const value_type mass = context.acceleration(body).linear.x;
            context.acceleration(parent).linear.x = context.acceleration(parent).linear.x + mass;
            context.force(parent).force
                += pose.rotation.act(context.force(body).force) + pose.translation * mass;
        }
        const auto root = context.xup(0).to_pose();
        const value_type mass = context.acceleration(0).linear.x;
        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(mass);
        return { mass, root.rotation.act(context.force(0).force) * inverse + root.translation,
            Vec3<value_type> { } };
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
        if (context.body_count() == 0) {
            return SpatialForce<value_type> { };
        }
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

    // output += A_W^T (0, linear), specialized for a pure translation twist (J_com^T * linear):
    // angular part of the transported twist stays zero, so each body only rotates `linear` and
    // scales by mass / crosses with its center of mass. Scratch: acceleration().linear and force().
    template <class Context>
    ARTICULUS_HD void add_world_translation_transpose(Context& context,
        const Vec3<typename Context::value_type>& linear, typename Context::scalar_type* output)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const Vec3<value_type> g = context.xup(body).E
                * (parent >= 0 ? context.acceleration(parent).linear : linear);
            context.acceleration(body).linear = g;
            if (body >= 1) {
                const auto& inertia = context.inertia(body);
                const Vec3<value_type> force = g * inertia.mass;
                context.force(body)
                    = SpatialForce<value_type> { inertia.center.cross(force), force };
            } else {
                context.force(0) = SpatialForce<value_type> { };
            }
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            add_column_products(context, body, context.force(body), output);
            context.force(context.parent(body))
                += context.xup(body).apply_force_to_parent(context.force(body));
        }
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
                const auto& inertia = context.inertia(body);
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
    // With ReturnWorldMomentum, also returns H(q, input) from the same sweep (using c() to sum
    // I_i V_i). velocity() = V_i, acceleration() = m_i, force() = P_i, articulated_bias() = G_i.
    template <bool ReturnWorldMomentum = false, class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> add_world_momentum_cotangent(
        Context& context, const typename Context::scalar_type* input,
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
                const auto& inertia = context.inertia(body);
                const auto& V_i = context.velocity(body);
                const auto& m_i = context.acceleration(body);
                const auto p = inertia.mul(m_i);
                const auto hv = inertia.mul(V_i);
                context.force(body) = p;
                context.articulated_bias(body)
                    = force_negated(cross_force(m_i, hv) + cross_force(V_i, p));
                if constexpr (ReturnWorldMomentum) {
                    context.c(body) = as_motion(hv);
                }
            } else {
                context.force(body) = SpatialForce<value_type> { };
                context.articulated_bias(body) = SpatialForce<value_type> { };
                if constexpr (ReturnWorldMomentum) {
                    context.c(body) = SpatialMotion<value_type> { };
                }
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
            if constexpr (ReturnWorldMomentum) {
                context.c(parent) = as_motion(as_force(context.c(parent))
                    + X.apply_force_to_parent(as_force(context.c(body))));
            }
        }
        if constexpr (ReturnWorldMomentum) {
            if (context.body_count() == 0) {
                return SpatialForce<value_type> { };
            }
            return context.xup(0).apply_force_to_parent(as_force(context.c(0)));
        } else {
            return SpatialForce<value_type> { };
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

    // y += A_G(q)^T f.
    template <class Context>
    ARTICULUS_HD void centroidal_map_transpose_matvec(Context& context,
        const typename Context::scalar_type* f_input, typename Context::scalar_type* y)
    {
        const auto center = composite_center(context, nullptr);
        add_world_map_transpose(
            context, twist_at_origin(context.load_frame_force(f_input, 0), center.com), y);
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

    // The time variation of the momentum: RNEA's forces without gravity, summed at the root. The
    // center's own motion does not enter, since dc x l = 0 for l = M dc.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> world_momentum_rate(Context& context)
    {
        if (context.body_count() == 0) {
            return SpatialForce<typename Context::value_type> { };
        }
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
        if (context.body_count() == 0) {
            return SpatialForce<typename Context::value_type> { };
        }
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

    // h (when not null) and dh/dt from the context's v_input and a_input.
    template <class Context>
    ARTICULUS_HD void centroidal_momentum_time_variation(
        Context& context, typename Context::scalar_type* h, typename Context::scalar_type* dh)
    {
        const auto center = composite_center(context, nullptr);
        if (h != nullptr) {
            store_wrench(
                context, h, wrench_at_center(world_momentum(context, context.v_input), center.com));
        }
        store_wrench(context, dh, wrench_at_center(world_momentum_rate(context), center.com));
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
    ARTICULUS_HD SpatialInertia<T> inertia_rate_of_body(
        const CompactInertia<T>& inertia, const SpatialMotion<T>& motion)
    {
        return inertia_rate_of_body(inertia.expand(), motion);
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
        if (context.frame_blocks > 0) {
            context.frame_blocks = count;
        }
    }

    // Center of mass expressed in the shifted world frame of minv_world_transform() (c - origin),
    // computed directly from the shifted transforms so large robot coordinates never cancel.
    template <class Context>
    ARTICULUS_HD Vec3<typename Context::value_type> shifted_center_of_mass(
        Context& context, const typename Context::value_type& total_mass)
    {
        using value_type = typename Context::value_type;
        Vec3<value_type> moment { };
        for (int body = 1; body < context.body_count(); ++body) {
            const auto& inertia = context.inertia(body);
            const auto& world = context.minv_world_transform(body);
            moment += (world.r + world.E.transpose() * inertia.center) * inertia.mass;
        }
        return moment * safe_inverse_mass<value_type, typename Context::scalar_type>(total_mass);
    }

    // A_G and I_G without rates, from composites in world axes at the shifted reference origin:
    // mass m, first moment h and inertia I_O about the reference origin, held in `mass`, `center`
    // and `inertia_com` of crba_composite_inertia(). A subtree's composite is then the plain sum
    // of its bodies', its wrench for a world column s = (w, u) is (I_O w + h x u, m u - h x w),
    // and the root's gives the center c = h / M; every column is shifted to it at the end.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void centroidal_map_world(Context& context,
        typename Context::scalar_type* map_output, typename Context::scalar_type* inertia_output,
        const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        const Vec3<value_type> origin = world_frame_origin(context);
        if constexpr (Exec::is_serial) {
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                if (parent < 0) {
                    const auto& root = context.xup(body);
                    context.minv_world_transform(body) = { root.E, root.r - origin };
                } else {
                    context.minv_world_transform(body) = SpatialTransform<value_type>::compose(
                        context.xup(body), context.minv_world_transform(parent));
                }
                SpatialInertia<value_type> world { };
                if (body >= 1) {
                    const auto inertia = context.inertia(body).transform_to_parent(
                        context.minv_world_transform(body));
                    world
                        = { inertia.mass, inertia.center * inertia.mass, inertia.inertia_origin() };
                }
                context.set_crba_composite_inertia(body, world);
            }
            for (int body = context.body_count() - 1; body >= 1; --body) {
                auto& parent = context.crba_composite_inertia(context.parent(body));
                const auto& composite = context.crba_composite_inertia(body);
                parent.mass = parent.mass + composite.mass;
                parent.center += composite.center;
                parent.inertia_com += composite.inertia_com;
            }
        } else {
            exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int parent = context.parent(body);
                if (parent < 0) {
                    const auto& root = context.xup(body);
                    context.minv_world_transform(body) = { root.E, root.r - origin };
                } else {
                    context.minv_world_transform(body) = SpatialTransform<value_type>::compose(
                        context.xup(body), context.minv_world_transform(parent));
                }
            });
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                SpatialInertia<value_type> world { };
                if (body >= 1) {
                    const auto inertia = context.inertia(body).transform_to_parent(
                        context.minv_world_transform(body));
                    world
                        = { inertia.mass, inertia.center * inertia.mass, inertia.inertia_origin() };
                }
                context.set_crba_composite_inertia(body, world);
            });
            exec.sync();
            exec.dag_bwd_colored(
                context, [](int) { },
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    if (body >= 1) {
                        auto& parent = context.crba_composite_inertia(context.parent(body));
                        const auto& composite = context.crba_composite_inertia(body);
                        parent.mass = parent.mass + composite.mass;
                        parent.center += composite.center;
                        parent.inertia_com += composite.inertia_com;
                    }
                });
        }
        const auto& total = context.crba_composite_inertia(0);
        const value_type mass = total.mass;
        const Vec3<value_type> c
            = total.center * safe_inverse_mass<value_type, typename Context::scalar_type>(mass);
        if (map_output != nullptr) {
            set_frame_array_size(context, context.velocity_dimension());
            exec.par_for(context.body_count() - 1, [&](int idx) ARTICULUS_HOST_LAMBDA_INLINE {
                const int body = idx + 1;
                const auto& composite = context.crba_composite_inertia(body);
                const auto& world = context.minv_world_transform(body);
                const value_type weight = context.jacobian_weight(body);
                const int dimension = context.vjp_dimension(body);
                for (int column = 0; column < dimension; ++column) {
                    const auto s
                        = world.apply_motion_to_parent(context.joint_subspace(body, column));
                    const Vec3<value_type> force
                        = s.linear * composite.mass - composite.center.cross(s.angular);
                    const Vec3<value_type> torque = composite.inertia_com * s.angular
                        + composite.center.cross(s.linear) - c.cross(force);
                    const auto entry = SpatialMotion<value_type> { torque, force } * weight;
                    if constexpr (Context::has_mimic) {
                        context.add_frame_motion(
                            map_output, context.jacobian_coordinate(body, column), entry);
                    } else {
                        context.store_frame_motion(
                            map_output, context.jacobian_coordinate(body, column), entry);
                    }
                }
            });
            exec.sync();
        }
        if (inertia_output != nullptr) {
            set_frame_array_size(context, 6);
            const value_type squared = mass * c.dot(c);
            exec.par_for(6, [&](int row) ARTICULUS_HOST_LAMBDA_INLINE {
                SpatialMotion<value_type> entries { };
                if (row < 3) {
                    for (int column = 0; column < 3; ++column) {
                        entries.angular[column] = total.inertia_com(row, column)
                            + mass * c[row] * c[column]
                            - (row == column ? squared : value_type { });
                    }
                } else {
                    entries.linear[row - 3] = mass;
                }
                context.store_frame_motion(inertia_output, row, entries);
            });
            exec.sync();
        }
    }

    // A_G, and with `rate_output` dA_G(q, v), one column per coordinate as
    // array[column * 6 + component], from the local composite Ic_b and its rate dIc_b:
    //
    //   column k = X_b^T (Ic_b S_k),  rate k = X_b^T (dIc_b S_k + Ic_b (v_b x S_k))
    //
    // shifted to the center of mass, as is `inertia_output`, array[row * 6 + column], the 6 x 6
    // inertia there, and `inertia_rate_output` its rate along v. Only the angular block of that
    // inertia moves: with I_O the composite's about the world origin, M its mass and c the center,
    //
    //   I_c = I_O + M c c^T - M |c|^2 1,   dI_c = dI_O - M (2 (c . dc) 1 - dc c^T - c dc^T).
    //
    // The composite is in articulated_inertia(), its rate in crba_composite_inertia(), and
    // minv_world_transform() is the world-to-body transform. Outputs must start at zero. Without
    // either rate this is centroidal_map_world.
    template <class Context>
    ARTICULUS_HD void centroidal_map_columns(Context& context,
        const typename Context::scalar_type* v, typename Context::scalar_type* map_output,
        typename Context::scalar_type* rate_output, typename Context::scalar_type* inertia_output,
        typename Context::scalar_type* inertia_rate_output = nullptr)
    {
        using value_type = typename Context::value_type;
        if (rate_output == nullptr && inertia_rate_output == nullptr) {
            centroidal_map_world(context, map_output, inertia_output);
            return;
        }
        const auto center = composite_center(context, v);
        const Vec3<value_type> origin = world_frame_origin(context);
        SpatialMatrix6<value_type> total_inertia { };
        SpatialInertia<value_type> total_rate { };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.velocity(parent))
                               : SpatialMotion<value_type> { })
                + input_motion(context, body, v);
            if (parent < 0) {
                const auto& root = context.xup(body);
                context.minv_world_transform(body) = { root.E, root.r - origin };
            } else {
                context.minv_world_transform(body) = SpatialTransform<value_type>::compose(
                    context.xup(body), context.minv_world_transform(parent));
            }
            const SpatialMatrix6<value_type> body_inertia
                = body >= 1 ? context.inertia_matrix(body) : SpatialMatrix6<value_type> { };
            const SpatialInertia<value_type> body_rate = body >= 1
                ? inertia_rate_of_body(context.inertia(body), context.velocity(body))
                : SpatialInertia<value_type> { };
            context.set_articulated_inertia(body, body_inertia);
            context.set_crba_composite_inertia(body, body_rate);
            if (body >= 1) {
                const auto& world = context.minv_world_transform(body);
                if (inertia_output != nullptr) {
                    total_inertia += body_inertia.transform_symmetric_to_parent(world);
                }
                if (inertia_rate_output != nullptr) {
                    add_inertia_rate_to_parent(total_rate, body_rate, world);
                }
            }
        }
        const Vec3<value_type> c = shifted_center_of_mass(context, center.mass);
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
                    const auto entry = as_motion(wrench_at_center(wrench, c)) * weight;
                    if constexpr (Context::has_mimic) {
                        context.add_frame_motion(map_output, coordinate, entry);
                    } else {
                        context.store_frame_motion(map_output, coordinate, entry);
                    }
                }
                if (rate_output != nullptr) {
                    const auto local = composite.mul(cross_motion(context.velocity(body), S))
                        + inertia_rate_mul(context.crba_composite_inertia(body), S);
                    const auto rate = world.apply_force_to_parent(local);
                    const auto entry = SpatialMotion<value_type> {
                        rate.torque - c.cross(rate.force) - center.rate.cross(wrench.force),
                        rate.force
                    } * weight;
                    if constexpr (Context::has_mimic) {
                        context.add_frame_motion(rate_output, coordinate, entry);
                    } else {
                        context.store_frame_motion(rate_output, coordinate, entry);
                    }
                }
            }
            const int parent = context.parent(body);
            if (parent >= 1) {
                const auto& X = context.xup(body);
                context.articulated_inertia(parent) += composite.transform_symmetric_to_parent(X);
                add_inertia_rate_to_parent(context.crba_composite_inertia(parent),
                    context.crba_composite_inertia(body), X);
            }
        }
        if (inertia_rate_output != nullptr) {
            set_frame_array_size(context, 6);
            const auto& dc = center.rate;
            const value_type twice = center.mass * (c.dot(dc) + c.dot(dc));
            for (int row = 0; row < 6; ++row) {
                SpatialMotion<value_type> entries { };
                if (row < 3) {
                    for (int column = 0; column < 3; ++column) {
                        entries.angular[column] = total_rate.inertia_com(row, column)
                            + center.mass * (dc[row] * c[column] + c[row] * dc[column])
                            - (row == column ? twice : value_type { });
                    }
                }
                context.store_frame_motion(inertia_rate_output, row, entries);
            }
        }
        if (inertia_output != nullptr) {
            set_frame_array_size(context, 6);
            const value_type squared = c.dot(c);
            for (int row = 0; row < 6; ++row) {
                SpatialMotion<value_type> entries { };
                if (row < 3) {
                    for (int column = 0; column < 3; ++column) {
                        entries.angular[column] = total_inertia(row, column)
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

} // namespace articulus::detail::algorithm_core
