#pragma once

#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>

// The Coriolis matrix and its products without forming it.
//
// With M = sum_i J_i^T I_i J_i (world frame), dI_i/dt = v_i x* I_i - I_i v_i x, and each column of
// J_i moving as d s_k/dt = v_b(k) x s_k, define for each body
//
//   B(v, I) y = 1/2 (v x* (I y) - I (v x y) + y x* (I v))
//
// so that B + B^T = dI/dt and B(v, I) v = v x* (I v). Then
//
//   C(q, v) = sum_i J_i^T (B_i J_i + I_i dJ_i/dt)
//
// gives dM/dt - 2C skew-symmetric and C(q, v) v the Coriolis term of RNEA. Armature is constant,
// so it does not enter, and damping and friction are not velocity products, so neither do they.
//
// C x is then RNEA with two velocity fields, y_i = J_i x for the inertial terms and the bias of
// the joint rates x moved by the velocity of v:
//
//   v_i = X_i v_p + S_i v_i,   y_i = X_i y_p + S_i x_i,   a_i = X_i a_p + v_i x (S_i x_i)
//   F_i = I_i a_i + B(v_i, I_i) y_i + sum_c X_c^T F_c,    (C x)_k = S_k . F_b(k)
//
// and C^T x collects the coefficient of each y_l in x . C y, for y_i = J_i x:
//
//   R_i = B^T(v_i, I_i) y_i + sum_c X_c^T R_c,   Q_i = I_i y_i + sum_c X_c^T Q_c
//   (C^T x)_l = S_l . (R_b(l) - v_b(l) x* Q_b(l))
//
// Everything is one forward and one backward pass, and bilinear in (v, x). Their tangents follow
// the rules of core/rnea_jvp.hpp, d(X m) = X dm - s x (X m) and d(X^T f) = X^T (df + s x* f), and
// the adjoint of C x reverses its passes as core/rnea_vjp.hpp does. The adjoint of C^T x needs no
// recursion of its own: ybar . C^T x = x . C ybar.
namespace articulus::detail::algorithm_core
{

    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> half_force(
        const SpatialForce<typename Context::value_type>& force)
    {
        using value_type = typename Context::value_type;
        const value_type half { typename Context::scalar_type(0.5) };
        return { force.torque * half, force.force * half };
    }

    // B(v, I) y.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> coriolis_body_product(
        const SpatialInertia<typename Context::value_type>& inertia,
        const SpatialMotion<typename Context::value_type>& v,
        const SpatialMotion<typename Context::value_type>& y)
    {
        return half_force<Context>(
            force_difference(cross_force(v, inertia.mul(y)), inertia.mul(cross_motion(v, y)))
            + cross_force(y, inertia.mul(v)));
    }

    // B^T(v, I) z = 1/2 (v x* (I z) - I (v x z) - z x* (I v)).
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> coriolis_body_transpose_product(
        const SpatialInertia<typename Context::value_type>& inertia,
        const SpatialMotion<typename Context::value_type>& v,
        const SpatialMotion<typename Context::value_type>& z)
    {
        return half_force<Context>(force_difference(
            force_difference(cross_force(v, inertia.mul(z)), inertia.mul(cross_motion(v, z))),
            cross_force(z, inertia.mul(v))));
    }

    // Gradient in v of mu . B(v, I) y.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> coriolis_body_velocity_cotangent(
        const SpatialInertia<typename Context::value_type>& inertia,
        const SpatialMotion<typename Context::value_type>& mu,
        const SpatialMotion<typename Context::value_type>& y)
    {
        return force_negated(half_force<Context>(cross_force(mu, inertia.mul(y))
            + cross_force(y, inertia.mul(mu)) + inertia.mul(cross_motion(y, mu))));
    }

    // The forward passes of C x: velocity() = v_i, c() = y_i, acceleration() = a_i, force() = F_i
    // before the backward pass. Bodies with no parent are at rest.
    template <class Context>
    ARTICULUS_HD void coriolis_forward(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* x)
    {
        using motion = SpatialMotion<typename Context::value_type>;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto joint_v = input_motion(context, body, v);
            const auto joint_x = input_motion(context, body, x);
            const auto& X = context.xup(body);
            context.velocity(body)
                = (parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { }) + joint_v;
            context.c(body)
                = (parent >= 0 ? X.apply_motion(context.c(parent)) : motion { }) + joint_x;
            context.acceleration(body)
                = (parent >= 0 ? X.apply_motion(context.acceleration(parent)) : motion { })
                + cross_motion(context.velocity(body), joint_x);
            const auto inertia = context.inertia(body);
            context.force(body) = inertia.mul(context.acceleration(body))
                + coriolis_body_product<Context>(inertia, context.velocity(body), context.c(body));
        }
    }

    // y += C(q, v) x.
    template <class Context>
    ARTICULUS_HD void coriolis_matvec(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* x, typename Context::scalar_type* y)
    {
        coriolis_forward(context, v, x);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            add_column_products(context, body, context.force(body), y);
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
    }

    // y += C(q, v)^T x. velocity() = v_i, c() = y_i, force() = Q_i, articulated_bias() = R_i.
    template <class Context>
    ARTICULUS_HD void coriolis_transpose_matvec(Context& context,
        const typename Context::scalar_type* v, const typename Context::scalar_type* x,
        typename Context::scalar_type* y)
    {
        using motion = SpatialMotion<typename Context::value_type>;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            context.velocity(body)
                = (parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { })
                + input_motion(context, body, v);
            context.c(body) = (parent >= 0 ? X.apply_motion(context.c(parent)) : motion { })
                + input_motion(context, body, x);
            const auto inertia = context.inertia(body);
            context.force(body) = inertia.mul(context.c(body));
            context.articulated_bias(body) = coriolis_body_transpose_product<Context>(
                inertia, context.velocity(body), context.c(body));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            add_column_products(context, body,
                force_difference(context.articulated_bias(body),
                    cross_force(context.velocity(body), context.force(body))),
                y);
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                context.force(parent) += X.apply_force_to_parent(context.force(body));
                context.articulated_bias(parent)
                    += X.apply_force_to_parent(context.articulated_bias(body));
            }
        }
    }

    // y += C x and dy += the tangent along (dq, dv, dx). Tangents of v_i, y_i, a_i and F_i in
    // tangent_velocity(), articulated_bias(), tangent_acceleration() and tangent_force().
    template <class Context>
    ARTICULUS_HD void coriolis_matvec_jvp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* x, const typename Context::scalar_type* dq,
        const typename Context::scalar_type* dv, const typename Context::scalar_type* dx,
        typename Context::scalar_type* y, typename Context::scalar_type* dy)
    {
        using motion = SpatialMotion<typename Context::value_type>;
        coriolis_forward(context, v, x);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto s = input_motion(context, body, dq);
            const auto joint_v = input_motion(context, body, v);
            const auto joint_x = input_motion(context, body, x);
            const auto joint_dx = input_motion(context, body, dx);
            const auto& velocity = context.velocity(body);
            motion tangent_v
                = input_motion(context, body, dv) - cross_motion(s, velocity - joint_v);
            motion tangent_y = joint_dx - cross_motion(s, context.c(body) - joint_x);
            motion tangent_a
                = -cross_motion(s, context.acceleration(body) - cross_motion(velocity, joint_x));
            if (parent >= 0) {
                tangent_v += X.apply_motion(context.tangent_velocity(parent));
                tangent_y += X.apply_motion(as_motion(context.articulated_bias(parent)));
                tangent_a += X.apply_motion(context.tangent_acceleration(parent));
            }
            tangent_a += cross_motion(tangent_v, joint_x) + cross_motion(velocity, joint_dx);
            context.tangent_velocity(body) = tangent_v;
            context.articulated_bias(body) = as_force(tangent_y);
            context.tangent_acceleration(body) = tangent_a;
            const auto inertia = context.inertia(body);
            context.tangent_force(body) = inertia.mul(tangent_a)
                + coriolis_body_product<Context>(inertia, tangent_v, context.c(body))
                + coriolis_body_product<Context>(inertia, velocity, tangent_y);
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
            const auto inertia = context.inertia(body);
            context.force(body) = inertia.mul(field);
            context.tangent_force(body) = inertia.mul(tangent_y);
            context.articulated_bias(body)
                = coriolis_body_transpose_product<Context>(inertia, velocity, field);
            context.acceleration(body)
                = as_motion(coriolis_body_transpose_product<Context>(inertia, tangent_v, field)
                    + coriolis_body_transpose_product<Context>(inertia, velocity, tangent_y));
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
            const auto inertia = context.inertia(body);
            context.acceleration_cotangent(body) = inertia.mul(cotangent);
            context.velocity_cotangent(body)
                = coriolis_body_velocity_cotangent<Context>(inertia, cotangent, context.c(body));
            context.articulated_bias(body) = coriolis_body_transpose_product<Context>(
                inertia, context.velocity(body), cotangent);
        }
        // The three forward recursions, from the leaves.
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int parent = context.parent(body);
            const auto joint_x = input_motion(context, body, x);
            const auto& velocity = context.velocity(body);
            const auto& abar = context.acceleration_cotangent(body);
            add_column_products(context, body, force_negated(cross_force(velocity, abar)), x_bar);
            context.velocity_cotangent(body) += cross_force(joint_x, abar);
            add_column_products(context, body, context.velocity_cotangent(body), v_bar);
            add_column_products(context, body, context.articulated_bias(body), x_bar);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                add_transport_cotangent(context, body,
                    context.acceleration(body) - cross_motion(velocity, joint_x), abar, q_bar);
                add_transport_cotangent(context, body, velocity - input_motion(context, body, v),
                    context.velocity_cotangent(body), q_bar);
                add_transport_cotangent(context, body, context.c(body) - joint_x,
                    context.articulated_bias(body), q_bar);
                context.acceleration_cotangent(parent) += X.apply_force_to_parent(abar);
                context.velocity_cotangent(parent)
                    += X.apply_force_to_parent(context.velocity_cotangent(body));
                context.articulated_bias(parent)
                    += X.apply_force_to_parent(context.articulated_bias(body));
            }
        }
    }

    // B(v, I)^T, row j holding column j of B, the layout coriolis_matrix keeps in coriolis6().
    template <class T>
    ARTICULUS_HD SpatialMatrix6<T> coriolis_body_matrix_transposed(
        const SpatialMotion<T>& v, const SpatialMatrix6<T>& inertia)
    {
        const T half { T(0.5) };
        const SpatialForce<T> momentum = inertia.mul(v);
        SpatialMatrix6<T> result;
        for (int j = 0; j < 6; ++j) {
            const auto basis = unit_motion<T>(j);
            const SpatialForce<T> column = force_difference(cross_force(v, inertia.mul(basis)),
                                               inertia.mul(cross_motion(v, basis)))
                + cross_force(basis, momentum);
            for (int row = 0; row < 3; ++row) {
                result(j, row) = column.torque[row] * half;
                result(j, row + 3) = column.force[row] * half;
            }
        }
        return result;
    }

    // The world velocity of every moving body, its inertia I, B(v, I)^T and ds_k, into world_v(),
    // inertia6(), coriolis6() and coord_dv(). Requires compute_world_frame().
    template <class Context>
    ARTICULUS_HD void dense_world_forward(
        Context& context, const typename Context::scalar_type* v, bool coriolis)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            if (!body_moves(context, body)) {
                continue;
            }
            const int parent = context.parent(body);
            const SpatialMotion<value_type> velocity
                = (body_moves(context, parent) ? context.world_v(parent)
                                               : SpatialMotion<value_type> { })
                + world_joint_motion(context, body, v);
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            context.world_v(body) = velocity;
            const SpatialMatrix6<value_type> inertia
                = context.inertia_matrix(body).transform_symmetric_to_parent(
                    context.minv_world_transform(body));
            context.inertia6(body) = inertia;
            if (coriolis) {
                context.coriolis6(body) = coriolis_body_matrix_transposed(velocity, inertia);
            }
            for (int column = 0; column < dimension; ++column) {
                context.coord_dv(vi + column)
                    = cross_motion(velocity, context.world_subspace(vi + column));
            }
        }
    }

    // The dense matrix, from world-frame composites Ic_j and Bc_j: for coordinates j at or above k,
    //
    //   C_jk = s_j . (Ic_b(k) ds_k + Bc_b(k) s_k),    C_kj = s_k . (Ic_b(k) ds_j + Bc_b(k) s_j)
    //
    // with ds_k = v_b(k) x s_k. Written through store_dtau_dq_entry, which maps the tree layout of
    // a mimic model onto its independent coordinates, into an output that starts at zero. Uses the
    // scratch of rnea_derivatives, with coriolis6() holding the transpose of Bc so that mul()
    // applies Bc^T.
    template <class Context> ARTICULUS_HD void coriolis_matrix(Context& context)
    {
        using value_type = typename Context::value_type;
        compute_world_frame(context);
        dense_world_forward(context, context.v_input, true);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int begin = context.ancestor_column_begin(body);
            const int end = context.ancestor_column_end(body);
            if (begin == end) {
                continue;
            }
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            const int parent = context.parent(body);
            const SpatialMatrix6<value_type>& inertia = context.inertia6(body);
            const SpatialMatrix6<value_type>& B_transposed = context.coriolis6(body);
            // Own columns are last in the list.
            const int above_end = end - dimension;
            for (int column = 0; column < dimension; ++column) {
                const int k = vi + column;
                const auto s_k = context.world_subspace(k);
                const SpatialForce<value_type> F_k
                    = inertia.mul(context.coord_dv(k)) + B_transposed.transpose_mul(s_k);
                const SpatialForce<value_type> G_k = inertia.mul(s_k);
                const SpatialForce<value_type> H_k = B_transposed.mul(s_k);
                for (int index = begin; index < end; ++index) {
                    const int j = context.ancestor_column(index);
                    const auto s_j = context.world_subspace(j);
                    context.store_dtau_dq_entry(j, k, motion_force_dot(s_j, F_k));
                }
                for (int index = begin; index < above_end; ++index) {
                    const int j = context.ancestor_column(index);
                    context.store_dtau_dq_entry(k, j,
                        motion_force_dot(context.coord_dv(j), G_k)
                            + motion_force_dot(context.world_subspace(j), H_k));
                }
            }
            if (parent >= 0
                && context.ancestor_column_begin(parent) != context.ancestor_column_end(parent)) {
                context.inertia6(parent) += inertia;
                context.coriolis6(parent) += B_transposed;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
