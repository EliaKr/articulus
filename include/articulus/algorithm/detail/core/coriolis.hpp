#pragma once

#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>
#include <articulus/spatial/inertia.hpp>
#include <articulus/spatial/matrix6.hpp>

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
            const auto& inertia = context.inertia(body);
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
            const auto& inertia = context.inertia(body);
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

    // B(v, I)^T, row j holding column j of B, the layout coriolis_matrix keeps in coriolis6().
    template <class T>
    ARTICULUS_HD SpatialMatrix6<T> coriolis_body_matrix_transposed(
        const SpatialMotion<T>& v, const SpatialMatrix6<T>& inertia)
    {
        const T half { T(0.5) };
        const SpatialForce<T> momentum = inertia.mul(v);
        SpatialMatrix6<T> result;
        for (int j = 0; j < 6; ++j) {
            const SpatialForce<T> col { { inertia(0, j), inertia(1, j), inertia(2, j) },
                { inertia(3, j), inertia(4, j), inertia(5, j) } };
            const auto basis = unit_motion<T>(j);
            const SpatialForce<T> column
                = force_difference(cross_force(v, col), inertia.mul(cross_motion(v, basis)))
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
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void dense_world_forward(Context& context, const typename Context::scalar_type* v,
        bool coriolis, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        if constexpr (Exec::is_serial) {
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
        } else {
            exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                if (!body_moves(context, body)) {
                    return;
                }
                const int parent = context.parent(body);
                context.world_v(body)
                    = (body_moves(context, parent) ? context.world_v(parent)
                                                   : SpatialMotion<value_type> { })
                    + world_joint_motion(context, body, v);
            });
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                if (!body_moves(context, body)) {
                    return;
                }
                const SpatialMotion<value_type> velocity = context.world_v(body);
                const SpatialMatrix6<value_type> inertia
                    = context.inertia_matrix(body).transform_symmetric_to_parent(
                        context.minv_world_transform(body));
                context.inertia6(body) = inertia;
                if (coriolis) {
                    context.coriolis6(body) = coriolis_body_matrix_transposed(velocity, inertia);
                }
                const int dimension = context.joint_dimension(body);
                const int vi = context.velocity_index(body);
                for (int column = 0; column < dimension; ++column) {
                    context.coord_dv(vi + column)
                        = cross_motion(velocity, context.world_subspace(vi + column));
                }
            });
            exec.sync();
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void coriolis_matrix_write_body(Context& context, int body)
    {
        using value_type = typename Context::value_type;
        const int begin = context.ancestor_column_begin(body);
        const int end = context.ancestor_column_end(body);
        if (begin == end) {
            return;
        }
        const int dimension = context.joint_dimension(body);
        const int vi = context.velocity_index(body);
        const SpatialMatrix6<value_type>& inertia = context.inertia6(body);
        const SpatialMatrix6<value_type>& B_transposed = context.coriolis6(body);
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
    }

    // The dense matrix, from world-frame composites Ic_j and Bc_j: for coordinates j at or above k,
    //
    //   C_jk = s_j . (Ic_b(k) ds_k + Bc_b(k) s_k),    C_kj = s_k . (Ic_b(k) ds_j + Bc_b(k) s_j)
    //
    // with ds_k = v_b(k) x s_k. Written through store_dtau_dq_entry, which maps the tree layout of
    // a mimic model onto its independent coordinates, into an output that starts at zero. Uses the
    // scratch of rnea_derivatives, with coriolis6() holding the transpose of Bc so that mul()
    // applies Bc^T.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void coriolis_matrix(Context& context, const Exec& exec = { })
    {
        compute_world_frame(context, exec);
        dense_world_forward(context, context.v_input, true, exec);
        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                coriolis_matrix_write_body(context, body);
                const int parent = context.parent(body);
                if (parent >= 0
                    && context.ancestor_column_begin(body) != context.ancestor_column_end(body)
                    && context.ancestor_column_begin(parent)
                        != context.ancestor_column_end(parent)) {
                    context.inertia6(parent) += context.inertia6(body);
                    context.coriolis6(parent) += context.coriolis6(body);
                }
            }
        } else {
            exec.dag_bwd_colored(
                context, [](int) { },
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    const int parent = context.parent(body);
                    if (parent >= 0
                        && context.ancestor_column_begin(body) != context.ancestor_column_end(body)
                        && context.ancestor_column_begin(parent)
                            != context.ancestor_column_end(parent)) {
                        context.inertia6(parent) += context.inertia6(body);
                        context.coriolis6(parent) += context.coriolis6(body);
                    }
                });
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                coriolis_matrix_write_body(context, body);
            });
            exec.sync();
        }
    }

} // namespace articulus::detail::algorithm_core
