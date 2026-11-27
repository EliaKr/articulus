#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/crba.hpp>

// Constraint-embedding ABA for mimic joints.
//
// A mimic joint m follows an independent leader joint s: q_m = kappa q_s + b,
// so a_m = kappa a_s. The leader's acceleration y = a_s is an *open variable*
// of the articulated-body recursion: it is not eliminated when the leader's
// body is reached but carried up the tree as extra columns of the elimination
// (a bordered Schur complement) until the lowest common ancestor of the
// leader and all its followers, where it is eliminated like one more joint
// coordinate. A leader body and each of its mimic bodies has no regular
// coordinate of its own; it contributes the column coeff * s_b for y.
//
// Notation at a body b, in b's frame, with A_lock = X A_parent + c the
// acceleration before b's own joint acts and y the open variables alive here:
//
//   force from parent   f = I^A A + p^A + Ub y            (I^A, p^A include children)
//   y equations             Ub^T A + Db y = e             (one row per open variable)
//
// Each visited body adds its own column, eliminates its regular coordinate
// (D q = u_j - U^T A_lock - (S^T Ub) y), eliminates the variables whose lca it
// is, and passes the rest (Ub, Db, e) to its parent. See docs/concepts/mimic.md.
namespace articulus::detail::algorithm_core
{

    // In-place lower Cholesky factorization of the leading n x n block of a
    // row-major matrix with leading dimension ld.
    template <class V, class Positive, class Root>
    ARTICULUS_HD bool cholesky_leading(V* a, int n, int ld, Positive&& positive, Root&& root_of)
    {
        for (int j = 0; j < n; ++j) {
            V diagonal = a[j * ld + j];
            for (int k = 0; k < j; ++k) {
                diagonal -= a[j * ld + k] * a[j * ld + k];
            }
            if (!positive(diagonal)) {
                return false;
            }
            const V root = root_of(diagonal);
            a[j * ld + j] = root;
            for (int i = j + 1; i < n; ++i) {
                V value = a[i * ld + j];
                for (int k = 0; k < j; ++k) {
                    value -= a[i * ld + k] * a[j * ld + k];
                }
                a[i * ld + j] = value / root;
            }
        }
        return true;
    }

    template <class V> ARTICULUS_HD void cholesky_leading_solve(const V* l, int n, int ld, V* b)
    {
        for (int i = 0; i < n; ++i) {
            V value = b[i];
            for (int k = 0; k < i; ++k) {
                value -= l[i * ld + k] * b[k];
            }
            b[i] = value / l[i * ld + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            V value = b[i];
            for (int k = i + 1; k < n; ++k) {
                value -= l[k * ld + i] * b[k];
            }
            b[i] = value / l[i * ld + i];
        }
    }

    template <class V> ARTICULUS_HD SpatialForce<V> force_from_components(const V* c)
    {
        SpatialForce<V> result;
        result.torque = { c[0], c[1], c[2] };
        result.force = { c[3], c[4], c[5] };
        return result;
    }

    template <class Context> ARTICULUS_HD void initialize_mimic_clusters(Context& context)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        const int slots = model.alive_offset[model.njoints];
        for (int i = 0; i < slots; ++i) {
            context.mimic_ub()[i] = SpatialForce<V> { };
            context.mimic_ustar()[i] = SpatialForce<V> { };
            context.mimic_eacc()[i] = V(0);
            context.mimic_estar()[i] = V(0);
        }
        const int squares = context.mimic_sq_offset()[model.njoints];
        for (int i = 0; i < squares; ++i) {
            context.mimic_dacc()[i] = V(0);
            context.mimic_dstar()[i] = V(0);
        }
    }

    // WithBias == false is the position-only variant used by Minv: no velocity or
    // force terms (bias, u, e) are touched.
    template <bool WithBias, class Context>
    ARTICULUS_HD bool backward_aba_clustered(Context& context)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        V* tmp = context.mimic_tmp();

        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;
            SpatialForce<V>* ub = context.mimic_ub() + a0;
            SpatialForce<V>* ustar = context.mimic_ustar() + a0;
            const int square = context.mimic_sq_offset()[body];
            V* dacc = context.mimic_dacc() + square;
            V* dstar = context.mimic_dstar() + square;
            V* eacc = context.mimic_eacc() + a0;
            V* estar = context.mimic_estar() + a0;
            const int cluster = model.body_cluster[body];
            const int dimension = cluster >= 0 ? 0 : context.joint_dimension(body);

            const auto inertia = context.articulated_inertia(body);
            SpatialForce<V> bias { };
            if constexpr (WithBias) {
                bias = context.articulated_bias(body);
            }

            // The body's own open column: Ub += I^A C, Db += C^T Ud + Ud^T C + C^T I^A C,
            // e += tau_y - C^T p^A (tau_y only at the leader).
            if (cluster >= 0) {
                int own = 0;
                while (vars[own] != cluster) {
                    ++own;
                }
                const auto column
                    = context.joint_subspace(body, 0) * V(model.body_cluster_coeff[body]);
                const auto w = inertia.mul(column);
                for (int u = 0; u < k; ++u) {
                    const V coupling = motion_force_dot(column, ub[u]);
                    dacc[own * k + u] += coupling;
                    dacc[u * k + own] += coupling;
                }
                dacc[own * k + own] += motion_force_dot(column, w);
                if (model.cluster_leader[cluster] == body) {
                    dacc[own * k + own] += context.joint_armature(body, 0);
                }
                ub[own] += w;
                if constexpr (WithBias) {
                    eacc[own]
                        += (model.cluster_leader[cluster] == body ? context.aba_torque(body, 0)
                                                                  : V(0))
                        - motion_force_dot(column, bias);
                }
            }

            // Regular coordinate(s).
            auto reduced_inertia = inertia;
            auto reduced_bias = bias;
            V* du = tmp; // D^-1 u_j            (6)
            V* dw = tmp + 6; // D^-1 S^T Ub          (6 x k)
            V* w_matrix = tmp + 6 + 6 * k; // S^T Ub            (6 x k)
            V* scratch = tmp + 6 + 12 * k;
            for (int i = 0; i < 6; ++i) {
                du[i] = V(0);
            }

            if (dimension > 0) {
                // Only the leading dimension x dimension blocks are read, so these
                // are left uninitialized.
                V joint_inertia[36];
                V joint_bias[6];
                if (dimension == 1) {
                    // Same typed (axis-aligned) shortcut as the plain ABA / Minv.
                    const auto subspace = context.joint_subspace(body, 0);
                    const SubspaceKind kind = context.subspace_kind(body, 0);
                    const auto U = inertia_mul_typed(kind, inertia, subspace);
                    context.set_articulated_U(body, 0, U);
                    joint_inertia[0] = motion_force_dot_typed(kind, subspace, U)
                        + context.joint_armature(body, 0);
                } else {
                    for (int column = 0; column < dimension; ++column) {
                        const auto U = inertia.mul(context.joint_subspace(body, column));
                        context.set_articulated_U(body, column, U);
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            joint_inertia[row * 6 + column]
                                = motion_force_dot(context.joint_subspace(body, row),
                                    context.articulated_U(body, column));
                        }
                    }
                    for (int column = 0; column < dimension; ++column) {
                        joint_inertia[column * 6 + column] += context.joint_armature(body, column);
                    }
                }
                V factor[36];
                if (dimension == 1) {
                    if (!context.valid_joint_inertia(body, joint_inertia[0])) {
                        context.handle_aba_failure(body);
                        return false;
                    }
                    context.set_articulated_D_inverse_scalar(body, V(1) / joint_inertia[0]);
                } else {
                    if (!context.factor_joint_matrix(body, joint_inertia, dimension, factor)) {
                        context.handle_aba_failure(body);
                        return false;
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            context.set_articulated_D_factor(
                                body, row, column, factor[row * 6 + column]);
                        }
                    }
                }
                if constexpr (WithBias) {
                    for (int column = 0; column < dimension; ++column) {
                        joint_bias[column] = context.aba_torque(body, column)
                            - motion_force_dot(context.joint_subspace(body, column), bias);
                        context.set_articulated_u(body, column, joint_bias[column]);
                    }
                }
                const auto solve = [&](const V* in, V* out) {
                    if (dimension == 1) {
                        out[0] = context.articulated_D_inverse_scalar(body) * in[0];
                    } else {
                        detail::cholesky_solve(factor, dimension, in, out);
                    }
                };
                if constexpr (WithBias) {
                    solve(joint_bias, du);
                }

                // I^A - U D^-1 U^T and p^A + U D^-1 u_j.
                if (dimension == 1) {
                    reduced_inertia.subtract_rank_one(
                        context.articulated_U(body, 0), context.articulated_D_inverse_scalar(body));
                } else {
                    V solved_U[6][6] { };
                    for (int column = 0; column < 6; ++column) {
                        V rhs[6] { };
                        V solution[6] { };
                        for (int row = 0; row < dimension; ++row) {
                            rhs[row] = force_component(context.articulated_U(body, row), column);
                        }
                        solve(rhs, solution);
                        for (int row = 0; row < dimension; ++row) {
                            solved_U[row][column] = solution[row];
                        }
                    }
                    for (int row = 0; row < 6; ++row) {
                        for (int column = 0; column < 6; ++column) {
                            V correction { };
                            for (int alpha = 0; alpha < dimension; ++alpha) {
                                correction
                                    += force_component(context.articulated_U(body, alpha), row)
                                    * solved_U[alpha][column];
                            }
                            reduced_inertia(row, column) -= correction;
                        }
                    }
                }
                if constexpr (WithBias) {
                    for (int alpha = 0; alpha < dimension; ++alpha) {
                        add_scaled_force(
                            reduced_bias, context.articulated_U(body, alpha), du[alpha]);
                    }
                }

                // Open variables couple to the joint through W = S^T Ub.
                for (int t = 0; t < k; ++t) {
                    V column_w[6] { };
                    V column_dw[6] { };
                    for (int q = 0; q < dimension; ++q) {
                        column_w[q] = motion_force_dot(context.joint_subspace(body, q), ub[t]);
                        w_matrix[t * 6 + q] = column_w[q];
                    }
                    solve(column_w, column_dw);
                    for (int q = 0; q < dimension; ++q) {
                        dw[t * 6 + q] = column_dw[q];
                    }
                }
                for (int t = 0; t < k; ++t) {
                    ustar[t] = ub[t];
                    for (int q = 0; q < dimension; ++q) {
                        add_scaled_force(ustar[t], context.articulated_U(body, q), -dw[t * 6 + q]);
                    }
                    for (int u = 0; u < k; ++u) {
                        V value = dacc[t * k + u];
                        for (int q = 0; q < dimension; ++q) {
                            value -= w_matrix[t * 6 + q] * dw[u * 6 + q];
                        }
                        dstar[t * k + u] = value;
                    }
                    if constexpr (WithBias) {
                        V value = eacc[t];
                        for (int q = 0; q < dimension; ++q) {
                            value -= w_matrix[t * 6 + q] * du[q];
                        }
                        estar[t] = value;
                    }
                }
            } else {
                for (int t = 0; t < k; ++t) {
                    ustar[t] = ub[t];
                    if constexpr (WithBias) {
                        estar[t] = eacc[t];
                    }
                    for (int u = 0; u < k; ++u) {
                        dstar[t * k + u] = dacc[t * k + u];
                    }
                }
            }

            // Eliminate the open variables whose lowest common ancestor is this body
            // (they come first in the list); the rest stay open.
            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }
            const int open = k - eliminated;
            if (eliminated > 0) {
                V* z = scratch; // D_EE^-1 e_E              (ne)
                V* x = scratch + eliminated; // Ustar_E D_EE^-1     (6 x ne)
                V* y = scratch + eliminated + 6 * eliminated; // D_EE^-1 D_Eo  (ne x no)
                if (!cholesky_leading(
                        dstar, eliminated, k,
                        [&](V diagonal) { return context.cluster_positive(diagonal); },
                        [&](V diagonal) { return context.cluster_sqrt(diagonal); })) {
                    // The context's cluster_positive() decides whether pivots are checked (with
                    // validation, and always by the load-time check): a failure stops the pass,
                    // never solving on a half-factored block.
                    context.handle_aba_failure(body);
                    return false;
                }
                if constexpr (WithBias) {
                    for (int a = 0; a < eliminated; ++a) {
                        z[a] = estar[a];
                    }
                    cholesky_leading_solve(dstar, eliminated, k, z);
                }
                for (int row = 0; row < 6; ++row) {
                    for (int a = 0; a < eliminated; ++a) {
                        x[row * eliminated + a] = force_component(ustar[a], row);
                    }
                    cholesky_leading_solve(dstar, eliminated, k, x + row * eliminated);
                }
                for (int o = 0; o < open; ++o) {
                    for (int a = 0; a < eliminated; ++a) {
                        y[o * eliminated + a] = dstar[a * k + eliminated + o];
                    }
                    cholesky_leading_solve(dstar, eliminated, k, y + o * eliminated);
                }
                for (int row = 0; row < 6; ++row) {
                    for (int column = 0; column < 6; ++column) {
                        V correction { };
                        for (int a = 0; a < eliminated; ++a) {
                            correction
                                += x[row * eliminated + a] * force_component(ustar[a], column);
                        }
                        reduced_inertia(row, column) -= correction;
                    }
                }
                if constexpr (WithBias) {
                    for (int a = 0; a < eliminated; ++a) {
                        add_scaled_force(reduced_bias, ustar[a], z[a]);
                    }
                }
                for (int o = 0; o < open; ++o) {
                    for (int a = 0; a < eliminated; ++a) {
                        add_scaled_force(ustar[eliminated + o], ustar[a], -y[o * eliminated + a]);
                    }
                    for (int p = 0; p < open; ++p) {
                        V value = dstar[(eliminated + o) * k + eliminated + p];
                        for (int a = 0; a < eliminated; ++a) {
                            value -= dstar[a * k + eliminated + o] * y[p * eliminated + a];
                        }
                        dstar[(eliminated + o) * k + eliminated + p] = value;
                    }
                    if constexpr (WithBias) {
                        V value = estar[eliminated + o];
                        for (int a = 0; a < eliminated; ++a) {
                            value -= dstar[a * k + eliminated + o] * z[a];
                        }
                        estar[eliminated + o] = value;
                    }
                }
            }

            context.set_articulated_inertia(body, reduced_inertia);
            if constexpr (WithBias) {
                reduced_bias += reduced_inertia.mul(context.c(body));
                context.set_articulated_bias(body, reduced_bias);
            }

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.articulated_inertia(parent)
                    += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
                if constexpr (WithBias) {
                    context.articulated_bias(parent)
                        += context.xup(body).apply_force_to_parent(reduced_bias);
                }
                const int parent_a0 = model.alive_offset[parent];
                const int parent_k = model.alive_offset[parent + 1] - parent_a0;
                for (int o = 0; o < open; ++o) {
                    const int slot = model.alive_parent_slot[a0 + eliminated + o];
                    const auto passed = ustar[eliminated + o];
                    context.mimic_ub()[parent_a0 + slot]
                        += context.xup(body).apply_force_to_parent(passed);
                    if constexpr (WithBias) {
                        context.mimic_eacc()[parent_a0 + slot]
                            += estar[eliminated + o] - motion_force_dot(context.c(body), passed);
                    }
                    V* parent_d = context.mimic_dacc() + context.mimic_sq_offset()[parent];
                    for (int p = 0; p < open; ++p) {
                        const int other = model.alive_parent_slot[a0 + eliminated + p];
                        parent_d[slot * parent_k + other]
                            += dstar[(eliminated + o) * k + eliminated + p];
                    }
                }
            }
        }
        return true;
    }

    template <class Context>
    ARTICULUS_HD void forward_aba_clustered(
        Context& context, const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        V* tmp = context.mimic_tmp();

        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto parent_acceleration
                = parent >= 0 ? context.acceleration(parent) : root_acceleration;
            const auto lock = context.xup(body).apply_motion(parent_acceleration) + context.c(body);
            context.acceleration(body) = lock;

            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;
            const int square = context.mimic_sq_offset()[body];
            const V* dstar = context.mimic_dstar() + square;
            const SpatialForce<V>* ub = context.mimic_ub() + a0;
            const SpatialForce<V>* ustar = context.mimic_ustar() + a0;
            const V* estar = context.mimic_estar() + a0;
            const int cluster = model.body_cluster[body];

            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }
            if (eliminated > 0) {
                for (int a = 0; a < eliminated; ++a) {
                    V rhs = estar[a] - motion_force_dot(lock, ustar[a]);
                    for (int o = eliminated; o < k; ++o) {
                        rhs -= dstar[a * k + o] * context.mimic_value()[vars[o]];
                    }
                    tmp[a] = rhs;
                }
                cholesky_leading_solve(dstar, eliminated, k, tmp);
                for (int a = 0; a < eliminated; ++a) {
                    context.mimic_value()[vars[a]] = tmp[a];
                }
            }

            auto acceleration = lock;
            const int dimension = cluster >= 0 ? 0 : context.joint_dimension(body);
            if (dimension > 0) {
                V rhs[6] { };
                for (int q = 0; q < dimension; ++q) {
                    rhs[q] = context.articulated_u(body, q)
                        - motion_force_dot(lock, context.articulated_U(body, q));
                    for (int t = 0; t < k; ++t) {
                        rhs[q] -= motion_force_dot(context.joint_subspace(body, q), ub[t])
                            * context.mimic_value()[vars[t]];
                    }
                }
                V solved[6] { };
                if (dimension == 1) {
                    solved[0] = context.articulated_D_inverse_scalar(body) * rhs[0];
                } else {
                    V factor[36] { };
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            factor[row * 6 + column]
                                = context.articulated_D_factor(body, row, column);
                        }
                    }
                    detail::cholesky_solve(factor, dimension, rhs, solved);
                }
                for (int q = 0; q < dimension; ++q) {
                    context.store_acceleration(body, q, solved[q]);
                    acceleration += context.joint_subspace(body, q) * solved[q];
                }
            }
            if (cluster >= 0) {
                const V y = context.mimic_value()[cluster];
                acceleration
                    += context.joint_subspace(body, 0) * (V(model.body_cluster_coeff[body]) * y);
                if (model.cluster_leader[cluster] == body) {
                    context.store_acceleration(body, 0, y);
                }
            }
            context.acceleration(body) = acceleration;
        }
    }

    template <class Context>
    ARTICULUS_HD void aba_clustered(
        Context& context, const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        initialize_aba(context);
        initialize_mimic_clusters(context);
        if (backward_aba_clustered<true>(context)) {
            forward_aba_clustered(context, root_acceleration);
        }
        context.finish_aba();
    }

} // namespace articulus::detail::algorithm_core
