#pragma once

#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>

// Inverse mass matrix of a model with mimic joints, by constraint embedding.
//
// Minv is ABA with one right-hand side per independent coordinate (a unit force
// on it), so this is aba_mimic.hpp's recursion (position-only) with column
// vectors instead of scalars, in the world frame like the plain Minv
// (inverse_mass_matrix.hpp):
//
//   pass 2 (leaf -> root): per column j of the body's subtree, the bias force
//   P_j passed to the parent and, for every open variable alive at the body,
//   the right-hand side e_j of its equation. A body adds its own open column
//   (e_j += delta_j - c^T P_j), eliminates its regular coordinate
//   (D^-1 u with u = delta - S^T P, e_j -= W^T D^-1 u) and the open variables
//   whose lowest common ancestor it is (z = D_EE^-1 e_E, P_j += U_E z,
//   e_O -= D_OE z), then adds everything to its parent.
//
//   pass 3 (root -> leaf): per column j >= the body's start column, the
//   acceleration A of the body's frame. The eliminated open variables are
//   y_E = z - D_EE^-1 (U_E^T A + D_EO y_O), regular coordinates subtract
//   D^-1 (U^T A + W y), and a body that carries an open column adds c y to A.
//
// Columns are the independent coordinates only; a mimic body has none. The
// result is written as an upper triangle and mirrored (see the plain Minv).
namespace articulus::detail::algorithm_core
{

    template <class Context>
    ARTICULUS_HD int minv_effective_dimension(const Context& context, int body)
    {
        return context.mimic_view().body_cluster[body] >= 0 ? 0 : context.joint_dimension(body);
    }

    template <class Context> ARTICULUS_HD void minv_prepare_world_clustered(Context& context)
    {
        using T = typename Context::value_type;
        const auto& model = context.mimic_view();
        for (int body = 0; body < context.body_count(); ++body) {
            const auto& world = context.minv_world_transform(body);
            const int dimension = minv_effective_dimension(context, body);
            if (dimension > 0) {
                const int vi = context.velocity_index(body);
                for (int row = 0; row < dimension; ++row) {
                    context.minv_world_u(vi + row)
                        = world.apply_force_to_parent(context.articulated_U(body, row));
                }
                T Dinv[6][6] { };
                joint_space_inverse(context, body, dimension, Dinv);
                for (int row = 0; row < dimension; ++row) {
                    SpatialForce<T> udinv { };
                    for (int column = 0; column < dimension; ++column) {
                        add_scaled_force(
                            udinv, context.minv_world_u(vi + column), Dinv[column][row]);
                    }
                    context.minv_world_udinv(vi + row) = udinv;
                }
            }
            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[model.alive_vars[a0 + eliminated]] == body) {
                ++eliminated;
            }
            for (int t = 0; t < k; ++t) {
                context.mimic_ub()[a0 + t]
                    = world.apply_force_to_parent(context.mimic_ub()[a0 + t]);
            }
            for (int t = 0; t < eliminated; ++t) {
                context.mimic_ustar()[a0 + t]
                    = world.apply_force_to_parent(context.mimic_ustar()[a0 + t]);
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void minv_pass2_clustered(Context& context, typename Context::scalar_type* Minv)
    {
        using T = typename Context::value_type;
        const auto& model = context.mimic_view();
        const int nv = context.velocity_dimension();
        T* tmp = context.mimic_tmp();

        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = minv_effective_dimension(context, body);
            const int vi = context.velocity_index(body);
            const int cluster = model.body_cluster[body];
            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;
            const int column_begin = context.crba_subtree_column_begin(body);
            const int columns = context.crba_subtree_column_end(body) - column_begin;
            T* e = context.mimic_minv_e() + context.mimic_minv_e_offset()[body];
            const auto& world = context.minv_world_transform(body);
            const SpatialForce<T>* ub = context.mimic_ub() + a0;
            const SpatialForce<T>* ustar = context.mimic_ustar() + a0;
            const T* dstar = context.mimic_dstar() + context.mimic_sq_offset()[body];

            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }
            const int open = k - eliminated;

            if (cluster >= 0) {
                int own = 0;
                while (vars[own] != cluster) {
                    ++own;
                }
                const auto column = world.apply_motion_to_parent(context.joint_subspace(body, 0))
                    * T(model.body_cluster_coeff[body]);
                const bool leader = model.cluster_leader[cluster] == body;
                for (int local = 0; local < columns; ++local) {
                    e[own * columns + local] += (leader && local == 0 ? T(1) : T(0))
                        - motion_force_dot(column, context.crba_subtree_force(body, local));
                }
            }

            if (dimension > 0) {
                T Dinv[6][6] { };
                joint_space_inverse(context, body, dimension, Dinv);
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        context.minv_entry(Minv, vi + row, vi + column) = Dinv[row][column];
                    }
                }
                SpatialMotion<T> sdinv[6] { };
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        sdinv[row] += context.world_subspace(vi + column) * Dinv[column][row];
                    }
                }
                // W[q][t] = S^T Ub: how the open variables enter the joint equation.
                T* w = tmp;
                for (int t = 0; t < k; ++t) {
                    for (int q = 0; q < dimension; ++q) {
                        w[t * 6 + q] = motion_force_dot(context.world_subspace(vi + q), ub[t]);
                    }
                }
                for (int column = 0; column < dimension; ++column) {
                    context.crba_subtree_force(body, column)
                        = context.minv_world_udinv(vi + column);
                    for (int t = 0; t < k; ++t) {
                        T value { };
                        for (int q = 0; q < dimension; ++q) {
                            value += w[t * 6 + q] * Dinv[q][column];
                        }
                        e[t * columns + column] -= value;
                    }
                }
                for (int local = dimension; local < columns; ++local) {
                    const int global_column = context.crba_subtree_column(column_begin + local);
                    const auto carried = context.crba_subtree_force(body, local);
                    SpatialForce<T> update { };
                    T solved[6] { };
                    for (int row = 0; row < dimension; ++row) {
                        solved[row] = -motion_force_dot(sdinv[row], carried);
                        context.minv_entry(Minv, vi + row, global_column) = solved[row];
                        add_scaled_force(update, context.minv_world_u(vi + row), solved[row]);
                    }
                    context.crba_subtree_force(body, local) += update;
                    for (int t = 0; t < k; ++t) {
                        T value { };
                        for (int q = 0; q < dimension; ++q) {
                            value += w[t * 6 + q] * solved[q];
                        }
                        e[t * columns + local] -= value;
                    }
                }
            }

            if (eliminated > 0) {
                T* z = tmp;
                for (int local = 0; local < columns; ++local) {
                    for (int a = 0; a < eliminated; ++a) {
                        z[a] = e[a * columns + local];
                    }
                    cholesky_leading_solve(dstar, eliminated, k, z);
                    auto& force = context.crba_subtree_force(body, local);
                    for (int a = 0; a < eliminated; ++a) {
                        add_scaled_force(force, ustar[a], z[a]);
                        e[a * columns + local] = z[a];
                    }
                    for (int o = 0; o < open; ++o) {
                        T value { };
                        for (int a = 0; a < eliminated; ++a) {
                            value += dstar[a * k + eliminated + o] * z[a];
                        }
                        e[(eliminated + o) * columns + local] -= value;
                    }
                }
                // Keep the eliminated part of each variable, by global column, for pass 3.
                for (int a = 0; a < eliminated; ++a) {
                    T* row = context.mimic_minv_y() + static_cast<std::size_t>(vars[a]) * nv;
                    for (int local = 0; local < columns; ++local) {
                        row[context.crba_subtree_column(column_begin + local)]
                            = e[a * columns + local];
                    }
                }
            }

            const int parent = context.parent(body);
            if (parent >= 0) {
                const int target_offset = context.crba_subtree_child_offset(body);
                for (int local = 0; local < columns; ++local) {
                    context.crba_subtree_force(parent, target_offset + local)
                        += context.crba_subtree_force(body, local);
                }
                const int parent_a0 = model.alive_offset[parent];
                const int parent_columns = context.crba_subtree_column_end(parent)
                    - context.crba_subtree_column_begin(parent);
                T* parent_e = context.mimic_minv_e() + context.mimic_minv_e_offset()[parent];
                for (int o = 0; o < open; ++o) {
                    const int slot = model.alive_parent_slot[a0 + eliminated + o];
                    for (int local = 0; local < columns; ++local) {
                        parent_e[slot * parent_columns + target_offset + local]
                            += e[(eliminated + o) * columns + local];
                    }
                }
                (void)parent_a0;
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void minv_pass3_clustered(Context& context, typename Context::scalar_type* Minv)
    {
        using T = typename Context::value_type;
        const auto& model = context.mimic_view();
        const int nv = context.velocity_dimension();
        T* tmp = context.mimic_tmp();

        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const int dimension = minv_effective_dimension(context, body);
            const bool has_ancestor = parent > 0;
            const int cluster = model.body_cluster[body];
            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;

            if (dimension == 0 && k == 0) {
                // The parent's state, zero without a joint ancestor; a row may have served
                // another body before, so it is always written.
                for (int column = 0; column < nv; ++column) {
                    context.minv_fcrb(body, column)
                        = has_ancestor ? context.minv_fcrb(parent, column) : SpatialForce<T> { };
                }
                continue;
            }

            const int vi = context.velocity_index(body);
            const auto& world = context.minv_world_transform(body);
            const int start = k > 0 ? context.mimic_minv_start()[body] : vi;
            // The columns before `start` are never computed here: zero, as a row may have
            // served another body before.
            for (int column = 0; column < start; ++column) {
                context.minv_fcrb(body, column) = SpatialForce<T> { };
            }
            const SpatialForce<T>* ub = context.mimic_ub() + a0;
            const SpatialForce<T>* ustar = context.mimic_ustar() + a0;
            const T* dstar = context.mimic_dstar() + context.mimic_sq_offset()[body];
            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }

            if (k == 0) {
                // No open variable here: the plain root-to-leaf update.
                for (int global_column = start; global_column < nv; ++global_column) {
                    SpatialForce<T> carried { };
                    if (has_ancestor) {
                        carried = context.minv_fcrb(parent, global_column);
                        const SpatialMotion<T> parent_motion { carried.torque, carried.force };
                        for (int row = 0; row < dimension; ++row) {
                            context.minv_entry(Minv, vi + row, global_column) -= motion_force_dot(
                                parent_motion, context.minv_world_udinv(vi + row));
                        }
                    }
                    SpatialMotion<T> value { carried.torque, carried.force };
                    for (int row = 0; row < dimension; ++row) {
                        value += context.world_subspace(vi + row)
                            * context.minv_entry(Minv, vi + row, global_column);
                    }
                    context.minv_fcrb(body, global_column)
                        = SpatialForce<T> { value.angular, value.linear };
                }
                continue;
            }

            // DW[q][t] = D^-1 S^T Ub.
            T* dw = tmp;
            if (dimension > 0) {
                T Dinv[6][6] { };
                joint_space_inverse(context, body, dimension, Dinv);
                for (int t = 0; t < k; ++t) {
                    for (int q = 0; q < dimension; ++q) {
                        T value { };
                        for (int r = 0; r < dimension; ++r) {
                            value += Dinv[q][r]
                                * motion_force_dot(context.world_subspace(vi + r), ub[t]);
                        }
                        dw[t * 6 + q] = value;
                    }
                }
            }
            SpatialMotion<T> own_column { };
            if (cluster >= 0) {
                own_column = world.apply_motion_to_parent(context.joint_subspace(body, 0))
                    * T(model.body_cluster_coeff[body]);
            }
            T* rhs = tmp + 6 * k + 6;

            for (int global_column = start; global_column < nv; ++global_column) {
                SpatialMotion<T> lock { };
                if (has_ancestor) {
                    const auto carried = context.minv_fcrb(parent, global_column);
                    lock = SpatialMotion<T> { carried.torque, carried.force };
                }
                if (eliminated > 0) {
                    for (int a = 0; a < eliminated; ++a) {
                        T value = motion_force_dot(lock, ustar[a]);
                        for (int o = eliminated; o < k; ++o) {
                            value += dstar[a * k + o]
                                * context.mimic_minv_y()[static_cast<std::size_t>(vars[o]) * nv
                                    + global_column];
                        }
                        rhs[a] = value;
                    }
                    cholesky_leading_solve(dstar, eliminated, k, rhs);
                    for (int a = 0; a < eliminated; ++a) {
                        context
                            .mimic_minv_y()[static_cast<std::size_t>(vars[a]) * nv + global_column]
                            -= rhs[a];
                    }
                }
                if (dimension > 0) {
                    for (int row = 0; row < dimension; ++row) {
                        T correction = motion_force_dot(lock, context.minv_world_udinv(vi + row));
                        for (int t = 0; t < k; ++t) {
                            correction += dw[t * 6 + row]
                                * context.mimic_minv_y()[static_cast<std::size_t>(vars[t]) * nv
                                    + global_column];
                        }
                        context.minv_entry(Minv, vi + row, global_column) -= correction;
                    }
                }
                SpatialMotion<T> value = lock;
                for (int row = 0; row < dimension; ++row) {
                    value += context.world_subspace(vi + row)
                        * context.minv_entry(Minv, vi + row, global_column);
                }
                if (cluster >= 0) {
                    const T y = context.mimic_minv_y()[static_cast<std::size_t>(cluster) * nv
                        + global_column];
                    value += own_column * y;
                    if (model.cluster_leader[cluster] == body) {
                        context.minv_entry(Minv, vi, global_column) = y;
                    }
                }
                context.minv_fcrb(body, global_column)
                    = SpatialForce<T> { value.angular, value.linear };
            }
        }
    }

    template <class Context>
    ARTICULUS_HD bool inverse_mass_matrix_clustered(
        Context& context, typename Context::scalar_type* Minv, bool geometry_ready = false)
    {
        using T = typename Context::value_type;
        const auto& model = context.mimic_view();
        if (!geometry_ready) {
            initialize_aba_position_only(context);
            initialize_mimic_clusters(context);
            if (!backward_aba_clustered<false>(context)) {
                return false;
            }
        }
        context.minv_clear(Minv);
        context.clear_crba_subtree_forces();
        const int nv = context.velocity_dimension();
        const int e_size = context.mimic_minv_e_offset()[model.njoints];
        for (int i = 0; i < e_size; ++i) {
            context.mimic_minv_e()[i] = T(0);
        }
        for (int i = 0; i < model.ncluster * nv; ++i) {
            context.mimic_minv_y()[i] = T(0);
        }
        compute_world_frame(context);
        minv_prepare_world_clustered(context);
        minv_pass2_clustered(context, Minv);
        minv_pass3_clustered(context, Minv);
        for (int row = 0; row < nv; ++row) {
            for (int column = row + 1; column < nv; ++column) {
                context.minv_entry(Minv, column, row) = context.minv_entry(Minv, row, column);
            }
        }
        context.minv_finish(Minv);
        return true;
    }

} // namespace articulus::detail::algorithm_core
