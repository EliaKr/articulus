#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>

namespace articulus::detail::algorithm_core
{

    // Position-only counterparts of aba.hpp's initialize_aba()/backward_aba().
    // Minv is a pure function of q (like crba()'s M), but the SHARED
    // backward_aba() unconditionally also computes every velocity-dependent
    // bias quantity aba() itself needs (bias, u, and - per body - a full
    // 6x6 reduced_inertia.mul(c) matrix-vector product to fold it into
    // reduced_bias, then propagates that to the parent too) since aba()
    // genuinely needs all of that. mass_matrix_inverse() only ever reads
    // the geometric half (articulated_inertia, U, D_factor/D_inverse_scalar)
    // fill_mass_matrix_inverse() consumes - the bias half is pure waste for
    // it, several times the actual cost of the pieces it does need. These
    // two mirror initialize_aba()/backward_aba()'s structure exactly, minus
    // every bias/u/tau touch point (Pinocchio's own computeMinverse backward
    // step is similarly lean, for the same reason). Primal aba() and
    // aba_derivatives() keep using the full, unmodified versions - they
    // still need the bias machinery.
    template <class Context> ARTICULUS_HD void initialize_aba_position_only(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            context.set_articulated_inertia(body, context.inertia_matrix(body));
        }
    }

    template <class Context> ARTICULUS_HD bool backward_aba_position_only(Context& context)
    {
        using value_type = typename Context::value_type;

        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            auto reduced_inertia = context.articulated_inertia(body);

            if (dimension == 1) {
                const auto subspace = context.joint_subspace(body, 0);
                const SubspaceKind kind = context.subspace_kind(body, 0);
                const auto U = inertia_mul_typed(kind, context.articulated_inertia(body), subspace);
                context.set_articulated_U(body, 0, U);
                const value_type joint_inertia_scalar = motion_force_dot_typed(kind, subspace, U);
                if (!context.valid_joint_inertia(body, joint_inertia_scalar)) {
                    context.handle_aba_failure(body);
                    return false;
                }
                const value_type inverse = value_type(1) / joint_inertia_scalar;
                context.set_articulated_D_inverse_scalar(body, inverse);
                reduced_inertia.subtract_rank_one(U, inverse);
            } else if (dimension > 1) {
                value_type joint_inertia[36] { };
                for (int column = 0; column < dimension; ++column) {
                    const auto subspace = context.joint_subspace(body, column);
                    const auto U = context.articulated_inertia(body).mul(subspace);
                    context.set_articulated_U(body, column, U);
                    for (int row = 0; row < dimension; ++row) {
                        joint_inertia[row * 6 + column]
                            = motion_force_dot(context.joint_subspace(body, row), U);
                    }
                }

                value_type factor[36] { };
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

                value_type solved_U[6][6] { };
                for (int column = 0; column < 6; ++column) {
                    value_type rhs[6] { };
                    value_type solution[6] { };
                    for (int row = 0; row < dimension; ++row) {
                        rhs[row] = force_component(context.articulated_U(body, row), column);
                    }
                    detail::cholesky_solve(factor, dimension, rhs, solution);
                    for (int row = 0; row < dimension; ++row) {
                        solved_U[row][column] = solution[row];
                    }
                }
                for (int row = 0; row < 6; ++row) {
                    for (int column = 0; column < 6; ++column) {
                        value_type correction { };
                        for (int alpha = 0; alpha < dimension; ++alpha) {
                            correction += force_component(context.articulated_U(body, alpha), row)
                                * solved_U[alpha][column];
                        }
                        reduced_inertia(row, column) -= correction;
                    }
                }
            }
            // dimension == 0: reduced_inertia is already the body's own raw
            // rigid inertia (set by initialize_aba_position_only above);
            // there is no joint to eliminate, so nothing to reduce.

            context.set_articulated_inertia(body, reduced_inertia);

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.articulated_inertia(parent)
                    += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
            }
        }
        return true;
    }

    // D^-1 (dim x dim), explicit. The 1-DoF case already has it as a scalar;
    // the multi-DoF case solves it column-by-column against the Cholesky
    // factor backward_aba() left behind - a handful of <=6x6 triangular
    // solves, the same size class ABA's own forward pass already does for
    // the acceleration solve, not a new dense operation.
    template <class Context>
    ARTICULUS_HD void joint_space_inverse(
        Context& context, int body, int dimension, typename Context::value_type Dinv[6][6])
    {
        using T = typename Context::value_type;
        if (dimension == 1) {
            Dinv[0][0] = context.articulated_D_inverse_scalar(body);
            return;
        }
        T factor[36] { };
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                factor[row * 6 + column] = context.articulated_D_factor(body, row, column);
            }
        }
        for (int column = 0; column < dimension; ++column) {
            T rhs[6] { };
            T solution[6] { };
            rhs[column] = T(1);
            detail::cholesky_solve(factor, dimension, rhs, solution);
            for (int row = 0; row < dimension; ++row) {
                Dinv[row][column] = solution[row];
            }
        }
    }

    // Featherstone RBDA (2nd ed.) Table 6.5: the joint-space inertia matrix's
    // inverse, computed directly from the same articulated-inertia quantities
    // ABA's own backward pass produces - never a dense factorization or solve
    // against the assembled nv x nv mass matrix M. Structurally the same
    // algorithm Pinocchio implements as computeMinverse(), and like it the
    // column passes run in the WORLD frame, so no per-(body, column) frame
    // transform is needed; Articulus does not guarantee DFS-contiguous subtree
    // numbering, so subtree/ancestor column sets are explicit lists. Stages:
    //
    //   minv_prepare_world: one forward sweep computing each body's world
    //   transform and, per own velocity coordinate, S_w, U_w and U_w Dinv.
    //
    //   Pass 2 (leaf -> root): each body's own diagonal block, and the
    //   off-diagonal blocks it shares with its own descendants (reusing
    //   CRBA's subtree column bookkeeping). This alone is exact for a plain
    //   serial chain; children simply add into their parent's block.
    //
    //   Pass 3 (root -> leaf): pass 2 alone misses fill-in between bodies that
    //   are NOT each other's ancestor/descendant but share a common actuated
    //   ancestor (e.g. siblings) - unlike M, which is exactly zero for such a
    //   pair, Minv generally is not (a standard elimination-tree fact). This
    //   pass injects each body's ancestor correction, using a dense
    //   njoints x nv scratch (mass_matrix_inverse_fcrb). Zero-DoF bodies pass
    //   their parent's state through unchanged.
    //
    // The result is written as an upper triangle and mirrored once at the end.
    //
    // Preconditions: the caller has already run initialize_aba() + a
    // successful backward_aba() on `context` (mass_matrix_inverse.hpp's
    // public wrapper does this with tau/velocity/external-force held at
    // zero, since Minv is purely a function of q, like CRBA's M).
    // World-frame per-body quantities shared by pass 2 and pass 3 (on top of
    // compute_world_frame's transforms and S_w): U_w (world-frame U) and
    // U_w Dinv, each per own velocity coordinate.
    // With everything in the world frame neither pass needs a per-(body,
    // column) frame transform - only dot products and adds.
    template <class Context> ARTICULUS_HD void minv_prepare_world(Context& context)
    {
        using T = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                continue;
            }
            const int vi = context.velocity_index(body);
            const auto& world = context.minv_world_transform(body);
            for (int row = 0; row < dimension; ++row) {
                context.minv_world_u(vi + row)
                    = world.apply_force_to_parent(context.articulated_U(body, row));
            }
            T Dinv[6][6] { };
            joint_space_inverse(context, body, dimension, Dinv);
            for (int row = 0; row < dimension; ++row) {
                SpatialForce<T> udinv { };
                for (int column = 0; column < dimension; ++column) {
                    add_scaled_force(udinv, context.minv_world_u(vi + column), Dinv[column][row]);
                }
                context.minv_world_udinv(vi + row) = udinv;
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void minv_pass2(Context& context, typename Context::scalar_type* Minv)
    {
        using T = typename Context::value_type;

        // Pass 2 (leaf -> root): each body's own diagonal block, and the
        // off-diagonal blocks it shares with its own descendants. Per-column
        // forces F are world-frame, so children simply add into parents.
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);

            if (dimension > 0) {
                T Dinv[6][6] { };
                joint_space_inverse(context, body, dimension, Dinv);

                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        context.minv_entry(Minv, vi + row, vi + column) = Dinv[row][column];
                    }
                }

                // S_w * Dinv: sdinv[row] = sum_c S_w,c * Dinv[c][row].
                SpatialMotion<T> sdinv[6] { };
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        sdinv[row] += context.world_subspace(vi + column) * Dinv[column][row];
                    }
                }

                // Own columns occupy the first `dimension` local slots of the
                // body's subtree range: F_c = U_w Dinv[:, c] (plain assignment).
                const int column_begin = context.crba_subtree_column_begin(body);
                const int column_end = context.crba_subtree_column_end(body);
                for (int column = 0; column < dimension; ++column) {
                    context.crba_subtree_force(body, column)
                        = context.minv_world_udinv(vi + column);
                }

                // Off-diagonal: Minv[own row, d] = -<sdinv[row], F[d]> where
                // F[d] already holds the children's accumulated total; the
                // body's own contribution U_w * Minv[own rows, d] is then
                // folded in.
                for (int column_index = column_begin + dimension; column_index < column_end;
                    ++column_index) {
                    const int global_column = context.crba_subtree_column(column_index);
                    const int local = column_index - column_begin;
                    const auto fcrb_from_children = context.crba_subtree_force(body, local);
                    SpatialForce<T> update { };
                    for (int row = 0; row < dimension; ++row) {
                        const T value = -motion_force_dot(sdinv[row], fcrb_from_children);
                        context.minv_entry(Minv, vi + row, global_column) = value;
                        add_scaled_force(update, context.minv_world_u(vi + row), value);
                    }
                    context.crba_subtree_force(body, local) += update;
                }
            }

            // World-frame propagation: body's whole subtree block lands
            // contiguously inside the parent's, no transform needed.
            const int parent = context.parent(body);
            if (parent >= 0) {
                const int count = context.crba_subtree_column_end(body)
                    - context.crba_subtree_column_begin(body);
                const SpatialForce<T>* source = &context.crba_subtree_force(body, 0);
                SpatialForce<T>* target
                    = &context.crba_subtree_force(parent, context.crba_subtree_child_offset(body));
                for (int local = 0; local < count; ++local) {
                    target[local] += source[local];
                }
            }
        }
    }

    // Pass 3 (root -> leaf): pass 2 alone only accounts for each body's own
    // subtree; a body's Minv rows are still missing the correction from its
    // ANCESTORS. Unlike M, Minv has fill-in between bodies that are not
    // ancestor/descendant (e.g. siblings), so this pass sweeps every column
    // at or after the body's own block (each unordered pair is corrected from
    // the lower-indexed side only) and writes the upper triangle;
    // fill_mass_matrix_inverse mirrors it at the end. Everything is in the
    // world frame (see minv_prepare_world): the per-column state is
    // F_i = sum over ancestors-or-self of S_w * Minv[rows, col] and the
    // correction for body i's rows is <F_parent(col), U_w Dinv>. Body 0 is the
    // fixed "universe" (see Model::add_root): `parent > 0` means "has a real
    // ancestor joint".
    template <class Context>
    ARTICULUS_HD void minv_pass3(Context& context, typename Context::scalar_type* Minv)
    {
        using T = typename Context::value_type;
        const int nv = context.velocity_dimension();

        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const int dimension = context.joint_dimension(body);
            SpatialForce<T>* fcrb = context.mass_matrix_inverse_fcrb_row(body);
            const bool has_ancestor = parent > 0;
            const SpatialForce<T>* parent_fcrb
                = has_ancestor ? context.mass_matrix_inverse_fcrb_row(parent) : nullptr;

            if (dimension == 0) {
                // A zero-DoF body adds nothing of its own: its descendants see
                // exactly the state its parent carries (world frame). Bodies
                // with no joint ancestor keep their (never written) zeros.
                if (has_ancestor) {
                    for (int column = 0; column < nv; ++column) {
                        fcrb[column] = parent_fcrb[column];
                    }
                }
                continue;
            }

            const int vi = context.velocity_index(body);
            const SpatialForce<T>* udinv_world = &context.minv_world_udinv(vi);
            const SpatialMotion<T>* subspace_world = &context.world_subspace(vi);

            // F is a MOTION-type combination (world S * Minv row), stored in
            // the same {3,3}-layout SpatialForce scratch as everything else.
            for (int global_column = vi; global_column < nv; ++global_column) {
                SpatialForce<T> carried { };
                if (has_ancestor) {
                    carried = parent_fcrb[global_column];
                    const SpatialMotion<T> parent_motion { carried.torque, carried.force };
                    for (int row = 0; row < dimension; ++row) {
                        context.minv_entry(Minv, vi + row, global_column)
                            -= motion_force_dot(parent_motion, udinv_world[row]);
                    }
                }
                SpatialMotion<T> value { carried.torque, carried.force };
                for (int row = 0; row < dimension; ++row) {
                    value
                        += subspace_world[row] * context.minv_entry(Minv, vi + row, global_column);
                }
                fcrb[global_column] = SpatialForce<T> { value.angular, value.linear };
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void fill_mass_matrix_inverse(
        Context& context, typename Context::scalar_type* Minv, bool world_frame_ready = false)
    {
        context.minv_clear(Minv);
        context.clear_crba_subtree_forces();
        if (!world_frame_ready) {
            compute_world_frame(context);
        }
        minv_prepare_world(context);
        minv_pass2(context, Minv);
        minv_pass3(context, Minv);
        const int nv = context.velocity_dimension();
        for (int row = 0; row < nv; ++row) {
            for (int column = row + 1; column < nv; ++column) {
                context.minv_entry(Minv, column, row) = context.minv_entry(Minv, row, column);
            }
        }
        context.minv_finish(Minv);
    }

    template <class Context>
    ARTICULUS_HD bool mass_matrix_inverse(Context& context, typename Context::scalar_type* Minv)
    {
        initialize_aba_position_only(context);
        if (!backward_aba_position_only(context)) {
            return false;
        }
        fill_mass_matrix_inverse(context, Minv);
        return true;
    }

} // namespace articulus::detail::algorithm_core
