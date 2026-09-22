#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/spatial/matrix6.hpp>

namespace articulus::detail::algorithm_core
{

    // Same value as matrix.mul(subspace), but skips the half of every row's
    // 6-term sum that `kind` guarantees is zero. Used for CRBA's F = Ic * S
    // step, where S is a joint's motion subspace (see SubspaceKind).
    template <class T>
    ARTICULUS_HD SpatialForce<T> inertia_mul_typed(
        SubspaceKind kind, const SpatialMatrix6<T>& matrix, const SpatialMotion<T>& subspace)
    {
        SpatialForce<T> result;
        if (kind == SubspaceKind::AngularOnly) {
            for (int row = 0; row < 3; ++row) {
                result.torque[row] = matrix(row, 0) * subspace.angular.x
                    + matrix(row, 1) * subspace.angular.y + matrix(row, 2) * subspace.angular.z;
                result.force[row] = matrix(row + 3, 0) * subspace.angular.x
                    + matrix(row + 3, 1) * subspace.angular.y
                    + matrix(row + 3, 2) * subspace.angular.z;
            }
        } else if (kind == SubspaceKind::LinearOnly) {
            for (int row = 0; row < 3; ++row) {
                result.torque[row] = matrix(row, 3) * subspace.linear.x
                    + matrix(row, 4) * subspace.linear.y + matrix(row, 5) * subspace.linear.z;
                result.force[row] = matrix(row + 3, 3) * subspace.linear.x
                    + matrix(row + 3, 4) * subspace.linear.y
                    + matrix(row + 3, 5) * subspace.linear.z;
            }
        } else {
            return matrix.mul(subspace);
        }
        return result;
    }

    // Composite rigid-body inertia, accumulated leaves-to-root into the same
    // per-body SpatialMatrix6 storage ABA uses for the articulated-body
    // inertia (articulated_inertia/set_articulated_inertia). CRBA has no
    // joint-space elimination step, so that storage simply ends up holding a
    // different, purely additive quantity here: the composite inertia never
    // has a child's rank-one joint contribution subtracted out of it.
    template <class Context> ARTICULUS_HD void accumulate_composite_inertia(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            context.set_articulated_inertia(body, context.inertia_matrix(body));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.articulated_inertia(parent)
                    += context.articulated_inertia(body).transform_symmetric_to_parent(
                        context.xup(body));
            }
        }
    }

    // Fill the dense nv x nv joint-space mass matrix M from the composite
    // inertias accumulate_composite_inertia left behind. Every entry belongs
    // to a joint pair is written explicitly through the context (which owns
    // M's actual layout: a flat row-major matrix for the scalar backend, an
    // entry-major/robot-fastest batch layout for SIMD and CUDA), including
    // the symmetric mirror of every off-diagonal block; entries for unrelated
    // joint pairs are never touched, so the caller must have already cleared
    // M once (see crba() below).
    template <class Context>
    ARTICULUS_HD void fill_mass_matrix(Context& context, typename Context::scalar_type* M)
    {
        using value_type = typename Context::value_type;

        for (int body = 0; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                continue;
            }
            const int body_index = context.velocity_index(body);

            // F = (composite inertia at `body`) * S_body, one spatial force
            // per local DoF. Diagonal block first, then F is carried up the
            // ancestor chain one joint at a time (via apply_force_to_parent,
            // the same operator RNEA's force backward-pass uses) to fill the
            // off-diagonal blocks shared with every ancestor joint.
            SpatialForce<value_type> force[6];
            for (int column = 0; column < dimension; ++column) {
                force[column] = inertia_mul_typed(context.subspace_kind(body, column),
                    context.articulated_inertia(body), context.joint_subspace(body, column));
            }
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    context.store_mass_matrix_entry(M, body_index + row, body_index + column,
                        motion_force_dot_typed(context.subspace_kind(body, row),
                            context.joint_subspace(body, row), force[column]));
                }
            }

            for (int child = body, parent = context.parent(body); parent >= 0;
                child = parent, parent = context.parent(child)) {
                for (int column = 0; column < dimension; ++column) {
                    force[column] = context.xup(child).apply_force_to_parent(force[column]);
                }
                // parent_dimension/parent_index only depend on `child`, which
                // was already known before this iteration started (unlike
                // `parent`, just produced by this same iteration's loop
                // increment), so fetching them this way does not have to
                // wait on parent(child) the way joint_dimension(parent) /
                // velocity_index(parent) would.
                const int parent_dimension = context.parent_dimension(child);
                if (parent_dimension == 0) {
                    continue;
                }
                const int parent_index = context.parent_v_index(child);
                for (int row = 0; row < parent_dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        const value_type value
                            = motion_force_dot_typed(context.subspace_kind(parent, row),
                                context.joint_subspace(parent, row), force[column]);
                        context.store_mass_matrix_entry(
                            M, parent_index + row, body_index + column, value);
                        context.store_mass_matrix_entry(
                            M, body_index + column, parent_index + row, value);
                    }
                }
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void crba(Context& context, typename Context::scalar_type* M)
    {
        context.clear_mass_matrix(M);
        accumulate_composite_inertia(context);
        fill_mass_matrix(context, M);
    }

} // namespace articulus::detail::algorithm_core
