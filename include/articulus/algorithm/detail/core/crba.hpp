#pragma once

#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/spatial/matrix6.hpp>

namespace articulus::detail::algorithm_core
{

    // Same value as matrix.mul(subspace), but skips the half of every row's
    // 6-term sum that `kind` guarantees is zero. Used for CRBA's F = Ic * S
    // step, where S is a joint's motion subspace (see SubspaceKind).
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> inertia_mul_typed(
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

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> rigid_inertia_mul_typed(
        SubspaceKind kind, const SpatialInertia<T>& inertia, const SpatialMotion<T>& subspace)
    {
        if (kind == SubspaceKind::AngularOnly) {
            const Vec3<T> force = (-inertia.center.cross(subspace.angular)) * inertia.mass;
            return { inertia.inertia_com * subspace.angular + inertia.center.cross(force), force };
        }
        if (kind == SubspaceKind::LinearOnly) {
            const Vec3<T> force = subspace.linear * inertia.mass;
            return { inertia.center.cross(force), force };
        }
        return inertia.mul(subspace);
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

    template <class Context>
    ARTICULUS_HD void accumulate_composite_rigid_body_inertia(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            context.set_crba_composite_inertia(body, context.inertia(body));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.crba_composite_inertia(parent).add_transformed_child(
                    context.crba_composite_inertia(body), context.xup(body));
            }
        }
    }

    // Fill the dense nv x nv joint-space mass matrix M from the composite
    // inertias accumulate_composite_inertia left behind. Every entry belongs
    // to a joint pair is written explicitly through the context (which owns
    // M's actual layout: a flat row-major matrix for the scalar backend, one
    // such matrix per robot (robot-major) for SIMD and CUDA), including
    // the symmetric mirror of every off-diagonal block; entries for unrelated
    // joint pairs are never touched, so the caller must have already cleared
    // M once (see crba() below).
    template <class Context>
    ARTICULUS_HD void fill_mass_matrix(Context& context, typename Context::scalar_type* M)
    {
        using value_type = typename Context::value_type;

        for (int body = 0; body < context.body_count(); ++body) {
            const int joint_dimension = context.joint_dimension(body);
            if (joint_dimension == 0) {
                continue;
            }
            detail::with_joint_dimension(joint_dimension, [&](auto fixed) {
                constexpr int N = decltype(fixed)::value;
                const int dimension = N > 0 ? N : joint_dimension;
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
            });
        }
    }

    // The original ancestor-walk traversal, but with the compact physical
    // composite inertia.  This is useful for robot-batched SIMD, where force
    // columns are already vectorized across robots and keeping them local on
    // the stack is cheaper than adding a second per-body force matrix.
    template <class Context>
    ARTICULUS_HD void fill_mass_matrix_rigid(Context& context, typename Context::scalar_type* M)
    {
        using value_type = typename Context::value_type;

        for (int body = 0; body < context.body_count(); ++body) {
            const int joint_dimension = context.joint_dimension(body);
            if (joint_dimension == 0) {
                continue;
            }
            detail::with_joint_dimension(joint_dimension, [&](auto fixed) {
                constexpr int N = decltype(fixed)::value;
                const int dimension = N > 0 ? N : joint_dimension;
                const int body_index = context.velocity_index(body);
                SpatialForce<value_type> force[6];
                for (int column = 0; column < dimension; ++column) {
                    force[column] = rigid_inertia_mul_typed(context.subspace_kind(body, column),
                        context.crba_composite_inertia(body), context.joint_subspace(body, column));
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
            });
        }
    }

    // World-frame CRBA. Every quantity is expressed in the world frame, so
    // nothing is transformed per (body, column) pair (unlike the local-frame
    // subtree-force propagation above):
    //   - composite inertia is accumulated in origin-referenced form
    //     (mass, first moment h = m c, inertia about the origin), which is
    //     purely additive, so summing children into parents is 13 adds;
    //   - M[i, j] = < S_w(i), Ic_w(j) S_w(j) > for i an ancestor of j, one
    //     6-term dot product per pair.
    // Per body it pays one world transform and one inertia rotation instead.
    // (crba_composite_inertia storage is reused: mass, center := h, and
    // inertia_com := origin inertia.)
    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void crba_world_fill_body(
        Context& context, typename Context::scalar_type* M, int body)
    {
        using value_type = typename Context::value_type;
        const int dimension = context.joint_dimension(body);
        if (dimension == 0) {
            return;
        }
        const int velocity_index = context.velocity_index(body);
        const auto& composite = context.crba_composite_inertia(body);
        const int column_begin = context.ancestor_column_begin(body);
        const int column_end = context.ancestor_column_end(body);

        for (int row = 0; row < dimension; ++row) {
            // F_j = Ic_w(j) * S_w(j): force = m lin - h x w,
            // torque = I_o w + h x lin. M[i, j] = <S_w(i), F_j> for every
            // ancestor-or-self column i <= j (own columns are last in ancestor_column).
            const int row_column = velocity_index + row;
            const SpatialMotion<value_type>& s = context.world_subspace(row_column);
            const Vec3<value_type> force
                = s.linear * composite.mass - composite.center.cross(s.angular);
            const Vec3<value_type> torque
                = composite.inertia_com * s.angular + composite.center.cross(s.linear);
            const int row_end = column_end - dimension + row + 1;
            for (int index = column_begin; index < row_end; ++index) {
                const int global_column = context.ancestor_column(index);
                const SpatialMotion<value_type>& t = context.world_subspace(global_column);
                const value_type value = t.angular.dot(torque) + t.linear.dot(force);
                if constexpr (context_maps_pairs<Context>::value) {
                    context.store_mass_matrix_pair(M, row_column, global_column, value);
                } else {
                    context.store_mass_matrix_entry(M, row_column, global_column, value);
                    if (global_column != row_column) {
                        context.store_mass_matrix_entry(M, global_column, row_column, value);
                    }
                }
            }
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void crba_world(
        Context& context, typename Context::scalar_type* M, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        if constexpr (Exec::is_serial) {
            context.clear_mass_matrix(M);
        } else {
            const int nv = context.velocity_dimension();
            exec.par_for(nv * nv, [&](int idx) {
                context.store_mass_matrix_entry(M, idx / nv, idx % nv, value_type(0));
            });
        }

        compute_world_frame(context, exec);

        exec.par_for(context.body_count(), [&](int body) {
            const auto& world = context.minv_world_transform(body);
            const SpatialInertia<value_type> in_world
                = context.inertia(body).transform_to_parent(world);
            context.crba_composite_inertia(body) = SpatialInertia<value_type> { in_world.mass,
                in_world.center * in_world.mass, in_world.inertia_origin() };
        });
        exec.sync();

        auto accumulate_parent = [&](int body) {
            const int parent = context.parent(body);
            if (parent >= 0) {
                auto& target = context.crba_composite_inertia(parent);
                const auto& source = context.crba_composite_inertia(body);
                target.mass += source.mass;
                target.center += source.center;
                for (int index = 0; index < 9; ++index) {
                    target.inertia_com.v[index] += source.inertia_com.v[index];
                }
            }
        };

        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                accumulate_parent(body);
                crba_world_fill_body(context, M, body);
            }
        } else {
            exec.dag_bwd_colored(context, [](int) { }, accumulate_parent);
            // Precompute F_w[vi + row] = Ic_w(body) * S_w(vi + row) once per coordinate,
            // then flatten all lower-triangular ancestor-descendant (row, col) pairs across
            // the entire warp/block for perfect load balance.
            exec.par_for(context.body_count(), [&](int body) {
                const int dimension = context.joint_dimension(body);
                if (dimension == 0) {
                    return;
                }
                const int vi = context.velocity_index(body);
                const auto& composite = context.crba_composite_inertia(body);
                for (int row = 0; row < dimension; ++row) {
                    const int row_column = vi + row;
                    const SpatialMotion<value_type>& s = context.world_subspace(row_column);
                    const Vec3<value_type> force
                        = s.linear * composite.mass - composite.center.cross(s.angular);
                    const Vec3<value_type> torque
                        = composite.inertia_com * s.angular + composite.center.cross(s.linear);
                    context.minv_world_u(row_column) = SpatialForce<value_type> { torque, force };
                }
            });
            exec.sync();

            const auto& sched = context.tree_schedule();
            const int pair_count = sched.crba_pair_count;
            const std::int32_t* const pair_row = sched.crba_pair_row;
            const std::int32_t* const pair_col = sched.crba_pair_col;
            exec.par_for(pair_count, [&](int p) {
                const int row_column = pair_row[p];
                const int global_column = pair_col[p];
                const SpatialMotion<value_type>& t = context.world_subspace(global_column);
                const SpatialForce<value_type>& f = context.minv_world_u(row_column);
                const value_type value = t.angular.dot(f.torque) + t.linear.dot(f.force);
                if constexpr (context_maps_pairs<Context>::value) {
                    context.store_mass_matrix_pair(M, row_column, global_column, value);
                } else {
                    context.store_mass_matrix_entry(M, row_column, global_column, value);
                    if (global_column != row_column) {
                        context.store_mass_matrix_entry(M, global_column, row_column, value);
                    }
                }
            });
            exec.sync();
        }
        add_armature_to_mass_matrix(context, M, exec);
    }

    template <class Context>
    ARTICULUS_HD void crba_rigid(Context& context, typename Context::scalar_type* M)
    {
        context.clear_mass_matrix(M);
        accumulate_composite_rigid_body_inertia(context);
        fill_mass_matrix_rigid(context, M);
        add_armature_to_mass_matrix(context, M);
    }

    template <class Context>
    ARTICULUS_HD void crba(Context& context, typename Context::scalar_type* M)
    {
        context.clear_mass_matrix(M);
        accumulate_composite_inertia(context);
        fill_mass_matrix(context, M);
        add_armature_to_mass_matrix(context, M);
    }

} // namespace articulus::detail::algorithm_core
