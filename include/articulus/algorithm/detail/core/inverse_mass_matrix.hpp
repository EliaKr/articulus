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
    // genuinely needs all of that. inverse_mass_matrix() only ever reads
    // the geometric half (articulated_inertia, U, D_factor/D_inverse_scalar)
    // fill_inverse_mass_matrix() consumes - the bias half is pure waste for
    // it, several times the actual cost of the pieces it does need. These
    // two mirror initialize_aba()/backward_aba()'s structure exactly, minus
    // every bias/u/tau touch point. Primal aba() and
    // aba_derivatives() keep using the full, unmodified versions - they
    // still need the bias machinery.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void initialize_aba_position_only(
        Context& context, const Exec& exec = { })
    {
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            context.set_articulated_inertia(body, context.inertia_matrix(body));
        });
        exec.sync();
    }

    template <bool FixedDimensions = true, class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool backward_aba_position_only_body(Context& context,
        int body, SpatialMatrix6<typename Context::value_type>& reduced_inertia, bool reduce)
    {
        using value_type = typename Context::value_type;
        const int dimension = context.joint_dimension(body);
        if (dimension == 1) {
            const auto subspace = context.joint_subspace(body, 0);
            const SubspaceKind kind = context.subspace_kind(body, 0);
            const auto U = [&]() {
                if constexpr (context_compact_articulated_scratch<Context>::value) {
                    return inertia_mul_typed(kind, reduced_inertia, subspace);
                } else {
                    return inertia_mul_typed(kind, context.articulated_inertia(body), subspace);
                }
            }();
            context.set_articulated_U(body, 0, U);
            const value_type joint_inertia_scalar
                = motion_force_dot_typed(kind, subspace, U) + context.joint_armature(body, 0);
            if (!context.valid_joint_inertia(body, joint_inertia_scalar)) {
                context.handle_aba_failure(body);
                return false;
            }
            const value_type inverse = value_type(1) / joint_inertia_scalar;
            context.set_articulated_D_inverse_scalar(body, inverse);
            if (reduce) {
                reduced_inertia.subtract_rank_one(U, inverse);
            }
        } else if (dimension > 1) {
            if constexpr (detail::context_has_multi_dof<Context>::value) {
                (void)FixedDimensions;
                if (!reduce_joint_inertia(context, body, reduced_inertia, reduce)) {
                    return false;
                }
            }
        }
        return true;
    }

    // FixedDimensions: on CUDA, unroll a floating base's block at compile time
    // (detail::with_joint_dimension). The host always reads the dimension at
    // run time: there the extra inlined copies made the compiler vectorize
    // the 1-DoF path worse (scalar float Minv-matvec about 20% slower, even
    // without any multi-DoF joint).
    template <bool FixedDimensions = true, class Context, class Exec = SerialExec>
    ARTICULUS_HD bool backward_aba_position_only(Context& context, const Exec& exec = { })
    {
        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                // Reduced in place on the host; on CUDA in registers, then stored.
#if defined(__CUDA_ARCH__)
                auto reduced_inertia = context.articulated_inertia(body);
#else
                auto& reduced_inertia = context.articulated_inertia(body);
#endif
                const int parent = context.parent(body);
                const bool reduce = parent > 0;
                if (!backward_aba_position_only_body<FixedDimensions>(
                        context, body, reduced_inertia, reduce)) {
                    return false;
                }
                if (reduce) {
#if defined(__CUDA_ARCH__)
                    if constexpr (context_compact_articulated_scratch<Context>::value) {
                        context.add_articulated_inertia(parent,
                            reduced_inertia.transform_symmetric_to_parent(context.xup(body)));
                    } else {
                        context.set_articulated_inertia(body, reduced_inertia);
                        context.articulated_inertia(parent)
                            += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
                    }
#else
                    context.articulated_inertia(parent)
                        += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
#endif
                }
            }
            return true;
        } else {
            return exec.dag_bwd_checked(
                context,
                [&](int body) -> bool {
                    auto reduced_inertia = context.articulated_inertia(body);
                    const int parent = context.parent(body);
                    const bool reduce = parent > 0;
                    if (!backward_aba_position_only_body<FixedDimensions>(
                            context, body, reduced_inertia, reduce)) {
                        return false;
                    }
                    if (reduce) {
                        context.set_articulated_inertia(body,
                            reduced_inertia.transform_symmetric_to_parent(context.xup(body)));
                    }
                    return true;
                },
                [&](int body) {
                    const int parent = context.parent(body);
                    if (parent > 0) {
                        if constexpr (context_compact_articulated_scratch<Context>::value) {
                            context.add_articulated_inertia(
                                parent, context.articulated_inertia(body));
                        } else {
                            context.articulated_inertia(parent)
                                += context.articulated_inertia(body);
                        }
                    }
                });
        }
    }

    // D^-1 (dim x dim), explicit. The 1-DoF case already has it as a scalar;
    // the multi-DoF case inverts the Cholesky factor backward_aba() left
    // behind (detail::cholesky_inverse: L^-1, then L^-T L^-1).
    // N as in reduce_joint_inertia (aba.hpp): the dimension when N > 0, `dimension` otherwise.
    template <int N = 0, class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void joint_space_inverse(
        Context& context, int body, int runtime_dimension, typename Context::value_type Dinv[6][6])
    {
        using T = typename Context::value_type;
        const int dimension = N > 0 ? N : runtime_dimension;
        if (dimension == 1) {
            Dinv[0][0] = context.articulated_D_inverse_scalar(body);
            return;
        }
        T factor[36] { };
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column <= row; ++column) {
                factor[row * 6 + column] = context.articulated_D_factor(body, row, column);
            }
        }
        detail::cholesky_inverse<N>(factor, dimension, Dinv);
    }

    // Featherstone RBDA (2nd ed.) Table 6.5: the joint-space inertia matrix's
    // inverse, computed directly from the same articulated-inertia quantities
    // ABA's own backward pass produces - never a dense factorization or solve
    // against the assembled nv x nv mass matrix M. The column passes run
    // in the WORLD frame, so no per-(body, column) frame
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
    //   pass injects each body's ancestor correction, carrying one row of nv
    //   forces per body from parent to children (inverse_mass_matrix_fcrb,
    //   rows shared between bodies that are never live at once: see
    //   SubtreeColumns::carry_slot). Zero-DoF bodies pass their parent's state
    //   through unchanged.
    //
    // The result is written as an upper triangle and mirrored once at the end.
    //
    // Preconditions: the caller has already run initialize_aba() + a
    // successful backward_aba() on `context` (inverse_mass_matrix.hpp's
    // public wrapper does this with tau/velocity/external-force held at
    // zero, since Minv is purely a function of q, like CRBA's M).
    // World-frame per-body quantities shared by pass 2 and pass 3 (on top of
    // compute_world_frame's transforms and S_w): U_w (world-frame U) and
    // U_w Dinv, each per own velocity coordinate.
    // With everything in the world frame neither pass needs a per-(body,
    // column) frame transform - only dot products and adds.
    // Also writes each body's D^-1 as its diagonal block of Minv, which pass 2 reads back.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void minv_prepare_world(
        Context& context, typename Context::scalar_type* Minv, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        exec.par_for(context.body_count(), [&](int body) {
            const int joint_dimension = context.joint_dimension(body);
            if (joint_dimension == 0) {
                return;
            }
            const int vi = context.velocity_index(body);
            if (joint_dimension == 1) {
                const T dinv = context.articulated_D_inverse_scalar(body);
                context.minv_entry(Minv, vi, vi) = dinv;
                if (context.parent(body) <= 0) {
                    return;
                }
                const auto& world = context.minv_world_transform(body);
                const auto uw = world.apply_force_to_parent(context.articulated_U(body, 0));
                context.minv_world_u(vi) = uw;
                context.minv_world_udinv(vi) = uw * dinv;
            } else if constexpr (detail::context_has_multi_dof<Context>::value) {
                detail::with_multi_dof_dimension(joint_dimension, [&](auto dim_tag) {
                    constexpr int N = decltype(dim_tag)::value;
                    const int dim = N > 0 ? N : joint_dimension;
                    detail::cholesky_inverse_to_accessor<N, T>(
                        dim,
                        [&](int r, int c) { return context.articulated_D_factor(body, r, c); },
                        [&](int r, int c, T v) { context.minv_entry(Minv, vi + r, vi + c) = v; });
                });
                if (context.parent(body) <= 0) {
                    return;
                }
                const auto& world = context.minv_world_transform(body);
                for (int row = 0; row < joint_dimension; ++row) {
                    context.minv_world_u(vi + row)
                        = world.apply_force_to_parent(context.articulated_U(body, row));
                }
                for (int row = 0; row < joint_dimension; ++row) {
                    SpatialForce<T> udinv { };
                    for (int column = 0; column < joint_dimension; ++column) {
                        add_scaled_force(udinv, context.minv_world_u(vi + column),
                            context.minv_entry(Minv, vi + column, vi + row));
                    }
                    context.minv_world_udinv(vi + row) = udinv;
                }
            }
        });
        exec.sync();
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void minv_pass2_body(
        Context& context, typename Context::scalar_type* Minv, int body)
    {
        using T = typename Context::value_type;
        const int joint_dimension = context.joint_dimension(body);
        const int vi = context.velocity_index(body);

        if (joint_dimension > 0) {
            const bool propagate = context.parent(body) > 0;
            const int column_begin = context.crba_subtree_column_begin(body);
            const int column_end = context.crba_subtree_column_end(body);
            for (int column = 0; propagate && column < joint_dimension; ++column) {
                context.crba_subtree_force(body, column) = context.minv_world_udinv(vi + column);
            }
            if (column_begin + joint_dimension < column_end) {
                if (joint_dimension == 1) {
                    const SpatialMotion<T> sdinv
                        = context.world_subspace(vi) * context.minv_entry(Minv, vi, vi);
                    for (int column_index = column_begin + 1; column_index < column_end;
                        ++column_index) {
                        const int global_column = context.crba_subtree_column(column_index);
                        const int local = column_index - column_begin;
                        const auto fcrb_from_children = context.crba_subtree_force(body, local);
                        const T value = -motion_force_dot(sdinv, fcrb_from_children);
                        context.minv_entry(Minv, vi, global_column) = value;
                        if (propagate) {
                            SpatialForce<T> updated = fcrb_from_children;
                            add_scaled_force(updated, context.minv_world_u(vi), value);
                            context.crba_subtree_force(body, local) = updated;
                        }
                    }
                } else if constexpr (detail::context_has_multi_dof<Context>::value) {
                    detail::with_multi_dof_dimension(joint_dimension, [&](auto dim_tag) {
                        constexpr int N = decltype(dim_tag)::value;
                        constexpr int cap = N > 0 ? N : 6;
                        const int dim = N > 0 ? N : joint_dimension;
                        if (!propagate) {
                            // Root multi-DoF (floating base): compute one world-space
                            // S * Dinv column at a time in registers (no 6-motion stack array,
                            // reads the dim x dim diagonal block once, and writes Minv rows
                            // contiguously without aliasing reloads).
                            for (int row = 0; row < dim; ++row) {
                                SpatialMotion<T> sdinv_row { };
                                for (int col = 0; col < dim; ++col) {
                                    sdinv_row += context.world_subspace(vi + col)
                                        * context.minv_entry(Minv, vi + col, vi + row);
                                }
                                for (int column_index = column_begin + dim;
                                    column_index < column_end; ++column_index) {
                                    const int global_column
                                        = context.crba_subtree_column(column_index);
                                    const int local = column_index - column_begin;
                                    const T value = -motion_force_dot(
                                        sdinv_row, context.crba_subtree_force(body, local));
                                    context.minv_entry(Minv, vi + row, global_column) = value;
                                }
                            }
                        } else {
                            for (int column_index = column_begin + dim; column_index < column_end;
                                ++column_index) {
                                const int global_column = context.crba_subtree_column(column_index);
                                const int local = column_index - column_begin;
                                const auto fcrb_from_children
                                    = context.crba_subtree_force(body, local);
                                T s_dot_f[cap];
                                for (int col = 0; col < dim; ++col) {
                                    s_dot_f[col] = motion_force_dot(
                                        context.world_subspace(vi + col), fcrb_from_children);
                                }
                                SpatialForce<T> update { };
                                for (int row = 0; row < dim; ++row) {
                                    T dot_sum = T(0);
                                    for (int col = 0; col < dim; ++col) {
                                        dot_sum += s_dot_f[col]
                                            * context.minv_entry(Minv, vi + col, vi + row);
                                    }
                                    const T value = -dot_sum;
                                    context.minv_entry(Minv, vi + row, global_column) = value;
                                    add_scaled_force(
                                        update, context.minv_world_u(vi + row), value);
                                }
                                context.crba_subtree_force(body, local) += update;
                            }
                        }
                    });
                }
            }
        }

        const int parent = context.parent(body);
        if (parent > 0) {
            const int count = context.crba_subtree_column_end(body)
                - context.crba_subtree_column_begin(body);
            const int target_offset = context.crba_subtree_child_offset(body);
            for (int local = 0; local < count; ++local) {
                context.crba_subtree_force(parent, target_offset + local)
                    += context.crba_subtree_force(body, local);
            }
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void minv_pass2(
        Context& context, typename Context::scalar_type* Minv, const Exec& exec = { })
    {
        using T = typename Context::value_type;

        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                minv_pass2_body(context, Minv, body);
            }
        } else {
            // Flat (body, local_col) level-parallel backward sweep: every descendant column
            // of every body at the current tree depth runs in parallel, writing directly to
            // its disjoint parent slice in one pass with a single barrier per level.
            const auto& sched = context.tree_schedule();
            const int num_levels = sched.num_levels;
            const std::int32_t* const level_offsets = sched.minv_pass2_level_offsets;
            const std::int32_t* const pass2_body = sched.minv_pass2_body;
            const std::int32_t* const pass2_local = sched.minv_pass2_local;
            for (int level = num_levels - 1; level >= 0; --level) {
                const int begin = level_offsets[level];
                const int end = level_offsets[level + 1];
                const int count = end - begin;
                if (count == 0) {
                    continue;
                }
                exec.par_for(count, [&](int idx) {
                    const int body = pass2_body[begin + idx];
                    const int local = pass2_local[begin + idx];
                    const int joint_dimension = context.joint_dimension(body);
                    const int parent = context.parent(body);
                    const bool propagate = parent > 0;
                    if (local < joint_dimension) {
                        if (propagate) {
                            const int vi = context.velocity_index(body);
                            const int target_offset = context.crba_subtree_child_offset(body);
                            context.crba_subtree_force(parent, target_offset + local)
                                = context.minv_world_udinv(vi + local);
                        }
                        return;
                    }
                    SpatialForce<T> f = context.crba_subtree_force(body, local);
                    if (joint_dimension > 0) {
                        const int vi = context.velocity_index(body);
                        const int column_begin = context.crba_subtree_column_begin(body);
                        const int global_column
                            = context.crba_subtree_column(column_begin + local);
                        if (joint_dimension == 1) {
                            const T value = -motion_force_dot(context.world_subspace(vi), f)
                                * context.minv_entry(Minv, vi, vi);
                            context.minv_entry(Minv, vi, global_column) = value;
                            if (propagate) {
                                add_scaled_force(f, context.minv_world_u(vi), value);
                            }
                        } else if constexpr (detail::context_has_multi_dof<Context>::value) {
                            detail::with_multi_dof_dimension(joint_dimension, [&](auto dim_tag) {
                                constexpr int N = decltype(dim_tag)::value;
                                constexpr int cap = N > 0 ? N : 6;
                                const int dim = N > 0 ? N : joint_dimension;
                                T s_dot_f[cap];
                                for (int col = 0; col < dim; ++col) {
                                    s_dot_f[col]
                                        = motion_force_dot(context.world_subspace(vi + col), f);
                                }
                                SpatialForce<T> update { };
                                for (int row = 0; row < dim; ++row) {
                                    T dot_sum = T(0);
                                    for (int col = 0; col < dim; ++col) {
                                        dot_sum += s_dot_f[col]
                                            * context.minv_entry(Minv, vi + col, vi + row);
                                    }
                                    const T value = -dot_sum;
                                    context.minv_entry(Minv, vi + row, global_column) = value;
                                    if (propagate) {
                                        add_scaled_force(
                                            update, context.minv_world_u(vi + row), value);
                                    }
                                }
                                if (propagate) {
                                    f += update;
                                }
                            });
                        }
                    }
                    if (propagate) {
                        const int target_offset = context.crba_subtree_child_offset(body);
                        context.crba_subtree_force(parent, target_offset + local) = f;
                    }
                });
                exec.sync();
            }
        }
    }

    // Pass 3 (root -> leaf): pass 2 alone only accounts for each body's own
    // subtree; a body's Minv rows are still missing the correction from its
    // ANCESTORS. Unlike M, Minv has fill-in between bodies that are not
    // ancestor/descendant (e.g. siblings), so this pass sweeps every column
    // at or after the body's own block (each unordered pair is corrected from
    // the lower-indexed side only) and writes the upper triangle;
    // fill_inverse_mass_matrix mirrors it at the end. Everything is in the
    // world frame (see minv_prepare_world): the per-column state is
    // F_i = sum over ancestors-or-self of S_w * Minv[rows, col] and the
    // correction for body i's rows is <F_parent(col), U_w Dinv>. Body 0 is the
    // fixed "universe" (see Model::add_root): `parent > 0` means "has a real
    // ancestor joint".
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void minv_pass3(
        Context& context, typename Context::scalar_type* Minv, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        const int nv = context.velocity_dimension();

        if constexpr (Exec::is_serial) {
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                const int dimension = context.joint_dimension(body);
                const bool has_ancestor = parent > 0;
                const int column_begin = context.crba_subtree_column_begin(body);
                const int column_end = context.crba_subtree_column_end(body);
                const bool has_descendant_dofs = column_end - column_begin > dimension;

                if (dimension == 0) {
                    if (body == 0 || !has_descendant_dofs) {
                        continue;
                    }
                    for (int column = 0; column < nv; ++column) {
                        context.minv_fcrb(body, column)
                            = has_ancestor ? context.minv_fcrb(parent, column) : SpatialForce<T> { };
                    }
                    continue;
                }

                if (!has_ancestor && !has_descendant_dofs) {
                    continue;
                }

                const int vi = context.velocity_index(body);
                detail::with_joint_dimension_for<detail::context_has_multi_dof<Context>::value>(
                    dimension, [&](auto fixed) {
                        constexpr int N = decltype(fixed)::value;
                        const int rows = N > 0 ? N : dimension;
                        for (int global_column = vi; global_column < nv; ++global_column) {
                            SpatialForce<T> carried { };
                            if (has_ancestor) {
                                carried = context.minv_fcrb(parent, global_column);
                                const SpatialMotion<T> parent_motion { carried.torque,
                                    carried.force };
                                for (int row = 0; row < rows; ++row) {
                                    context.minv_entry(Minv, vi + row, global_column)
                                        -= motion_force_dot(
                                            parent_motion, context.minv_world_udinv(vi + row));
                                }
                            }
                            if (has_descendant_dofs) {
                                SpatialMotion<T> value { carried.torque, carried.force };
                                for (int row = 0; row < rows; ++row) {
                                    value += context.world_subspace(vi + row)
                                        * context.minv_entry(Minv, vi + row, global_column);
                                }
                                context.minv_fcrb(body, global_column)
                                    = SpatialForce<T> { value.angular, value.linear };
                            }
                        }
                    });
            }
        } else {
            // Level-parallel root -> leaf pass using ping-pong level slots:
            // one barrier per tree level (~10 on TALOS instead of 50), flattening
            // (body_in_level, global_column) across the entire warp/block.
            exec.for_each_level_fwd(
                context, [&](int begin, int end, const std::int32_t* nodes) {
                    const int width = end - begin;
                    exec.par_for(width * nv, [&](int idx) {
                        const int body = nodes[begin + idx / nv];
                        const int global_column = idx % nv;
                        const int parent = context.parent(body);
                        const int dimension = context.joint_dimension(body);
                        const bool has_ancestor = parent > 0;
                        const int column_begin = context.crba_subtree_column_begin(body);
                        const int column_end = context.crba_subtree_column_end(body);
                        const bool has_descendant_dofs = column_end - column_begin > dimension;

                        if (dimension == 0) {
                            if (body == 0 || !has_descendant_dofs) {
                                return;
                            }
                            context.minv_fcrb_level(body, global_column) = has_ancestor
                                ? context.minv_fcrb_level(parent, global_column)
                                : SpatialForce<T> { };
                            return;
                        }

                        if (!has_ancestor && !has_descendant_dofs) {
                            return;
                        }

                        const int vi = context.velocity_index(body);
                        if (global_column < vi) {
                            return;
                        }

                        SpatialForce<T> carried { };
                        if (has_ancestor) {
                            carried = context.minv_fcrb_level(parent, global_column);
                            const SpatialMotion<T> parent_motion { carried.torque, carried.force };
                            for (int row = 0; row < dimension; ++row) {
                                context.minv_entry(Minv, vi + row, global_column)
                                    -= motion_force_dot(
                                        parent_motion, context.minv_world_udinv(vi + row));
                            }
                        }
                        if (has_descendant_dofs) {
                            SpatialMotion<T> value { carried.torque, carried.force };
                            for (int row = 0; row < dimension; ++row) {
                                value += context.world_subspace(vi + row)
                                    * context.minv_entry(Minv, vi + row, global_column);
                            }
                            context.minv_fcrb_level(body, global_column)
                                = SpatialForce<T> { value.angular, value.linear };
                        }
                    });
                    exec.sync();
                });
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void fill_inverse_mass_matrix(Context& context,
        typename Context::scalar_type* Minv, bool world_frame_ready = false,
        const Exec& exec = { })
    {
        using T = typename Context::value_type;
        const int nv = context.velocity_dimension();
        if constexpr (Exec::is_serial) {
            context.minv_clear(Minv);
            context.clear_crba_subtree_forces();
        } else {
            exec.par_for(nv * nv,
                [&](int idx) { context.minv_entry(Minv, idx / nv, idx % nv) = T(0); });
            exec.par_for(context.crba_subtree_total(),
                [&](int idx) { context.clear_crba_subtree_force_at(idx); });
            exec.sync();
        }
        if (!world_frame_ready) {
            compute_world_frame(context, exec);
        }
        minv_prepare_world(context, Minv, exec);
        minv_pass2(context, Minv, exec);
        minv_pass3(context, Minv, exec);
        if constexpr (Exec::is_serial) {
            for (int row = 0; row < nv; ++row) {
                for (int column = row + 1; column < nv; ++column) {
                    context.minv_entry(Minv, column, row) = context.minv_entry(Minv, row, column);
                }
            }
        } else {
            exec.par_for(nv * nv, [&](int idx) {
                const int row = idx / nv;
                const int column = idx % nv;
                if (column > row) {
                    context.minv_entry(Minv, column, row) = context.minv_entry(Minv, row, column);
                }
            });
            exec.sync();
        }
        if (exec.is_leader()) {
            context.minv_finish(Minv);
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD bool inverse_mass_matrix(
        Context& context, typename Context::scalar_type* Minv, const Exec& exec = { })
    {
        initialize_aba_position_only(context, exec);
        if (!backward_aba_position_only(context, exec)) {
            return false;
        }
        fill_inverse_mass_matrix(context, Minv, false, exec);
        return true;
    }

} // namespace articulus::detail::algorithm_core
