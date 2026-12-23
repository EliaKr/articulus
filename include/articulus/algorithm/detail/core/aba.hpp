#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/detail/core/dynamics_context_helpers.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    template <class T> ARTICULUS_HD T force_component(const SpatialForce<T>& force, int row)
    {
        return row < 3 ? force.torque[row] : force.force[row - 3];
    }

    template <class T>
    ARTICULUS_HD void add_scaled_force(
        SpatialForce<T>& target, const SpatialForce<T>& value, T scale)
    {
        target.torque += value.torque * scale;
        target.force += value.force * scale;
    }

    template <class Context, class = void>
    struct context_compact_articulated_scratch : std::false_type
    {
    };
    template <class Context>
    struct context_compact_articulated_scratch<Context,
        std::void_t<decltype(Context::compact_block_scratch)>>
        : std::bool_constant<Context::compact_block_scratch>
    {
    };

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void initialize_aba(Context& context, const Exec& exec = { })
    {
        if (exec.is_leader()) {
            contact_wrenches_hook(context);
        }
        exec.sync();
        if constexpr (context_compact_articulated_scratch<Context>::value) {
            // Consume v for every body before writing articulated_inertia so plain-ABA shared
            // scratch can overlay articulated_inertia onto v once v is dead.
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const auto velocity = context.velocity(body);
                auto bias = cross_force(velocity, context.inertia(body).momentum(velocity));
                const auto external = context.external_force(body);
                bias.torque -= external.torque;
                bias.force -= external.force;
                context.set_articulated_bias(body, bias);
                context.reset_aba_joint(body);
            });
            exec.sync();
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                context.set_articulated_inertia(body, context.inertia_matrix(body));
            });
            exec.sync();
        } else {
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const auto velocity = context.velocity(body);
                auto bias = cross_force(velocity, context.inertia(body).momentum(velocity));
                const auto external = context.external_force(body);
                bias.torque -= external.torque;
                bias.force -= external.force;
                context.set_articulated_inertia(body, context.inertia_matrix(body));
                context.set_articulated_bias(body, bias);
                context.reset_aba_joint(body);
            });
            exec.sync();
        }
    }

    // A multi-DOF joint's inertia part of backward_aba: computes its U columns, assembles the
    // lower triangle of D directly into context.articulated_D_factor, factors in-place, and
    // (when reduce == true, i.e. non-root multi-DoF joints) subtracts W^T W with L W = U^T using
    // forward-substitution column vectors instead of 6x6 stack temporaries (joint_inertia[36],
    // factor[36], W[6][6]). Shared across scalar, SIMD, and CUDA backends.
    template <class Context>
    ARTICULUS_HD ARTICULUS_DEVICE_FORCEINLINE bool reduce_joint_inertia(Context& context, int body,
        SpatialMatrix6<typename Context::value_type>& reduced_inertia, bool reduce = true)
    {
        using value_type = typename Context::value_type;
        const int dimension = context.joint_dimension(body);
        const auto get_d = [&](int r, int c) { return context.articulated_D_factor(body, r, c); };
        const auto set_d
            = [&](int r, int c, value_type v) { context.set_articulated_D_factor(body, r, c, v); };

        auto assemble_and_factor = [&](auto dim_tag) -> bool {
            constexpr int N = decltype(dim_tag)::value;
            const int dim = N > 0 ? N : dimension;
            if constexpr (N == 6 && !context_compact_articulated_scratch<Context>::value) {
                // Factor the 21-entry packed lower triangle in registers/L1 when
                // articulated_D_factor lives in strided global memory (CUDA ThreadPerItem) or
                // host workspace, cutting ~154 strided global accesses down to 21 writes while
                // keeping compile-time-indexed scalarization (no 6x6 local stack spills).
                value_type packed[21];
                const auto tri = [](int r, int c) { return (r * (r + 1)) / 2 + c; };
                for (int column = 0; column < 6; ++column) {
                    const auto U = inertia_mul_typed(context.subspace_kind(body, column),
                        context.articulated_inertia(body), context.joint_subspace(body, column));
                    context.set_articulated_U(body, column, U);
                    for (int row = column; row < 6; ++row) {
                        value_type entry = motion_force_dot_typed(
                            context.subspace_kind(body, row), context.joint_subspace(body, row), U);
                        if (row == column) {
                            entry += context.joint_armature(body, column);
                        }
                        packed[tri(row, column)] = entry;
                    }
                }
                const auto get_p = [&](int r, int c) { return packed[tri(r, c)]; };
                const auto set_p = [&](int r, int c, value_type v) {
                    if (r >= c) {
                        packed[tri(r, c)] = v;
                    }
                };
                if (!context.template factor_joint_matrix_in_place<6>(body, 6, get_p, set_p)) {
                    context.handle_aba_failure(body);
                    return false;
                }
                for (int column = 0; column < 6; ++column) {
                    for (int row = column; row < 6; ++row) {
                        context.set_articulated_D_factor(
                            body, row, column, packed[tri(row, column)]);
                    }
                }
                return true;
            } else {
                // Typed products: a free-flyer's or a spherical joint's columns are angular or
                // linear.
                for (int column = 0; column < dim; ++column) {
                    const auto U = [&]() {
                        if constexpr (context_compact_articulated_scratch<Context>::value) {
                            return inertia_mul_typed(context.subspace_kind(body, column),
                                reduced_inertia, context.joint_subspace(body, column));
                        } else {
                            return inertia_mul_typed(context.subspace_kind(body, column),
                                context.articulated_inertia(body),
                                context.joint_subspace(body, column));
                        }
                    }();
                    context.set_articulated_U(body, column, U);
                    for (int row = column; row < dim; ++row) {
                        value_type entry = motion_force_dot_typed(
                            context.subspace_kind(body, row), context.joint_subspace(body, row), U);
                        if (row == column) {
                            entry += context.joint_armature(body, column);
                        }
                        context.set_articulated_D_factor(body, row, column, entry);
                    }
                }
                if (!context.template factor_joint_matrix_in_place<N>(body, dim, get_d, set_d)) {
                    context.handle_aba_failure(body);
                    return false;
                }
                return true;
            }
        };

        if (!detail::with_multi_dof_dimension(dimension, assemble_and_factor)) {
            return false;
        }
        if (!reduce) {
            return true;
        }

        // Subtract W^T W with L W = U^T (symmetric PSD by construction, condition sqrt(cond(D))),
        // solving two 6-element columns at a time so no 6x6 W matrix sits on the stack.
        value_type inverse_diagonal[6] { };
        for (int row = 0; row < dimension; ++row) {
            inverse_diagonal[row] = value_type(1) / get_d(row, row);
        }
        for (int column = 0; column < 6; ++column) {
            value_type w_col[6] { };
            for (int row = 0; row < dimension; ++row) {
                w_col[row] = force_component(context.articulated_U(body, row), column);
            }
            detail::cholesky_forward_solve_in_place(dimension, get_d, inverse_diagonal, w_col);
            value_type diag_corr { };
            for (int k = 0; k < dimension; ++k) {
                diag_corr += w_col[k] * w_col[k];
            }
            reduced_inertia(column, column) -= diag_corr;
            for (int other = column + 1; other < 6; ++other) {
                value_type w_other[6] { };
                for (int row = 0; row < dimension; ++row) {
                    w_other[row] = force_component(context.articulated_U(body, row), other);
                }
                detail::cholesky_forward_solve_in_place(
                    dimension, get_d, inverse_diagonal, w_other);
                value_type corr { };
                for (int k = 0; k < dimension; ++k) {
                    corr += w_col[k] * w_other[k];
                }
                reduced_inertia(column, other) -= corr;
                reduced_inertia(other, column) -= corr;
            }
        }
        return true;
    }

    // A multi-DOF joint's part of backward_aba: reduce_joint_inertia, then u and the reduced bias.
    template <class Context>
    ARTICULUS_HD ARTICULUS_DEVICE_FORCEINLINE bool backward_aba_joint(Context& context, int body,
        SpatialMatrix6<typename Context::value_type>& reduced_inertia,
        SpatialForce<typename Context::value_type>& reduced_bias, bool reduce = true)
    {
        using value_type = typename Context::value_type;
        if (!reduce_joint_inertia(context, body, reduced_inertia, reduce)) {
            return false;
        }
        const int dimension = context.joint_dimension(body);
        for (int column = 0; column < dimension; ++column) {
            const auto subspace = context.joint_subspace(body, column);
            const value_type bias = context.aba_torque(body, column)
                - motion_force_dot_typed(
                    context.subspace_kind(body, column), subspace, context.articulated_bias(body));
            context.set_articulated_u(body, column, bias);
        }
        if (!reduce) {
            return true;
        }
        reduced_bias = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
        value_type joint_bias[6] { };
        for (int column = 0; column < dimension; ++column) {
            joint_bias[column] = context.articulated_u(body, column);
        }
        detail::cholesky_solve_in_place(
            dimension, [&](int r, int c) { return context.articulated_D_factor(body, r, c); },
            joint_bias);
        for (int alpha = 0; alpha < dimension; ++alpha) {
            add_scaled_force(reduced_bias, context.articulated_U(body, alpha), joint_bias[alpha]);
        }
        return true;
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool backward_aba_reduce_body(Context& context, int body,
        SpatialMatrix6<typename Context::value_type>& reduced_inertia,
        SpatialForce<typename Context::value_type>& reduced_bias, bool propagate)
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
            const value_type bias = context.aba_torque(body, 0)
                - motion_force_dot_typed(kind, subspace, context.articulated_bias(body));
            context.set_articulated_u(body, 0, bias);
            if (propagate) {
                reduced_inertia.subtract_rank_one(U, inverse);
                reduced_bias
                    = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
                add_scaled_force(reduced_bias, U, inverse * bias);
            }
        } else if (dimension > 1) {
            if constexpr (detail::context_has_multi_dof<Context>::value) {
                if (!backward_aba_joint(context, body, reduced_inertia, reduced_bias, propagate)) {
                    return false;
                }
            }
        } else if (propagate) {
            reduced_bias = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
        }
        return true;
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD bool backward_aba(Context& context, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;

        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                const int parent = context.parent(body);
                const bool propagate = parent > 0;
                auto reduced_inertia = context.articulated_inertia(body);
                SpatialForce<value_type> reduced_bias;
                if (!backward_aba_reduce_body(
                        context, body, reduced_inertia, reduced_bias, propagate)) {
                    return false;
                }
                if (propagate) {
                    if constexpr (context_compact_articulated_scratch<Context>::value) {
                        context.add_articulated_inertia(parent,
                            reduced_inertia.transform_symmetric_to_parent(context.xup(body)));
                    } else {
                        context.set_articulated_inertia(body, reduced_inertia);
                        context.set_articulated_bias(body, reduced_bias);
                        context.articulated_inertia(parent)
                            += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
                    }
                    context.articulated_bias(parent)
                        += context.xup(body).apply_force_to_parent(reduced_bias);
                }
            }
            return true;
        } else {
            return exec.dag_bwd_checked(
                context,
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE -> bool {
                    const int parent = context.parent(body);
                    const bool propagate = parent > 0;
                    auto reduced_inertia = context.articulated_inertia(body);
                    SpatialForce<value_type> reduced_bias;
                    if (!backward_aba_reduce_body(
                            context, body, reduced_inertia, reduced_bias, propagate)) {
                        return false;
                    }
                    if (propagate) {
                        // Transform into parent frame in parallel across the level and stage in
                        // body's now-dead slot so the colored scatter pass only adds.
                        context.set_articulated_inertia(
                            body, reduced_inertia.transform_symmetric_to_parent(context.xup(body)));
                        context.set_articulated_bias(
                            body, context.xup(body).apply_force_to_parent(reduced_bias));
                    }
                    return true;
                },
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    const int parent = context.parent(body);
                    if (parent > 0) {
                        if constexpr (context_compact_articulated_scratch<Context>::value) {
                            context.add_articulated_inertia(
                                parent, context.articulated_inertia(body));
                        } else {
                            context.articulated_inertia(parent)
                                += context.articulated_inertia(body);
                        }
                        context.articulated_bias(parent) += context.articulated_bias(body);
                    }
                });
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_DEVICE_FORCEINLINE void forward_aba_multi_dof(
        Context& context, int body, int dimension)
    {
        using value_type = typename Context::value_type;
        detail::with_multi_dof_dimension(dimension, [&](auto dim_tag) {
            constexpr int N = decltype(dim_tag)::value;
            constexpr int cap = N > 0 ? N : 6;
            const int dim = N > 0 ? N : dimension;
            value_type solved[cap] { };
            for (int column = 0; column < dim; ++column) {
                solved[column] = context.articulated_u(body, column)
                    - motion_force_dot(
                        context.acceleration(body), context.articulated_U(body, column));
            }
            if constexpr (N == 6 && !context_compact_articulated_scratch<Context>::value) {
                value_type packed[21];
                const auto tri = [](int r, int c) { return (r * (r + 1)) / 2 + c; };
                for (int column = 0; column < 6; ++column) {
                    for (int row = column; row < 6; ++row) {
                        packed[tri(row, column)] = context.articulated_D_factor(body, row, column);
                    }
                }
                detail::cholesky_solve_in_place<6>(
                    6, [&](int r, int c) { return packed[tri(r, c)]; }, solved);
            } else {
                detail::cholesky_solve_in_place<N>(
                    dim, [&](int r, int c) { return context.articulated_D_factor(body, r, c); },
                    solved);
            }
            for (int column = 0; column < dim; ++column) {
                context.store_acceleration(body, column, solved[column]);
                context.acceleration(body) += context.joint_subspace(body, column) * solved[column];
            }
        });
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void forward_aba(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const Exec& exec = { })
    {
        using value_type = typename Context::value_type;

        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int parent = context.parent(body);
            const auto parent_acceleration
                = parent >= 0 ? context.acceleration(parent) : root_acceleration;
            context.acceleration(body)
                = context.xup(body).apply_motion(parent_acceleration) + context.c(body);

            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                return;
            }
            if constexpr (!detail::context_has_multi_dof<Context>::value) {
                const value_type rhs = context.articulated_u(body, 0)
                    - motion_force_dot(context.acceleration(body), context.articulated_U(body, 0));
                const value_type solved = context.articulated_D_inverse_scalar(body) * rhs;
                context.store_acceleration(body, 0, solved);
                context.acceleration(body) += context.joint_subspace(body, 0) * solved;
            } else if (dimension == 1) {
                const value_type rhs = context.articulated_u(body, 0)
                    - motion_force_dot(context.acceleration(body), context.articulated_U(body, 0));
                const value_type solved = context.articulated_D_inverse_scalar(body) * rhs;
                context.store_acceleration(body, 0, solved);
                context.acceleration(body) += context.joint_subspace(body, 0) * solved;
            } else {
                forward_aba_multi_dof(context, body, dimension);
            }
        });
    }

    // Failure contract, shared by every backend: a robot whose joint-space
    // inertia is not clearly positive (or not finite) ends with its whole
    // generalized-acceleration vector NaN, never stale or partly written, and
    // does not affect any other robot in a batch.
    //
    // A context reports a bad joint through valid_joint_inertia() and
    // factor_joint_matrix(). Returning false stops the pass and calls
    // handle_aba_failure() (one robot per thread: scalar and CUDA). A context
    // that runs several robots in lock-step (SIMD lanes) instead records the
    // failure per lane, returns true so the healthy lanes finish, and poisons
    // the failed lanes in finish_aba().
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void aba(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const Exec& exec = { })
    {
        initialize_aba(context, exec);
        if (backward_aba(context, exec)) {
            forward_aba(context, root_acceleration, exec);
        }
        if (exec.is_leader()) {
            context.finish_aba();
        }
    }

} // namespace articulus::detail::algorithm_core
