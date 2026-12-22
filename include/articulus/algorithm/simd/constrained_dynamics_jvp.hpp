#pragma once

// clang-format off
/**
 * @file constrained_dynamics_jvp.hpp
 * @brief Packed CPU SIMD tangents of the constrained dynamics and of the impulses: see
 * `articulus::constrained_aba_jvp` and `articulus::impulse_dynamics_jvp`, in the layouts of
 * `simd/constrained_dynamics.hpp`.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/constrained_aba_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/detail/direct_factors.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <cstdint>
#include <vector>

namespace articulus::simd
{

    namespace detail
    {

        // Align a Pack<T, Width> view inside `d.extra + offset`, after reserving enough space.
        template <class T, int Width>
        DirectFactors<T, Width> make_direct_factors_in_extra(const Model<T>& model,
            const ContactSet<T>& set, const Workspace<T, Width>& workspace, ConstraintBatch<T>& d,
            std::size_t offset)
        {
            const std::size_t align_bytes = alignof(Pack<T, Width>);
            std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(d.extra + offset);
            raw = (raw + align_bytes - 1) & ~(align_bytes - 1);
            return DirectFactors<T, Width>(
                model, set, workspace, reinterpret_cast<Pack<T, Width>*>(raw));
        }

        template <class T, int Width>
        std::size_t direct_jvp_extra_entries(const Model<T>& model, const ContactSet<T>& set,
            const Workspace<T, Width>& workspace, std::size_t base_extra)
        {
            const std::size_t align_elems = (alignof(Pack<T, Width>) + sizeof(T) - 1) / sizeof(T);
            return base_extra + align_elems
                + DirectFactors<T, Width>::packs(model, set, workspace)
                * static_cast<std::size_t>(Width);
        }

        // The direct solves of a tangent reusing the forward pass's compact factors `kept`
        // (living inside `d.extra`, using `d.workers` as scalar fallback scratch without resizing
        // `workspace.constraint_dense`): `rhs(context, block, packed_robot, R, Rc)` writes the
        // right-hand side's coordinates into R (batch layout) and its contact rows into Rc; then
        // each robot's x and y go to x_out and y_out.
        template <class T, int Width, class Rhs>
        void direct_tangent(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const T* references, const ConstraintExternal<T>& external, ConstraintBatch<T>& d,
            const DirectFactors<T, Width>& kept, T* x_out, T* y_out, Rhs&& rhs)
        {
            T* R = d.extra + 2 * d.B;
            T* Rc = workspace.constraint_values(1, set.force_dimension());
            constraint_run(model, workspace, set, settings, q, references, false, external,
                [&](auto& context, auto& block, int packed_robot) {
                    rhs(context, block, packed_robot, R, Rc);
                });
            direct_solve_from_factors(model, workspace, set, settings, kept, R, Rc, T(1), false,
                x_out, true, y_out, T(1), d.workers);
        }

        // For any robot whose kept direct factors are rank-deficient, add the null-space tangent
        // dlambda += T_c^-T (I - P_f) ((dJ_f) u - (d T_c^T) lambda*). Reuses `d.extra + 2 * d.B`
        // (B * nv), `workspace.constraint_values(1, m)`, and `d.workers` without resizing
        // `workspace.constraint_dense`.
        template <class T, int Width>
        void direct_add_redundant_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const DirectFactors<T, Width>& kept, ConstraintBatch<T>& d, const T* lambda,
            const T* dq, T* dlambda, const ParameterTangents<T>* param_tangents = nullptr,
            int group_count = 1, int group_index = 0)
        {
            const bool has_pl = param_tangents != nullptr && param_tangents->has_placement();
            if (dlambda == nullptr || (dq == nullptr && !has_pl)
                || !direct_factors_have_fallback(kept)) {
                return;
            }
            const int nv = model.nv(), m = set.force_dimension();
            const std::size_t B = d.B, N = d.N, K = d.K;
            const std::size_t stride = d.dense + 2 * N + 2 * K;
            T* U = d.extra + 2 * B;
            std::fill(U, U + B * N, T(0));
            const ModelView<T> mview = model.view();
            const ContactSetView<T> cview = set.view();
            std::atomic<bool> any_singular { false };
            workspace.parallel_for_dynamic(kept.groups, [&](int pack, int worker) {
                const T* flag_scalars = reinterpret_cast<const T*>(kept.active_group(pack));
                if (!(static_cast<int>(flag_scalars[0]) & 1)) {
                    return;
                }
                const int base = pack * Width;
                T* own = d.workers + static_cast<std::size_t>(worker) * stride;
                T* vec = own + d.dense;
                for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                    const std::size_t robot = static_cast<std::size_t>(base + lane);
                    auto direct = load_direct_robot_from_factors(
                        kept, mview, cview, settings, pack, lane, own);
                    if (!articulus::detail::direct_singular(direct)) {
                        continue;
                    }
                    any_singular.store(true, std::memory_order_relaxed);
                    gather(lambda, K, robot, vec);
                    articulus::detail::direct_multiplier_lift(direct, vec, vec + K);
                    scatter(U, N, robot, vec + K);
                }
            });
            if (!any_singular.load(std::memory_order_relaxed)) {
                return;
            }
            T* t_batch = workspace.constraint_values(1, m);
            constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                false, ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                    const T* pack_u = block.input(U, nv);
                    context.dq_input = dq != nullptr ? block.input(dq, nv) : nullptr;
                    context.param_tangents = param_tangents;
                    context.tangent_group_count = group_count;
                    context.tangent_group_index = group_index;
                    articulus::detail::algorithm_core::redundant_multiplier_local_tangent(
                        context, pack_u, lambda, t_batch);
                });
            workspace.parallel_for_dynamic(kept.groups, [&](int pack, int worker) {
                const T* flag_scalars = reinterpret_cast<const T*>(kept.active_group(pack));
                if (!(static_cast<int>(flag_scalars[0]) & 1)) {
                    return;
                }
                const int base = pack * Width;
                T* own = d.workers + static_cast<std::size_t>(worker) * stride;
                T* vec = own + d.dense;
                for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                    const std::size_t robot = static_cast<std::size_t>(base + lane);
                    auto direct = load_direct_robot_from_factors(
                        kept, mview, cview, settings, pack, lane, own);
                    if (!articulus::detail::direct_singular(direct)) {
                        continue;
                    }
                    gather(t_batch, K, robot, vec);
                    gather(dlambda, K, robot, vec + K);
                    articulus::detail::direct_combine_range_and_nullspace(direct, vec + K, vec, 1);
                    scatter(dlambda, K, robot, vec + K, false);
                }
            });
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_aba_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
            const T* references, const ConstraintExternal<T>& external = { },
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (param_tangents != nullptr) {
                validate_simd_parameter_tangents(model, workspace, *param_tangents, true);
            }
#endif
            const int nv = model.nv(), m = set.force_dimension();
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
                if (B == 0) {
                    return { };
                }
                const std::size_t base_extra = 2 * B + B * static_cast<std::size_t>(nv);
                auto d = constraint_batch(model, workspace, set, q,
                    direct_jvp_extra_entries(model, set, workspace, base_extra));
                auto kept = make_direct_factors_in_extra(model, set, workspace, d, base_extra);
                const ConstraintResult<T> result = direct_run_keep_factors(model, workspace, set,
                    settings, q, references, external, d, kept, a, true, static_cast<T*>(nullptr),
                    lambda, [&](auto& context, auto& block, int packed_robot, T* r) {
                        context.v_input = block.input(v, nv);
                        context.tau_input = block.input(tau, nv);
                        T* pack_a = block.output(nv);
                        context.acceleration_output = pack_a;
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::constraint_free_dynamics(
                            context, workspace.root_acceleration(packed_robot), settings, r);
                        block.store(pack_a, a, nv);
                    });
                std::fill(da, da + B * static_cast<std::size_t>(nv), T(0));
                direct_tangent(model, workspace, set, settings, q, references, external, d, kept,
                    da, dlambda, [&](auto& context, auto& block, int packed_robot, T* R, T* Rc) {
                        context.v_input = block.input(v, nv);
                        const T* pack_a = block.input(a, nv);
                        context.dq_input = dq != nullptr ? block.input(dq, nv) : nullptr;
                        context.dv_input = dv != nullptr ? block.input(dv, nv) : nullptr;
                        context.param_tangents = param_tangents;
                        const T* pack_dtau = dtau != nullptr ? block.input(dtau, nv) : nullptr;
                        T* scratch_tau = block.output(nv);
                        T* rhs = block.output(nv);
                        articulus::detail::algorithm_core::contact_world_transforms(context);
                        articulus::detail::algorithm_core::constrained_aba_tangent_rhs(context,
                            workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                            pack_dtau, scratch_tau, rhs, workspace.constraint_values(0, m), Rc);
                        block.store(rhs, R, nv);
                    });
                direct_add_redundant_jvp(model, workspace, set, settings, q, kept, d, lambda, dq,
                    dlambda, param_tangents);
                return result;
            }
            const std::size_t B_rec = static_cast<std::size_t>(workspace.batch_size());
            workspace.reserve_constraints(set.size(), m);
            T* delta_buf = settings.warm_start ? workspace.constraint_values(4, m) : nullptr;
            if (settings.warm_start) {
                std::copy(lambda, lambda + B_rec * static_cast<std::size_t>(m), delta_buf);
            }
            return constraint_run(model, workspace, set, settings, q, references, false, external,
                [&](auto& context, auto& block, int packed_robot) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    const T* pack_dq = dq != nullptr ? block.input(dq, nv) : nullptr;
                    const T* pack_dv = dv != nullptr ? block.input(dv, nv) : nullptr;
                    const T* pack_dtau = dtau != nullptr ? block.input(dtau, nv) : nullptr;
                    T* pack_a = block.output(nv);
                    T* pack_da = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* rhs = block.output(nv);
                    context.acceleration_output = pack_a;
                    const auto root = workspace.root_acceleration(packed_robot);
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::constrained_aba(
                            context, root, settings, pack_a, lambda));
                    if (settings.warm_start) {
                        const int base = packed_robot * Width;
                        for (int lane = 0; lane < Width && base + lane < static_cast<int>(B_rec);
                            ++lane) {
                            const std::size_t off = static_cast<std::size_t>(base + lane)
                                * static_cast<std::size_t>(m);
                            for (int c = 0; c < m; ++c) {
                                delta_buf[off + c] = lambda[off + c] - delta_buf[off + c];
                            }
                        }
                    }
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.param_tangents = param_tangents;
                    articulus::detail::algorithm_core::constrained_aba_tangent(context, root,
                        settings, pack_a, lambda, pack_dtau, scratch_tau, rhs,
                        workspace.constraint_values(0, m), workspace.constraint_values(1, m),
                        pack_da, dlambda, delta_buf);
                    context.poison(pack_a);
                    context.poison(pack_da);
                    block.store(pack_a, a, nv);
                    block.store(pack_da, da, nv);
                });
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* dq, const T* dv, const ConstraintSettings<T>& settings,
            T* v_plus, T* impulse, T* dv_plus, T* dimpulse,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_restitution(
                restitution, "simd::impulse_dynamics_jvp: restitution");
            if (param_tangents != nullptr) {
                validate_simd_parameter_tangents(model, workspace, *param_tangents, false);
            }
#endif
            const int nv = model.nv(), m = set.force_dimension();
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
                if (B == 0) {
                    return { };
                }
                const std::size_t count = B * static_cast<std::size_t>(nv);
                const std::size_t base_extra = 2 * B + count;
                auto d = constraint_batch(model, workspace, set, q,
                    direct_jvp_extra_entries(model, set, workspace, base_extra));
                auto kept = make_direct_factors_in_extra(model, set, workspace, d, base_extra);
                std::copy(v, v + count, v_plus);
                const ConstraintResult<T> result = direct_run_keep_factors(model, workspace, set,
                    settings, q, static_cast<const T*>(nullptr), ConstraintExternal<T> { }, d, kept,
                    v_plus, true, static_cast<T*>(nullptr), impulse,
                    [&](auto& context, auto& block, int, T* r) {
                        context.v_input = block.input(v, nv);
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::impulse_free_residual(
                            context, Pack<T, Width>(restitution), r);
                    });
                if (dv != nullptr) {
                    std::copy(dv, dv + count, dv_plus);
                } else {
                    std::fill(dv_plus, dv_plus + count, T(0));
                }
                direct_tangent(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                    ConstraintExternal<T> { }, d, kept, dv_plus, dimpulse,
                    [&](auto& context, auto& block, int, T* R, T* Rc) {
                        const T* pack_v = block.input(v, nv);
                        const T* pack_v_plus = block.input(v_plus, nv);
                        const T* pack_dv = dv != nullptr ? block.input(dv, nv) : nullptr;
                        context.dq_input = dq != nullptr ? block.input(dq, nv) : nullptr;
                        context.param_tangents = param_tangents;
                        T* jump = block.output(nv);
                        T* w = block.output(nv);
                        T* dw = block.output(nv);
                        T* zero = block.output(nv);
                        T* scratch_tau = block.output(nv);
                        T* rhs = block.output(nv);
                        block_axpy<T, Width>(jump, pack_v_plus, T(-1), pack_v, nv);
                        block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                        if (pack_dv != nullptr) {
                            block_axpy<T, Width>(dw, zero, T(1) + restitution, pack_dv, nv);
                        }
                        context.v_input = zero;
                        context.dv_input = zero;
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::contact_world_transforms(context);
                        articulus::detail::algorithm_core::impulse_dynamics_tangent_rhs(context,
                            jump, impulse, w, dw, scratch_tau, rhs,
                            workspace.constraint_values(0, m), Rc);
                        block.store(rhs, R, nv);
                    });
                direct_add_redundant_jvp(model, workspace, set, settings, q, kept, d, impulse, dq,
                    dimpulse, param_tangents);
                return result;
            }
            const std::size_t B_rec = static_cast<std::size_t>(workspace.batch_size());
            workspace.reserve_constraints(set.size(), m);
            T* delta_buf = settings.warm_start ? workspace.constraint_values(4, m) : nullptr;
            if (settings.warm_start) {
                std::copy(impulse, impulse + B_rec * static_cast<std::size_t>(m), delta_buf);
            }
            return constraint_run(model, workspace, set, settings, q,
                static_cast<const T*>(nullptr), false, ConstraintExternal<T> { },
                [&](auto& context, auto& block, int packed_robot) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_dq = dq != nullptr ? block.input(dq, nv) : nullptr;
                    const T* pack_dv = dv != nullptr ? block.input(dv, nv) : nullptr;
                    T* jump = block.output(nv);
                    T* djump = block.output(nv);
                    T* w = block.output(nv);
                    T* dw = block.output(nv);
                    T* zero = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* rhs = block.output(nv);
                    context.v_input = pack_v;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::impulse_dynamics(
                            context, settings, Pack<T, Width>(restitution), jump, impulse));
                    if (settings.warm_start) {
                        const int base = packed_robot * Width;
                        for (int lane = 0; lane < Width && base + lane < static_cast<int>(B_rec);
                            ++lane) {
                            const std::size_t off = static_cast<std::size_t>(base + lane)
                                * static_cast<std::size_t>(m);
                            for (int c = 0; c < m; ++c) {
                                delta_buf[off + c] = impulse[off + c] - delta_buf[off + c];
                            }
                        }
                    }
                    block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                    if (pack_dv != nullptr) {
                        block_axpy<T, Width>(dw, zero, T(1) + restitution, pack_dv, nv);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.dq_input = pack_dq;
                    context.param_tangents = param_tangents;
                    articulus::detail::algorithm_core::impulse_dynamics_tangent(context, settings,
                        jump, impulse, w, dw, scratch_tau, rhs, workspace.constraint_values(0, m),
                        workspace.constraint_values(1, m), djump, dimpulse, delta_buf);
                    block_axpy<T, Width>(jump, jump, T(1), pack_v, nv);
                    if (pack_dv != nullptr) {
                        block_axpy<T, Width>(djump, djump, T(1), pack_dv, nv);
                    }
                    context.poison(jump);
                    context.poison(djump);
                    block.store(jump, v_plus, nv);
                    block.store(djump, dv_plus, nv);
                });
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_aba_jvp_group(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* a,
            T* lambda, T* da, T* dlambda, const T* references,
            const ConstraintExternal<T>& external = { })
        {
            articulus::detail::require_tangent_count(group.count, "simd::constrained_aba_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!group.parameters.empty()) {
                validate_simd_parameter_tangents(model, workspace, group.parameters, true);
            }
#endif
            const ParameterTangents<T>* param_ptr
                = !group.parameters.empty() ? &group.parameters : nullptr;
            const int count = group.count;
            const int nv = model.nv(), m = set.force_dimension();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            if (B == 0) {
                return { };
            }
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t base_extra = 2 * B + B * static_cast<std::size_t>(nv);
                auto d = constraint_batch(model, workspace, set, q,
                    direct_jvp_extra_entries(model, set, workspace, base_extra));
                auto kept = make_direct_factors_in_extra(model, set, workspace, d, base_extra);
                const ConstraintResult<T> result = direct_run_keep_factors(model, workspace, set,
                    settings, q, references, external, d, kept, a, true, static_cast<T*>(nullptr),
                    lambda, [&](auto& context, auto& block, int packed_robot, T* r) {
                        context.v_input = block.input(v, nv);
                        context.tau_input = block.input(tau, nv);
                        T* pack_a = block.output(nv);
                        context.acceleration_output = pack_a;
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::constraint_free_dynamics(
                            context, workspace.root_acceleration(packed_robot), settings, r);
                        block.store(pack_a, a, nv);
                    });
                const std::size_t b_nv = B * static_cast<std::size_t>(nv);
                T* da_j = workspace.constraint_tangent_scratch(
                    2 * b_nv + B * static_cast<std::size_t>(m));
                T* dq_j = da_j + b_nv;
                T* dlambda_j = dq_j + b_nv;
                for (int j = 0; j < count; ++j) {
                    std::fill(da_j, da_j + b_nv, T(0));
                    direct_tangent(model, workspace, set, settings, q, references, external, d,
                        kept, da_j, dlambda_j,
                        [&](auto& context, auto& block, int packed_robot, T* R, T* Rc) {
                            context.v_input = block.input(v, nv);
                            const T* pack_a = block.input(a, nv);
                            T* pack_dq = block.output(nv);
                            T* pack_dv = block.output(nv);
                            T* pack_dtau = block.output(nv);
                            if (group.dq != nullptr) {
                                block.gather_group(group.dq, nv, count, j, pack_dq);
                            } else {
                                block.zero(pack_dq, nv);
                            }
                            if (group.dv != nullptr) {
                                block.gather_group(group.dv, nv, count, j, pack_dv);
                            } else {
                                block.zero(pack_dv, nv);
                            }
                            if (group.dtau != nullptr) {
                                block.gather_group(group.dtau, nv, count, j, pack_dtau);
                            } else {
                                block.zero(pack_dtau, nv);
                            }
                            context.dq_input = pack_dq;
                            context.dv_input = pack_dv;
                            context.param_tangents = param_ptr;
                            context.tangent_group_count = count;
                            context.tangent_group_index = j;
                            T* scratch_tau = block.output(nv);
                            T* rhs = block.output(nv);
                            articulus::detail::algorithm_core::contact_world_transforms(context);
                            articulus::detail::algorithm_core::constrained_aba_tangent_rhs(context,
                                workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                                pack_dtau, scratch_tau, rhs, workspace.constraint_values(0, m), Rc);
                            block.store(rhs, R, nv);
                        });
                    if (group.dq != nullptr || group.parameters.has_placement()) {
                        if (group.dq != nullptr) {
                            for (std::size_t b = 0; b < B; ++b) {
                                const T* src
                                    = group.dq + (b * static_cast<std::size_t>(count) + j) * nv;
                                std::copy(src, src + nv, dq_j + b * nv);
                            }
                        }
                        direct_add_redundant_jvp(model, workspace, set, settings, q, kept, d,
                            lambda, group.dq != nullptr ? dq_j : nullptr, dlambda_j, param_ptr,
                            count, j);
                    }
                    for (std::size_t b = 0; b < B; ++b) {
                        const std::size_t row = b * static_cast<std::size_t>(count) + j;
                        std::copy(da_j + b * nv, da_j + (b + 1) * nv, da + row * nv);
                        std::copy(dlambda_j + b * m, dlambda_j + (b + 1) * m, dlambda + row * m);
                    }
                }
                return result;
            }
            T* dlambda_tmp = workspace.constraint_tangent_scratch(B * static_cast<std::size_t>(m));
            workspace.reserve_constraints(set.size(), m);
            T* delta_buf = settings.warm_start ? workspace.constraint_values(4, m) : nullptr;
            if (settings.warm_start) {
                std::copy(lambda, lambda + B * static_cast<std::size_t>(m), delta_buf);
            }
            return constraint_run(model, workspace, set, settings, q, references, false, external,
                [&](auto& context, auto& block, int packed_robot) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    T* pack_da = block.output(nv);
                    T* pack_dq = block.output(nv);
                    T* pack_dv = block.output(nv);
                    T* pack_dtau = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* rhs = block.output(nv);
                    context.acceleration_output = pack_a;
                    const auto root = workspace.root_acceleration(packed_robot);
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::constrained_aba(
                            context, root, settings, pack_a, lambda));
                    const int base = packed_robot * Width;
                    const int lanes = std::min(Width, static_cast<int>(B) - base);
                    if (settings.warm_start) {
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t off = static_cast<std::size_t>(base + lane)
                                * static_cast<std::size_t>(m);
                            for (int c = 0; c < m; ++c) {
                                delta_buf[off + c] = lambda[off + c] - delta_buf[off + c];
                            }
                        }
                    }
                    for (int j = 0; j < count; ++j) {
                        if (group.dq != nullptr) {
                            block.gather_group(group.dq, nv, count, j, pack_dq);
                        } else {
                            block.zero(pack_dq, nv);
                        }
                        if (group.dv != nullptr) {
                            block.gather_group(group.dv, nv, count, j, pack_dv);
                        } else {
                            block.zero(pack_dv, nv);
                        }
                        if (group.dtau != nullptr) {
                            block.gather_group(group.dtau, nv, count, j, pack_dtau);
                        } else {
                            block.zero(pack_dtau, nv);
                        }
                        context.dq_input = pack_dq;
                        context.dv_input = pack_dv;
                        context.param_tangents = param_ptr;
                        context.tangent_group_count = count;
                        context.tangent_group_index = j;
                        articulus::detail::algorithm_core::constrained_aba_tangent(context, root,
                            settings, pack_a, lambda, pack_dtau, scratch_tau, rhs,
                            workspace.constraint_values(0, m), workspace.constraint_values(1, m),
                            pack_da, dlambda_tmp, delta_buf);
                        context.poison(pack_da);
                        block.scatter_group(pack_da, da, nv, count, j);
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t robot = static_cast<std::size_t>(base + lane);
                            const std::size_t dst
                                = (robot * static_cast<std::size_t>(count) + j) * m;
                            const std::size_t src = robot * m;
                            for (int c = 0; c < m; ++c) {
                                dlambda[dst + c] = dlambda_tmp[src + c];
                            }
                        }
                    }
                    context.poison(pack_a);
                    block.store(pack_a, a, nv);
                });
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics_jvp_group(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const TangentGroup<T>& group, const ConstraintSettings<T>& settings,
            T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
        {
            articulus::detail::require_tangent_count(group.count, "simd::impulse_dynamics_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_restitution(
                restitution, "simd::impulse_dynamics_jvp: restitution");
            if (!group.parameters.empty()) {
                validate_simd_parameter_tangents(model, workspace, group.parameters, false);
            }
#endif
            const ParameterTangents<T>* param_ptr
                = !group.parameters.empty() ? &group.parameters : nullptr;
            const int count = group.count;
            const int nv = model.nv(), m = set.force_dimension();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            if (B == 0) {
                return { };
            }
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t b_nv = B * static_cast<std::size_t>(nv);
                const std::size_t base_extra = 2 * B + b_nv;
                auto d = constraint_batch(model, workspace, set, q,
                    direct_jvp_extra_entries(model, set, workspace, base_extra));
                auto kept = make_direct_factors_in_extra(model, set, workspace, d, base_extra);
                std::copy(v, v + b_nv, v_plus);
                const ConstraintResult<T> result = direct_run_keep_factors(model, workspace, set,
                    settings, q, static_cast<const T*>(nullptr), ConstraintExternal<T> { }, d, kept,
                    v_plus, true, static_cast<T*>(nullptr), impulse,
                    [&](auto& context, auto& block, int, T* r) {
                        context.v_input = block.input(v, nv);
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::impulse_free_residual(
                            context, Pack<T, Width>(restitution), r);
                    });
                T* dvp_j = workspace.constraint_tangent_scratch(
                    2 * b_nv + B * static_cast<std::size_t>(m));
                T* dq_j = dvp_j + b_nv;
                T* dimp_j = dq_j + b_nv;
                for (int j = 0; j < count; ++j) {
                    for (std::size_t b = 0; b < B; ++b) {
                        const std::size_t row = b * static_cast<std::size_t>(count) + j;
                        if (group.dv != nullptr) {
                            std::copy(
                                group.dv + row * nv, group.dv + (row + 1) * nv, dvp_j + b * nv);
                        } else {
                            std::fill(dvp_j + b * nv, dvp_j + (b + 1) * nv, T(0));
                        }
                    }
                    direct_tangent(model, workspace, set, settings, q,
                        static_cast<const T*>(nullptr), ConstraintExternal<T> { }, d, kept, dvp_j,
                        dimp_j, [&](auto& context, auto& block, int, T* R, T* Rc) {
                            const T* pack_v = block.input(v, nv);
                            const T* pack_v_plus = block.input(v_plus, nv);
                            T* pack_dq = block.output(nv);
                            T* pack_dv = block.output(nv);
                            if (group.dq != nullptr) {
                                block.gather_group(group.dq, nv, count, j, pack_dq);
                            } else {
                                block.zero(pack_dq, nv);
                            }
                            if (group.dv != nullptr) {
                                block.gather_group(group.dv, nv, count, j, pack_dv);
                            } else {
                                block.zero(pack_dv, nv);
                            }
                            context.dq_input = pack_dq;
                            context.param_tangents = param_ptr;
                            context.tangent_group_count = count;
                            context.tangent_group_index = j;
                            T* jump = block.output(nv);
                            T* w = block.output(nv);
                            T* dw = block.output(nv);
                            T* zero = block.output(nv);
                            T* scratch_tau = block.output(nv);
                            T* rhs = block.output(nv);
                            block_axpy<T, Width>(jump, pack_v_plus, T(-1), pack_v, nv);
                            block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                            block_axpy<T, Width>(dw, zero, T(1) + restitution, pack_dv, nv);
                            context.v_input = zero;
                            context.dv_input = zero;
                            articulus::detail::algorithm_core::forward_velocities(context);
                            articulus::detail::algorithm_core::contact_world_transforms(context);
                            articulus::detail::algorithm_core::impulse_dynamics_tangent_rhs(context,
                                jump, impulse, w, dw, scratch_tau, rhs,
                                workspace.constraint_values(0, m), Rc);
                            block.store(rhs, R, nv);
                        });
                    if (group.dq != nullptr || group.parameters.has_placement()) {
                        if (group.dq != nullptr) {
                            for (std::size_t b = 0; b < B; ++b) {
                                const T* src
                                    = group.dq + (b * static_cast<std::size_t>(count) + j) * nv;
                                std::copy(src, src + nv, dq_j + b * nv);
                            }
                        }
                        direct_add_redundant_jvp(model, workspace, set, settings, q, kept, d,
                            impulse, group.dq != nullptr ? dq_j : nullptr, dimp_j, param_ptr, count,
                            j);
                    }
                    for (std::size_t b = 0; b < B; ++b) {
                        const std::size_t row = b * static_cast<std::size_t>(count) + j;
                        std::copy(dvp_j + b * nv, dvp_j + (b + 1) * nv, dv_plus + row * nv);
                        std::copy(dimp_j + b * m, dimp_j + (b + 1) * m, dimpulse + row * m);
                    }
                }
                return result;
            }
            T* dimp_tmp = workspace.constraint_tangent_scratch(B * static_cast<std::size_t>(m));
            workspace.reserve_constraints(set.size(), m);
            T* delta_buf = settings.warm_start ? workspace.constraint_values(4, m) : nullptr;
            if (settings.warm_start) {
                std::copy(impulse, impulse + B * static_cast<std::size_t>(m), delta_buf);
            }
            return constraint_run(model, workspace, set, settings, q,
                static_cast<const T*>(nullptr), false, ConstraintExternal<T> { },
                [&](auto& context, auto& block, int packed_robot) {
                    const T* pack_v = block.input(v, nv);
                    T* pack_dq = block.output(nv);
                    T* pack_dv = block.output(nv);
                    T* jump = block.output(nv);
                    T* djump = block.output(nv);
                    T* w = block.output(nv);
                    T* dw = block.output(nv);
                    T* zero = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* rhs = block.output(nv);
                    context.v_input = pack_v;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::impulse_dynamics(
                            context, settings, Pack<T, Width>(restitution), jump, impulse));
                    block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                    context.v_input = zero;
                    context.dv_input = zero;
                    const int base = packed_robot * Width;
                    const int lanes = std::min(Width, static_cast<int>(B) - base);
                    if (settings.warm_start) {
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t off = static_cast<std::size_t>(base + lane)
                                * static_cast<std::size_t>(m);
                            for (int c = 0; c < m; ++c) {
                                delta_buf[off + c] = impulse[off + c] - delta_buf[off + c];
                            }
                        }
                    }
                    for (int j = 0; j < count; ++j) {
                        if (group.dq != nullptr) {
                            block.gather_group(group.dq, nv, count, j, pack_dq);
                        } else {
                            block.zero(pack_dq, nv);
                        }
                        if (group.dv != nullptr) {
                            block.gather_group(group.dv, nv, count, j, pack_dv);
                        } else {
                            block.zero(pack_dv, nv);
                        }
                        block_axpy<T, Width>(dw, zero, T(1) + restitution, pack_dv, nv);
                        context.dq_input = pack_dq;
                        context.param_tangents = param_ptr;
                        context.tangent_group_count = count;
                        context.tangent_group_index = j;
                        articulus::detail::algorithm_core::impulse_dynamics_tangent(context,
                            settings, jump, impulse, w, dw, scratch_tau, rhs,
                            workspace.constraint_values(0, m), workspace.constraint_values(1, m),
                            djump, dimp_tmp, delta_buf);
                        block_axpy<T, Width>(djump, djump, T(1), pack_dv, nv);
                        context.poison(djump);
                        block.scatter_group(djump, dv_plus, nv, count, j);
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t robot = static_cast<std::size_t>(base + lane);
                            const std::size_t dst
                                = (robot * static_cast<std::size_t>(count) + j) * m;
                            const std::size_t src = robot * m;
                            for (int c = 0; c < m; ++c) {
                                dimpulse[dst + c] = dimp_tmp[src + c];
                            }
                        }
                    }
                    block_axpy<T, Width>(jump, jump, T(1), pack_v, nv);
                    context.poison(jump);
                    block.store(jump, v_plus, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_jvp`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr)
    {
        return detail::constrained_aba_jvp(model, workspace, set, q, v, tau, dq, dv, dtau, settings,
            a, lambda, da, dlambda, references,
            detail::ConstraintExternal<T> { external_forces, external_force_tangents });
    }

    /** @overload */
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da,
        T* dlambda, const T* references = nullptr, const T* external_forces = nullptr)
    {
        return detail::constrained_aba_jvp_group(model, workspace, set, q, v, tau, group, settings,
            a, lambda, da, dlambda, references,
            detail::ConstraintExternal<T> { external_forces, group.d_external_forces });
    }

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, const ParameterTangents<T>& param_tangents,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr)
    {
        return detail::constrained_aba_jvp(model, workspace, set, q, v, tau, dq, dv, dtau, settings,
            a, lambda, da, dlambda, references,
            detail::ConstraintExternal<T> { external_forces, external_force_tangents },
            &param_tangents);
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics_jvp`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* dq, const T* dv,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
    {
        return detail::impulse_dynamics_jvp(model, workspace, set, q, v, restitution, dq, dv,
            settings, v_plus, impulse, dv_plus, dimpulse);
    }

    /** @overload */
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* dv_plus, T* dimpulse)
    {
        return detail::impulse_dynamics_jvp_group(model, workspace, set, q, v, restitution, group,
            settings, v_plus, impulse, dv_plus, dimpulse);
    }

    /** @brief With optional model parameter tangents (`dq`, `dv` may be null). @overload */
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* dq, const T* dv,
        const ParameterTangents<T>& param_tangents, const ConstraintSettings<T>& settings,
        T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
    {
        return detail::impulse_dynamics_jvp(model, workspace, set, q, v, restitution, dq, dv,
            settings, v_plus, impulse, dv_plus, dimpulse, &param_tangents);
    }

} // namespace articulus::simd
