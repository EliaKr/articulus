#pragma once

// clang-format off
/**
 * @file constrained_dynamics_vjp.hpp
 * @brief Packed CPU SIMD cotangents of the constrained dynamics and of the impulses: see
 * `articulus::constrained_aba_vjp` and `articulus::impulse_dynamics_vjp`, in the layouts of
 * `simd/constrained_dynamics.hpp`.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/constrained_aba_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void record_cotangent_status(Workspace<T, Width>& workspace, int packed_robot,
            const articulus::detail::algorithm_core::ConstraintStatus<Pack<T, Width>>& status,
            T tol_scale = T(1))
        {
            if (!(tol_scale > T(0))) {
                workspace.constraint_cotangent_residual(packed_robot) = T(0);
                return;
            }
            const T inv_scale_sq = T(1) / (tol_scale * tol_scale);
            T residual { };
            const int base = packed_robot * Width;
            for (int lane = 0; lane < Width && base + lane < workspace.batch_size(); ++lane) {
                const T value = status.residual_squared.lane(lane) * inv_scale_sq;
                residual = value > residual || value != value ? value : residual;
            }
            workspace.constraint_cotangent_residual(packed_robot) = residual;
        }

        // Whether a pack's cotangent solve did not converge: that of redundant contacts, whose
        // cotangent system has no exact solution unless the force cotangent is projected (or of a
        // configuration too ill-conditioned to resolve, for which the projection changes
        // nothing).
        template <class T, int Width>
        bool cotangents_unconverged(Workspace<T, Width>& workspace, T tolerance)
        {
            for (int pack = 0; pack < workspace.packed_batch_size(); ++pack) {
                if (!(workspace.constraint_cotangent_residual(pack) <= tolerance * tolerance)) {
                    return true;
                }
            }
            return false;
        }

        // The frames of every robot's contacts at q, and J in them.
        template <class T, int Width>
        void constraint_maps(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d)
        {
            begin_frame_pass(d);
            constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                false, ConstraintExternal<T> { }, [&](auto& context, auto&, int) {
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    constraint_frame_pass(context, d);
                });
        }

        // `given` (contact batch array) onto what can change least-norm frame forces, each robot's
        // To P From given, into `projected`. Sets `*has_redundant_eta` if any singular robot has a
        // nonzero null-space cotangent residual.
        template <class T, int Width>
        void project_cotangents(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d, const T* given, T* projected, bool* has_redundant_eta = nullptr)
        {
            const std::size_t B = d.B, K = d.K;
            constraint_maps(model, workspace, set, settings, q, d);
            std::atomic<bool> redundant_eta { false };
            workspace.parallel_for_dynamic(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                gather(given, K, robot, vectors);
                if (articulus::detail::direct_singular(direct)) {
                    if (articulus::detail::direct_split_cotangent(
                            direct, vectors, vectors, direct.dense.R2v)) {
                        redundant_eta.store(true, std::memory_order_relaxed);
                    }
                }
                scatter(projected, K, robot, vectors);
            });
            if (has_redundant_eta != nullptr) {
                *has_redundant_eta = redundant_eta.load(std::memory_order_relaxed);
            }
        }

        // Accumulate q_bar += (d(J_f u)/dq - (d T_c^T / dq) lambda*)^T eta for every robot, given
        // batch arrays `u_buf` (B * nv) and `eta_buf` (B * m; zero for non-singular robots).
        template <class T, int Width>
        void add_redundant_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const T* u_buf, const T* lambda, const T* eta_buf, T* q_bar,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            const int nv = model.nv();
            constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr), true,
                ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                    const T* pack_u = block.input(u_buf, nv);
                    const T* pack_q_bar_in = q_bar != nullptr ? block.input(q_bar, nv) : nullptr;
                    T* pack_dq_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                    context.q_bar_output = pack_dq_bar;
                    context.param_cotangents = param_cotangents;
                    articulus::detail::algorithm_core::add_redundant_multiplier_vjp(
                        context, pack_u, lambda, eta_buf);
                    if (q_bar != nullptr) {
                        block_axpy<T, Width>(pack_dq_bar, pack_q_bar_in, T(1), pack_dq_bar, nv);
                        block.store(pack_dq_bar, q_bar, nv);
                    }
                });
        }

        // Compute per-robot (u, eta) from an already-populated ConstraintBatch `d` (M, Jc, frames)
        // and accumulate the redundant-contact null-space VJP into `q_bar`.
        template <class T, int Width>
        void add_redundant_vjp_from_batch(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d, const T* lambda, const T* lambda_bar, T* q_bar,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            if (lambda_bar == nullptr || d.B == 0 || d.K == 0) {
                return;
            }
            const std::size_t B = d.B, N = d.N, K = d.K;
            T* eta_buf = d.extra;
            T* u_buf = d.extra + B * K;
            std::fill_n(eta_buf, B * K, T(0));
            std::fill_n(u_buf, B * N, T(0));
            workspace.parallel_for_dynamic(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                if (!articulus::detail::direct_singular(direct)) {
                    return;
                }
                T* bar = vectors;
                T* eta = bar + K;
                T* u = eta + K;
                gather(lambda_bar, K, robot, bar);
                if (!articulus::detail::direct_split_cotangent(direct, bar, bar, eta)) {
                    return;
                }
                gather(lambda, K, robot, bar);
                articulus::detail::direct_multiplier_lift(direct, bar, u);
                scatter(u_buf, N, robot, u);
                scatter(eta_buf, K, robot, eta);
            });
            add_redundant_vjp_pass(model, workspace, set, settings, q, u_buf, lambda, eta_buf,
                q_bar, param_cotangents);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_aba_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* a_bar, const T* lambda_bar,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
            const T* references, const ConstraintExternal<T>& external = { },
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (param_cotangents != nullptr) {
                validate_simd_parameter_cotangents(model, workspace, *param_cotangents, true);
            }
#endif
            const int nv = model.nv(), m = set.force_dimension(), nb = model.num_bodies();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            if (settings.solver == ConstraintSolver::Direct) {
                // The cotangent on the forward's own factors: K (tau_bar, y) = (a_bar,
                // -lambda_bar), w2 = -y.
                const std::size_t redundant_extra
                    = B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv));
                auto d = constraint_batch(
                    model, workspace, set, q, std::max<std::size_t>(2 * B, redundant_extra));
                T* w2 = workspace.constraint_values(1, m);
                bool has_eta = false;
                const DirectCotangent<T> cotangent { a_bar, lambda_bar, tau_bar, w2, &has_eta };
                const ConstraintResult<T> result = direct_constrained_aba(model, workspace, set, q,
                    v, tau, settings, a, lambda, references, external, d, &cotangent);
                constraint_run(model, workspace, set, settings, q, references, true, external,
                    [&](auto& context, auto& block, int packed_robot) {
                        if (param_cotangents != nullptr) {
                            zero_simd_parameter_cotangents_lanes(
                                *param_cotangents, block.base, block.lanes(), nb, nv);
                        }
                        context.v_input = block.input(v, nv);
                        const T* pack_a = block.input(a, nv);
                        const T* pack_tau_bar = block.input(tau_bar, nv);
                        T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                        T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                        T* scratch_tau = block.output(nv);
                        T* scratch_a_bar = block.output(nv);
                        context.q_bar_output = pack_q_bar;
                        context.v_bar_output = pack_v_bar;
                        context.a_bar_output = scratch_a_bar;
                        context.param_cotangents = param_cotangents;
                        articulus::detail::algorithm_core::contact_world_transforms(context);
                        articulus::detail::algorithm_core::constrained_aba_pullback(context,
                            workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                            scratch_tau, w2, workspace.constraint_values(0, m), pack_tau_bar);
                        if (q_bar != nullptr) {
                            block.store(pack_q_bar, q_bar, nv);
                        }
                        if (v_bar != nullptr) {
                            block.store(pack_v_bar, v_bar, nv);
                        }
                    });
                if (has_eta) {
                    add_redundant_vjp_from_batch(model, workspace, set, settings, q, d, lambda,
                        lambda_bar, q_bar, param_cotangents);
                }
                return result;
            }
            const auto run = [&](const T* cotangent_of_lambda) {
                return constraint_run(model, workspace, set, settings, q, references, true,
                    external, [&](auto& context, auto& block, int packed_robot) {
                        if (param_cotangents != nullptr) {
                            zero_simd_parameter_cotangents_lanes(
                                *param_cotangents, block.base, block.lanes(), nb, nv);
                        }
                        context.v_input = block.input(v, nv);
                        context.tau_input = block.input(tau, nv);
                        const T* pack_a_bar = block.input(a_bar, nv);
                        T* pack_a = block.output(nv);
                        T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                        T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                        T* pack_tau_bar = block.output(nv);
                        T* scratch_tau = block.output(nv);
                        T* scratch_a_bar = block.output(nv);
                        context.acceleration_output = pack_a;
                        const auto root = workspace.root_acceleration(packed_robot);
                        articulus::detail::algorithm_core::forward_velocities(context);
                        record_constraint_status(workspace, packed_robot,
                            articulus::detail::algorithm_core::constrained_aba(
                                context, root, settings, pack_a, lambda));
                        context.q_bar_output = pack_q_bar;
                        context.v_bar_output = pack_v_bar;
                        context.a_bar_output = scratch_a_bar;
                        context.param_cotangents = param_cotangents;
                        const auto solve = [&](const auto& with) {
                            return articulus::detail::algorithm_core::constrained_aba_cotangent(
                                context, root, with, pack_a, lambda, pack_a_bar,
                                cotangent_of_lambda, scratch_tau, workspace.constraint_values(0, m),
                                workspace.constraint_values(1, m), pack_tau_bar);
                        };
                        if (cotangent_of_lambda != nullptr && cotangent_of_lambda == lambda_bar) {
                            const T tol_scale = articulus::detail::algorithm_core::
                                cotangent_redundant_tolerance_scale(context, cotangent_of_lambda);
                            if (tol_scale > T(0)) {
                                ConstraintSettings<T> attempt = settings;
                                attempt.tolerance = settings.tolerance * tol_scale;
                                record_cotangent_status(workspace, packed_robot,
                                    solve(
                                        articulus::detail::algorithm_core::stop_at_stall(attempt)),
                                    tol_scale);
                            } else {
                                record_cotangent_status(
                                    workspace, packed_robot, solve(settings), T(0));
                            }
                        } else {
                            record_cotangent_status(workspace, packed_robot, solve(settings));
                        }
                        context.poison(pack_a);
                        context.poison(pack_tau_bar);
                        if (pack_q_bar != nullptr) {
                            context.poison(pack_q_bar);
                        }
                        if (pack_v_bar != nullptr) {
                            context.poison(pack_v_bar);
                        }
                        context.poison_parameter_cotangents();
                        block.store(pack_a, a, nv);
                        if (q_bar != nullptr) {
                            block.store(pack_q_bar, q_bar, nv);
                        }
                        if (v_bar != nullptr) {
                            block.store(pack_v_bar, v_bar, nv);
                        }
                        block.store(pack_tau_bar, tau_bar, nv);
                    });
            };
            workspace.reserve_constraints(set.size(), m);
            const std::size_t bm = B * static_cast<std::size_t>(m);
            T* guess = workspace.constraint_values(3, m);
            T* delta = workspace.constraint_values(4, m);
            if (settings.warm_start) {
                std::copy(lambda, lambda + bm, guess);
            }
            ConstraintResult<T> result = run(lambda_bar);
            if (lambda_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
                if (settings.warm_start) {
                    std::copy(guess, guess + bm, lambda);
                }
                auto d = constraint_batch(model, workspace, set, q,
                    B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv)));
                bool has_eta = false;
                project_cotangents(
                    model, workspace, set, settings, q, d, lambda_bar, d.extra, &has_eta);
                result = run(d.extra);
                if (has_eta) {
                    const T* delta_lambda = lambda;
                    if (settings.warm_start) {
                        for (std::size_t i = 0; i < bm; ++i) {
                            delta[i] = lambda[i] - guess[i];
                        }
                        delta_lambda = delta;
                    }
                    add_redundant_vjp_from_batch(model, workspace, set, settings, q, d,
                        delta_lambda, lambda_bar, q_bar, param_cotangents);
                }
            }
            return result;
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* v_plus_bar, const T* impulse_bar,
            const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* q_bar, T* v_bar,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_restitution(
                restitution, "simd::impulse_dynamics_vjp: restitution");
            if (param_cotangents != nullptr) {
                validate_simd_parameter_cotangents(model, workspace, *param_cotangents, false);
            }
#endif
            const int nv = model.nv(), m = set.force_dimension(), nb = model.num_bodies();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t count = B * static_cast<std::size_t>(nv);
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t redundant_extra
                    = B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv));
                auto d = constraint_batch(model, workspace, set, q,
                    std::max<std::size_t>(2 * B + count, redundant_extra));
                T* W1 = d.extra + 2 * B;
                T* w2 = workspace.constraint_values(1, m);
                bool has_eta = false;
                const DirectCotangent<T> cotangent { v_plus_bar, impulse_bar, W1, w2, &has_eta };
                const ConstraintResult<T> result = direct_impulse_dynamics(model, workspace, set, q,
                    v, restitution, settings, v_plus, impulse, d, &cotangent);
                constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                    true, ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                        if (param_cotangents != nullptr) {
                            zero_simd_parameter_cotangents_lanes(
                                *param_cotangents, block.base, block.lanes(), nb, nv);
                        }
                        const T* pack_v = block.input(v, nv);
                        const T* pack_v_plus = block.input(v_plus, nv);
                        const T* pack_w1 = block.input(W1, nv);
                        const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                        T* jump = block.output(nv);
                        T* w = block.output(nv);
                        T* zero = block.output(nv);
                        T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                        T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                        T* through = block.output(nv);
                        T* scratch_tau = block.output(nv);
                        T* scratch_a_bar = block.output(nv);
                        block_axpy<T, Width>(jump, pack_v_plus, T(-1), pack_v, nv);
                        block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                        context.v_input = zero;
                        context.dv_input = zero;
                        context.q_bar_output = pack_q_bar;
                        context.v_bar_output = pack_v_bar;
                        context.a_bar_output = through;
                        context.param_cotangents = param_cotangents;
                        articulus::detail::algorithm_core::contact_world_transforms(context);
                        articulus::detail::algorithm_core::impulse_dynamics_pullback(context, jump,
                            impulse, w, pack_w1, scratch_tau, scratch_a_bar, w2,
                            workspace.constraint_values(0, m));
                        if (q_bar != nullptr) {
                            block.store(pack_q_bar, q_bar, nv);
                        }
                        if (v_bar != nullptr) {
                            block_axpy<T, Width>(
                                pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                            block.store(pack_v_bar, v_bar, nv);
                        }
                    });
                if (has_eta) {
                    add_redundant_vjp_from_batch(model, workspace, set, settings, q, d, impulse,
                        impulse_bar, q_bar, param_cotangents);
                }
                return result;
            }
            const auto run = [&](const T* cotangent_of_impulse) {
                return constraint_run(model, workspace, set, settings, q,
                    static_cast<const T*>(nullptr), true, ConstraintExternal<T> { },
                    [&](auto& context, auto& block, int packed_robot) {
                        if (param_cotangents != nullptr) {
                            zero_simd_parameter_cotangents_lanes(
                                *param_cotangents, block.base, block.lanes(), nb, nv);
                        }
                        const T* pack_v = block.input(v, nv);
                        const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                        T* jump = block.output(nv);
                        T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                        T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                        T* through = block.output(nv);
                        T* w = block.output(nv);
                        T* zero = block.output(nv);
                        T* w1 = block.output(nv);
                        T* scratch_tau = block.output(nv);
                        T* scratch_a_bar = block.output(nv);
                        context.v_input = pack_v;
                        articulus::detail::algorithm_core::forward_velocities(context);
                        record_constraint_status(workspace, packed_robot,
                            articulus::detail::algorithm_core::impulse_dynamics(
                                context, settings, Pack<T, Width>(restitution), jump, impulse));
                        block_axpy<T, Width>(w, jump, T(1) + restitution, pack_v, nv);
                        context.v_input = zero;
                        context.dv_input = zero;
                        context.q_bar_output = pack_q_bar;
                        context.v_bar_output = pack_v_bar;
                        context.a_bar_output = through;
                        context.param_cotangents = param_cotangents;
                        const auto solve = [&](const auto& with) {
                            return articulus::detail::algorithm_core::impulse_dynamics_cotangent(
                                context, with, jump, impulse, w, pack_v_plus_bar,
                                cotangent_of_impulse, w1, scratch_tau, scratch_a_bar,
                                workspace.constraint_values(0, m),
                                workspace.constraint_values(1, m));
                        };
                        if (cotangent_of_impulse != nullptr
                            && cotangent_of_impulse == impulse_bar) {
                            const T tol_scale = articulus::detail::algorithm_core::
                                cotangent_redundant_tolerance_scale(context, cotangent_of_impulse);
                            if (tol_scale > T(0)) {
                                ConstraintSettings<T> attempt = settings;
                                attempt.tolerance = settings.tolerance * tol_scale;
                                record_cotangent_status(workspace, packed_robot,
                                    solve(
                                        articulus::detail::algorithm_core::stop_at_stall(attempt)),
                                    tol_scale);
                            } else {
                                record_cotangent_status(
                                    workspace, packed_robot, solve(settings), T(0));
                            }
                        } else {
                            record_cotangent_status(workspace, packed_robot, solve(settings));
                        }
                        block_axpy<T, Width>(jump, jump, T(1), pack_v, nv);
                        context.poison(jump);
                        if (pack_q_bar != nullptr) {
                            context.poison(pack_q_bar);
                        }
                        if (pack_v_bar != nullptr) {
                            block_axpy<T, Width>(
                                pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                            context.poison(pack_v_bar);
                        }
                        context.poison_parameter_cotangents();
                        block.store(jump, v_plus, nv);
                        if (q_bar != nullptr) {
                            block.store(pack_q_bar, q_bar, nv);
                        }
                        if (v_bar != nullptr) {
                            block.store(pack_v_bar, v_bar, nv);
                        }
                    });
            };
            workspace.reserve_constraints(set.size(), m);
            const std::size_t bm = B * static_cast<std::size_t>(m);
            T* guess = workspace.constraint_values(3, m);
            T* delta = workspace.constraint_values(4, m);
            if (settings.warm_start) {
                std::copy(impulse, impulse + bm, guess);
            }
            ConstraintResult<T> result = run(impulse_bar);
            if (impulse_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
                if (settings.warm_start) {
                    std::copy(guess, guess + bm, impulse);
                }
                auto d = constraint_batch(model, workspace, set, q,
                    B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv)));
                bool has_eta = false;
                project_cotangents(
                    model, workspace, set, settings, q, d, impulse_bar, d.extra, &has_eta);
                result = run(d.extra);
                if (has_eta) {
                    const T* delta_impulse = impulse;
                    if (settings.warm_start) {
                        for (std::size_t i = 0; i < bm; ++i) {
                            delta[i] = impulse[i] - guess[i];
                        }
                        delta_impulse = delta;
                    }
                    add_redundant_vjp_from_batch(model, workspace, set, settings, q, d,
                        delta_impulse, impulse_bar, q_bar, param_cotangents);
                }
            }
            return result;
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_vjp`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* a_bar,
        const T* lambda_bar, const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar,
        T* v_bar, T* tau_bar, const T* references = nullptr, const T* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { tau, "tau input" }, { a_bar, "a_bar input" }, { a, "a output" },
                { q_bar, "q_bar output" }, { v_bar, "v_bar output" },
                { tau_bar, "tau_bar output" } },
            { { lambda, "lambda output" } });
#endif
        return detail::constrained_aba_vjp(model, workspace, set, q, v, tau, a_bar, lambda_bar,
            settings, a, lambda, q_bar, v_bar, tau_bar, references,
            detail::ConstraintExternal<T> { external_forces });
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* a_bar,
        const T* lambda_bar, const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar,
        T* v_bar, T* tau_bar, ParameterCotangents<T>& param_cotangents,
        const T* references = nullptr, const T* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { tau, "tau input" }, { a_bar, "a_bar input" }, { a, "a output" },
                { tau_bar, "tau_bar output" } },
            { { lambda, "lambda output" } });
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        if (q_bar != nullptr) {
            articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
        }
        if (v_bar != nullptr) {
            articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
        }
#endif
        return detail::constrained_aba_vjp(model, workspace, set, q, v, tau, a_bar, lambda_bar,
            settings, a, lambda, q_bar, v_bar, tau_bar, references,
            detail::ConstraintExternal<T> { external_forces }, &param_cotangents);
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics_vjp`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* v_plus_bar,
        const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { v_plus_bar, "v_plus_bar input" }, { v_plus, "v_plus output" },
                { q_bar, "q_bar output" }, { v_bar, "v_bar output" } },
            { { impulse, "impulse output" } });
#endif
        return detail::impulse_dynamics_vjp(model, workspace, set, q, v, restitution, v_plus_bar,
            impulse_bar, settings, v_plus, impulse, q_bar, v_bar);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* v_plus_bar,
        const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* q_bar, T* v_bar, ParameterCotangents<T>& param_cotangents)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { v_plus_bar, "v_plus_bar input" }, { v_plus, "v_plus output" } },
            { { impulse, "impulse output" } });
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        if (q_bar != nullptr) {
            articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
        }
        if (v_bar != nullptr) {
            articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
        }
#endif
        return detail::impulse_dynamics_vjp(model, workspace, set, q, v, restitution, v_plus_bar,
            impulse_bar, settings, v_plus, impulse, q_bar, v_bar, &param_cotangents);
    }

} // namespace articulus::simd
