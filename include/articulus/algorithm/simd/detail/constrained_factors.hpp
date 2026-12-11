#pragma once

// constrained_aba() (the recursive solver) keeping, for every robot group, the factors of
// M + k J^T J of its last solve and their mu, and a constrained_aba_vjp that starts from them
// instead of solving the dynamics again (internal: articulus.torch calls the first in its forward
// and the second in its backward). The cotangent solves K^T on exactly these factors
// (constraint_solve_from_offsets) and runs the pullback itself; the backward only rebuilds the
// velocities and the contacts' transforms.
//
// The cotangent may lower mu and refactor, which writes the factors: so the backward copies the
// kept factors into the worker's scratch rather than reading them in place, and the kept array
// stays as the forward left it (a second backward reads the same).

#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/detail/direct_factors.hpp>
#include <articulus/algorithm/simd/step.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace articulus::simd::detail
{

    // ABA's factors (AbaFactors) of every robot group, then each group's mu (lane 0 of a pack),
    // in storage the caller owns: packs(model, workspace) packs, aligned for Pack<T, Width>.
    template <class T, int Width> struct ConstrainedFactors
    {
        using pack_type = Pack<T, Width>;

        AbaFactors<T, Width> factors;
        pack_type* mu { nullptr };

        // Not thread-safe (as AbaFactors).
        ConstrainedFactors(
            const Model<T>& model, Workspace<T, Width>& workspace, pack_type* storage) :
            factors(model, workspace, storage),
            mu(storage + AbaFactors<T, Width>::packs(model, workspace))
        { }

        static std::size_t packs(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            return AbaFactors<T, Width>::packs(model, workspace)
                + static_cast<std::size_t>(workspace.packed_batch_size());
        }
    };

    // The factors and mu of `context`'s group between its worker's scratch and `kept`: into kept
    // (Store) or out of it.
    template <bool Store, class Context, class T, int Width>
    void copy_constrained_factors(Context& context, ConstrainedFactors<T, Width>& kept)
    {
        auto& workspace = context.workspace;
        auto& factors = kept.factors;
        const auto group = static_cast<std::size_t>(context.packed_robot);
        const auto slot = static_cast<std::size_t>(context.scratch());
        const auto copy = [&](auto* scratch, auto* own, std::size_t count) {
            if constexpr (Store) {
                std::copy_n(scratch + slot * count, count, own + group * count);
            } else {
                std::copy_n(own + group * count, count, scratch + slot * count);
            }
        };
        copy(workspace.articulated_U_data(), factors.U, factors.U_count);
        copy(workspace.articulated_D_factor_data(), factors.D_factor, factors.D_count);
        copy(workspace.articulated_D_inverse_scalar_data(), factors.D_inverse_scalar,
            factors.bodies);
        if constexpr (Context::has_mimic) {
            auto& clusters = *context.mimic_storage;
            const auto cluster = [&](auto* scratch, auto* own, std::size_t count) {
                // The clusters' scratch is per worker slot, as mimic_ub() takes it.
                const auto worker = static_cast<std::size_t>(context.slot);
                if constexpr (Store) {
                    std::copy_n(scratch + worker * count, count, own + group * count);
                } else {
                    std::copy_n(own + group * count, count, scratch + worker * count);
                }
            };
            cluster(clusters.ub.data(), factors.mimic_ub, factors.K);
            cluster(clusters.ustar.data(), factors.mimic_ustar, factors.K);
            cluster(clusters.dstar.data(), factors.mimic_dstar, factors.K2);
        }
        if constexpr (Store) {
            kept.mu[group] = Pack<T, Width>(context.constraint_mu);
        } else {
            context.constraint_mu = kept.mu[group].lane(0);
        }
    }

    // constrained_aba() with the recursive solver, also writing each group's factors and mu into
    // `kept` (built for `workspace`).
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, const ConstraintSettings<T>& settings, ConstrainedFactors<T, Width>& kept,
        T* a, T* lambda, const T* references, const ConstraintExternal<T>& external = { })
    {
        const int nv = model.nv();
        return constraint_run(model, workspace, set, settings, q, references, false, external,
            [&](auto& context, auto& block, int packed_robot) {
                context.v_input = block.input(v, nv);
                context.tau_input = block.input(tau, nv);
                T* pack_a = block.output(nv);
                context.acceleration_output = pack_a;
                articulus::detail::algorithm_core::forward_velocities(context);
                record_constraint_status(workspace, packed_robot,
                    articulus::detail::algorithm_core::constrained_aba(context,
                        workspace.root_acceleration(packed_robot), settings, pack_a, lambda));
                copy_constrained_factors<true>(context, kept);
                context.poison(pack_a);
                block.store(pack_a, a, nv);
            });
    }

    // constrained_aba_vjp()'s cotangents (the recursive solver) from what
    // constrained_aba_keep_factors() left in `kept` for the same q, v, tau, settings, references
    // and external forces, and its outputs a and lambda.
    template <class T, int Width>
    void constrained_aba_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* lambda,
        const T* a_bar, const T* lambda_bar, const ConstraintSettings<T>& settings,
        ConstrainedFactors<T, Width>& kept, T* q_bar, T* v_bar, T* tau_bar, const T* references,
        const ConstraintExternal<T>& external = { })
    {
        const int nv = model.nv(), m = set.force_dimension();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const auto run = [&](const T* cotangent_of_lambda) {
            constraint_run(model, workspace, set, settings, q, references, true, external,
                [&](auto& context, auto& block, int packed_robot) {
                    context.v_input = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_a_bar = block.input(a_bar, nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_v_bar = block.output(nv);
                    T* pack_tau_bar = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* scratch_a_bar = block.output(nv);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                    // The lanes the forward poisoned (a NaN) stay poisoned here.
                    const T infinity = std::numeric_limits<T>::infinity();
                    for (int dof = 0; dof < nv; ++dof) {
                        const Pack<T, Width> value = load_pack_coordinate<T, Width>(pack_a, dof);
                        context.aba_failed
                            = context.aba_failed || !((value < infinity) || (value > -infinity));
                    }
#endif
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, kept);
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = scratch_a_bar;
                    const auto root = workspace.root_acceleration(packed_robot);
                    const auto solve = [&](const auto& with) {
                        return articulus::detail::algorithm_core::constrained_aba_cotangent(context,
                            root, with, pack_a, lambda, pack_a_bar, cotangent_of_lambda,
                            scratch_tau, workspace.constraint_values(0, m),
                            workspace.constraint_values(1, m), pack_tau_bar);
                    };
                    if (cotangent_of_lambda != nullptr && cotangent_of_lambda == lambda_bar) {
                        const T tol_scale
                            = articulus::detail::algorithm_core::cotangent_redundant_tolerance_scale(
                                context, cotangent_of_lambda);
                        if (tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * tol_scale;
                            record_cotangent_status(workspace, packed_robot,
                                solve(articulus::detail::algorithm_core::stop_at_stall(attempt)),
                                tol_scale);
                        } else {
                            record_cotangent_status(
                                workspace, packed_robot, solve(settings), T(0));
                        }
                    } else {
                        record_cotangent_status(workspace, packed_robot, solve(settings));
                    }
                    for (T* output : { pack_q_bar, pack_v_bar, pack_tau_bar }) {
                        context.poison(output);
                    }
                    block.store(pack_q_bar, q_bar, nv);
                    block.store(pack_v_bar, v_bar, nv);
                    block.store(pack_tau_bar, tau_bar, nv);
                });
        };
        run(lambda_bar);
        if (lambda_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
            auto d = constraint_batch(model, workspace, set, q,
                B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv)));
            bool has_eta = false;
            project_cotangents(
                model, workspace, set, settings, q, d, lambda_bar, d.extra, &has_eta);
            run(d.extra);
            if (has_eta) {
                add_redundant_vjp_from_batch(
                    model, workspace, set, settings, q, d, lambda, lambda_bar, q_bar);
            }
        }
    }

    // constrained_step() with the recursive solver, also writing its dynamics' factors and mu
    // into `kept`; its a is in the workspace's step storage, which the caller copies out.
    template <class T, int Width>
    ConstraintResult<T> constrained_step_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, T dt, const ConstraintSettings<T>& settings,
        ConstrainedFactors<T, Width>& kept, T* q_next, T* v_next, T* lambda, const T* references,
        const ContactForces<T>* applied, const T* external_forces)
    {
        validate_step(dt);
        const T* effective = step_effective_torque(model, workspace, q, tau, applied);
        T* a = workspace.step_storage().a.data();
        const ConstraintResult<T> result
            = constrained_aba_keep_factors(model, workspace, set, q, v, effective, settings, kept,
                a, lambda, references, ConstraintExternal<T> { external_forces });
        step_advance(model, workspace, q, v, a, dt, q_next, v_next);
        return result;
    }

    // constrained_step_vjp()'s cotangents from what constrained_step_keep_factors() left in
    // `kept` for the same inputs, its dynamics' a, lambda and v_next.
    template <class T, int Width>
    void constrained_step_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* lambda, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, ConstrainedFactors<T, Width>& kept, T* q_bar,
        T* v_bar, T* tau_bar, const T* references, const ContactForces<T>* applied,
        const T* external_forces)
    {
        validate_step(dt);
        step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
        auto& storage = workspace.step_storage();
        constrained_aba_vjp_from_factors(model, workspace, set, q, v, a, lambda,
            storage.a_bar.data(), lambda_bar, settings, kept, q_bar, v_bar, tau_bar, references,
            ConstraintExternal<T> { external_forces });
        if (applied != nullptr) {
            // tau_bar is the cotangent of tau + J_a^T f_a as well: its q_bar and f_bar.
            T* applied_q_bar = storage.da.data();
            detail::contact_jacobian_transpose_matvec_vjp(
                model, workspace, *applied, q, tau_bar, storage.dtau.data(), applied_q_bar);
            step_add_robots(model, workspace, applied_q_bar, q_bar);
        }
        step_reverse_finish(model, workspace, q_bar, v_bar);
    }

    // impulse_dynamics() with the recursive solver, also writing each group's factors and mu into
    // `kept` and the velocity jump (v_plus - v, before v is added) into `jump`.
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        T restitution, const ConstraintSettings<T>& settings, ConstrainedFactors<T, Width>& kept,
        T* v_plus, T* impulse, T* jump)
    {
        const int nv = model.nv();
        return constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
            false, ConstraintExternal<T> { }, [&](auto& context, auto& block, int packed_robot) {
                const T* pack_v = block.input(v, nv);
                context.v_input = pack_v;
                T* pack_jump = block.output(nv);
                articulus::detail::algorithm_core::forward_velocities(context);
                record_constraint_status(workspace, packed_robot,
                    articulus::detail::algorithm_core::impulse_dynamics(
                        context, settings, Pack<T, Width>(restitution), pack_jump, impulse));
                copy_constrained_factors<true>(context, kept);
                context.poison(pack_jump);
                block.store(pack_jump, jump, nv);
                block_axpy<T, Width>(pack_jump, pack_v, T(1), pack_jump, nv);
                context.poison(pack_jump);
                block.store(pack_jump, v_plus, nv);
            });
    }

    // impulse_dynamics_vjp()'s q_bar and v_bar (the recursive solver) from what
    // impulse_dynamics_keep_factors() left in `kept` for the same q, v, restitution and settings,
    // its jump and impulses.
    template <class T, int Width>
    void impulse_dynamics_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* jump, const T* impulse,
        T restitution, const T* v_plus_bar, const T* impulse_bar,
        const ConstraintSettings<T>& settings, ConstrainedFactors<T, Width>& kept, T* q_bar,
        T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { jump, "v_plus input" }, { v_plus_bar, "v_plus_bar input" },
                { q_bar, "q_bar output" }, { v_bar, "v_bar output" } },
            { { impulse, "impulse input" } });
#endif
        const int nv = model.nv(), m = set.force_dimension();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const auto run = [&](const T* cotangent_of_impulse) {
            constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr), true,
                ConstraintExternal<T> { }, [&](auto& context, auto& block, int packed_robot) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_jump = block.input(jump, nv);
                    const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_v_bar = block.output(nv);
                    T* through = block.output(nv);
                    T* w = block.output(nv);
                    T* zero = block.output(nv);
                    T* w1 = block.output(nv);
                    T* scratch_tau = block.output(nv);
                    T* scratch_a_bar = block.output(nv);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                    // The lanes the forward poisoned (a NaN) stay poisoned here.
                    const T infinity = std::numeric_limits<T>::infinity();
                    for (int dof = 0; dof < nv; ++dof) {
                        const Pack<T, Width> value = load_pack_coordinate<T, Width>(pack_jump, dof);
                        context.aba_failed
                            = context.aba_failed || !((value < infinity) || (value > -infinity));
                    }
#endif
                    context.v_input = pack_v;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, kept);
                    block_axpy<T, Width>(w, pack_jump, T(1) + restitution, pack_v, nv);
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = through;
                    const auto solve = [&](const auto& with) {
                        return articulus::detail::algorithm_core::impulse_dynamics_cotangent(
                            context, with, pack_jump, impulse, w, pack_v_plus_bar,
                            cotangent_of_impulse, w1, scratch_tau, scratch_a_bar,
                            workspace.constraint_values(0, m), workspace.constraint_values(1, m));
                    };
                    if (cotangent_of_impulse != nullptr && cotangent_of_impulse == impulse_bar) {
                        const T tol_scale
                            = articulus::detail::algorithm_core::cotangent_redundant_tolerance_scale(
                                context, cotangent_of_impulse);
                        if (tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * tol_scale;
                            record_cotangent_status(workspace, packed_robot,
                                solve(articulus::detail::algorithm_core::stop_at_stall(attempt)),
                                tol_scale);
                        } else {
                            record_cotangent_status(
                                workspace, packed_robot, solve(settings), T(0));
                        }
                    } else {
                        record_cotangent_status(workspace, packed_robot, solve(settings));
                    }
                    block_axpy<T, Width>(
                        pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                    for (T* output : { pack_q_bar, pack_v_bar }) {
                        context.poison(output);
                    }
                    block.store(pack_q_bar, q_bar, nv);
                    block.store(pack_v_bar, v_bar, nv);
                });
        };
        run(impulse_bar);
        if (impulse_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
            auto d = constraint_batch(model, workspace, set, q,
                B * (static_cast<std::size_t>(m) + static_cast<std::size_t>(nv)));
            bool has_eta = false;
            project_cotangents(
                model, workspace, set, settings, q, d, impulse_bar, d.extra, &has_eta);
            run(d.extra);
            if (has_eta) {
                add_redundant_vjp_from_batch(
                    model, workspace, set, settings, q, d, impulse, impulse_bar, q_bar);
            }
        }
    }

    // ---- Direct solver: VJP from the forward's solution (skips free dynamics and forward solve)

    // constrained_aba_vjp() with the direct solver from the forward's a and lambda: runs CRBA,
    // the frames/J pass, dense factorization, cotangent solve and pullback, skipping free dynamics
    // and the forward solve.
    template <class T, int Width>
    void direct_constrained_aba_vjp_from_solution(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* a, const T* lambda, const T* a_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ConstraintExternal<T>& external = { })
    {
        const int nv = model.nv(), m = set.force_dimension();
        auto d = constraint_batch(model, workspace, set, q);
        constraint_maps(model, workspace, set, settings, q, d);
        T* w2 = workspace.constraint_values(1, m);
        bool has_eta = false;
        direct_solves(workspace, settings, d, a_bar, lambda_bar, T(-1), true, tau_bar, false, w2,
            T(-1), &has_eta);
        constraint_run(model, workspace, set, settings, q, references, true, external,
            [&](auto& context, auto& block, int packed_robot) {
                context.v_input = block.input(v, nv);
                const T* pack_a = block.input(a, nv);
                const T* pack_tau_bar = block.input(tau_bar, nv);
                T* pack_q_bar = block.output(nv);
                T* pack_v_bar = block.output(nv);
                T* scratch_tau = block.output(nv);
                T* scratch_a_bar = block.output(nv);
                context.q_bar_output = pack_q_bar;
                context.v_bar_output = pack_v_bar;
                context.a_bar_output = scratch_a_bar;
                articulus::detail::algorithm_core::contact_world_transforms(context);
                articulus::detail::algorithm_core::constrained_aba_pullback(context,
                    workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                    scratch_tau, w2, workspace.constraint_values(0, m), pack_tau_bar);
                block.store(pack_q_bar, q_bar, nv);
                block.store(pack_v_bar, v_bar, nv);
            });
        if (has_eta) {
            add_redundant_vjp_from_batch(
                model, workspace, set, settings, q, d, lambda, lambda_bar, q_bar);
        }
    }

    // constrained_step_vjp() with the direct solver from the forward's a, lambda and v_next.
    template <class T, int Width>
    void direct_constrained_step_vjp_from_solution(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* a, const T* lambda, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, const ConstraintSettings<T>& settings, T* q_bar,
        T* v_bar, T* tau_bar, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr)
    {
        validate_step(dt);
        step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
        auto& storage = workspace.step_storage();
        direct_constrained_aba_vjp_from_solution(model, workspace, set, q, v, a, lambda,
            storage.a_bar.data(), lambda_bar, settings, q_bar, v_bar, tau_bar, references,
            ConstraintExternal<T> { external_forces });
        if (applied != nullptr) {
            T* applied_q_bar = storage.da.data();
            detail::contact_jacobian_transpose_matvec_vjp(
                model, workspace, *applied, q, tau_bar, storage.dtau.data(), applied_q_bar);
            step_add_robots(model, workspace, applied_q_bar, q_bar);
        }
        step_reverse_finish(model, workspace, q_bar, v_bar);
    }

    // impulse_dynamics_vjp() with the direct solver from the forward's v_plus and impulse.
    template <class T, int Width>
    void direct_impulse_dynamics_vjp_from_solution(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* v_plus, const T* impulse, T restitution, const T* v_plus_bar, const T* impulse_bar,
        const ConstraintSettings<T>& settings, T* q_bar, T* v_bar)
    {
        const int nv = model.nv(), m = set.force_dimension();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t count = B * static_cast<std::size_t>(nv);
        auto d = constraint_batch(model, workspace, set, q, count);
        T* W1 = d.extra;
        T* w2 = workspace.constraint_values(1, m);
        constraint_maps(model, workspace, set, settings, q, d);
        bool has_eta = false;
        direct_solves(workspace, settings, d, v_plus_bar, impulse_bar, T(-1), true, W1, false, w2,
            T(-1), &has_eta);
        constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr), true,
            ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                const T* pack_v = block.input(v, nv);
                const T* pack_v_plus = block.input(v_plus, nv);
                const T* pack_w1 = block.input(W1, nv);
                const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                T* jump = block.output(nv);
                T* w = block.output(nv);
                T* zero = block.output(nv);
                T* pack_q_bar = block.output(nv);
                T* pack_v_bar = block.output(nv);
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
                articulus::detail::algorithm_core::contact_world_transforms(context);
                articulus::detail::algorithm_core::impulse_dynamics_pullback(context, jump, impulse,
                    w, pack_w1, scratch_tau, scratch_a_bar, w2, workspace.constraint_values(0, m));
                block_axpy<T, Width>(pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                block.store(pack_q_bar, q_bar, nv);
                block.store(pack_v_bar, v_bar, nv);
            });
        if (has_eta) {
            add_redundant_vjp_from_batch(
                model, workspace, set, settings, q, d, impulse, impulse_bar, q_bar);
        }
    }

    // ---- Direct solver: kept dense factors (compact tree-sparse M, Jc, frames, Cholesky) ----

    // Accumulate the redundant-contact null-space VJP into `q_bar` from kept dense factors.
    template <class T, int Width>
    void add_redundant_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
        const DirectFactors<T, Width>& kept, const T* lambda, const T* lambda_bar, T* q_bar)
    {
        if (lambda_bar == nullptr || !direct_factors_have_fallback(kept)) {
            return;
        }
        const int nv = model.nv(), m = set.force_dimension(), count = set.size();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t N = static_cast<std::size_t>(nv), K = static_cast<std::size_t>(m);
        if (B == 0 || K == 0) {
            return;
        }
        const std::size_t dense_size = articulus::detail::constraint_dense_size<T>(nv, m, count);
        const std::size_t stride = dense_size + 2 * N + 2 * K;
        T* scalar_scratch
            = workspace
                  .constraint_dense(static_cast<std::size_t>(workspace.thread_count()) * stride)
                  .data();
        const ModelView<T> mview = model.view();
        const ContactSetView<T> cview = set.view();
        std::vector<T> u_buf(B * N, T(0));
        std::vector<T> eta_buf(B * K, T(0));
        std::atomic<bool> any_eta { false };
        workspace.parallel_for_dynamic(kept.groups, [&](int pack, int worker) {
            const T* flag_scalars = reinterpret_cast<const T*>(kept.active_group(pack));
            if (!(static_cast<int>(flag_scalars[0]) & 1)) {
                return;
            }
            const int base = pack * Width;
            T* own = scalar_scratch + static_cast<std::size_t>(worker) * stride;
            T* bar = own + dense_size;
            T* eta = bar + K;
            T* u = eta + K;
            for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                const std::size_t robot = static_cast<std::size_t>(base + lane);
                auto direct
                    = load_direct_robot_from_factors(kept, mview, cview, settings, pack, lane, own);
                if (!articulus::detail::direct_singular(direct)) {
                    continue;
                }
                gather(lambda_bar, K, robot, bar);
                if (!articulus::detail::direct_split_cotangent(direct, bar, bar, eta)) {
                    continue;
                }
                any_eta.store(true, std::memory_order_relaxed);
                gather(lambda, K, robot, bar);
                articulus::detail::direct_multiplier_lift(direct, bar, u);
                scatter(u_buf.data(), N, robot, u);
                scatter(eta_buf.data(), K, robot, eta);
            }
        });
        if (any_eta.load(std::memory_order_relaxed)) {
            add_redundant_vjp_pass(
                model, workspace, set, settings, q, u_buf.data(), lambda, eta_buf.data(), q_bar);
        }
    }

    // Cotangent solve K (w1, y) = (b1, -lambda_bar), w2 = -y from kept dense factors (no CRBA,
    // no frames/J pass, no factorization; kept is never mutated).
    template <class T, int Width>
    void direct_cotangent_solve_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const ConstraintSettings<T>& settings,
        const DirectFactors<T, Width>& kept, const T* b1, const T* lambda_bar, T* w1, T* w2)
    {
        direct_solve_from_factors(model, workspace, set, settings, kept, b1, lambda_bar, T(-1),
            true, w1, false, w2, T(-1));
    }

    template <class T, int Width>
    ConstraintResult<T> direct_constrained_aba_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, const ConstraintSettings<T>& settings, DirectFactors<T, Width>& kept, T* a,
        T* lambda, const T* references = nullptr, const ConstraintExternal<T>& external = { })
    {
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        if (B == 0) {
            return { };
        }
        const int nv = model.nv();
        auto d = constraint_batch(model, workspace, set, q, 2 * B);
        return direct_run_keep_factors(model, workspace, set, settings, q, references, external, d,
            kept, a, true, static_cast<T*>(nullptr), lambda,
            [&](auto& context, auto& block, int packed_robot, T* r) {
                context.v_input = block.input(v, nv);
                context.tau_input = block.input(tau, nv);
                T* pack_a = block.output(nv);
                context.acceleration_output = pack_a;
                articulus::detail::algorithm_core::forward_velocities(context);
                articulus::detail::algorithm_core::constraint_free_dynamics(
                    context, workspace.root_acceleration(packed_robot), settings, r);
                block.store(pack_a, a, nv);
            });
    }

    template <class T, int Width>
    void direct_constrained_aba_vjp_from_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* a, const T* lambda, const T* a_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, const DirectFactors<T, Width>& kept, T* q_bar,
        T* v_bar, T* tau_bar, const T* references = nullptr,
        const ConstraintExternal<T>& external = { })
    {
        if (workspace.batch_size() == 0) {
            return;
        }
        const int nv = model.nv(), m = set.force_dimension();
        workspace.reserve_constraints(set.size(), m);
        T* w2 = workspace.constraint_values(1, m);
        direct_cotangent_solve_from_factors(
            model, workspace, set, settings, kept, a_bar, lambda_bar, tau_bar, w2);
        constraint_run(model, workspace, set, settings, q, references, true, external,
            [&](auto& context, auto& block, int packed_robot) {
                context.v_input = block.input(v, nv);
                const T* pack_a = block.input(a, nv);
                const T* pack_tau_bar = block.input(tau_bar, nv);
                T* pack_q_bar = block.output(nv);
                T* pack_v_bar = block.output(nv);
                T* scratch_tau = block.output(nv);
                T* scratch_a_bar = block.output(nv);
                context.q_bar_output = pack_q_bar;
                context.v_bar_output = pack_v_bar;
                context.a_bar_output = scratch_a_bar;
                articulus::detail::algorithm_core::contact_world_transforms(context);
                articulus::detail::algorithm_core::constrained_aba_pullback(context,
                    workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                    scratch_tau, w2, workspace.constraint_values(0, m), pack_tau_bar);
                block.store(pack_q_bar, q_bar, nv);
                block.store(pack_v_bar, v_bar, nv);
            });
        add_redundant_vjp_from_factors(
            model, workspace, set, settings, q, kept, lambda, lambda_bar, q_bar);
    }

    template <class T, int Width>
    ConstraintResult<T> direct_constrained_step_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, T dt, const ConstraintSettings<T>& settings, DirectFactors<T, Width>& kept,
        T* q_next, T* v_next, T* lambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr)
    {
        validate_step(dt);
        const T* effective = step_effective_torque(model, workspace, q, tau, applied);
        T* a = workspace.step_storage().a.data();
        const ConstraintResult<T> result
            = direct_constrained_aba_keep_factors(model, workspace, set, q, v, effective, settings,
                kept, a, lambda, references, ConstraintExternal<T> { external_forces });
        step_advance(model, workspace, q, v, a, dt, q_next, v_next);
        return result;
    }

    template <class T, int Width>
    void direct_constrained_step_vjp_from_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* a, const T* lambda, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, const ConstraintSettings<T>& settings,
        const DirectFactors<T, Width>& kept, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const T* external_forces = nullptr)
    {
        validate_step(dt);
        step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
        auto& storage = workspace.step_storage();
        direct_constrained_aba_vjp_from_factors(model, workspace, set, q, v, a, lambda,
            storage.a_bar.data(), lambda_bar, settings, kept, q_bar, v_bar, tau_bar, references,
            ConstraintExternal<T> { external_forces });
        if (applied != nullptr) {
            T* applied_q_bar = storage.da.data();
            detail::contact_jacobian_transpose_matvec_vjp(
                model, workspace, *applied, q, tau_bar, storage.dtau.data(), applied_q_bar);
            step_add_robots(model, workspace, applied_q_bar, q_bar);
        }
        step_reverse_finish(model, workspace, q_bar, v_bar);
    }

    template <class T, int Width>
    ConstraintResult<T> direct_impulse_dynamics_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        T restitution, const ConstraintSettings<T>& settings, DirectFactors<T, Width>& kept,
        T* v_plus, T* impulse, T* jump)
    {
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        if (B == 0) {
            return { };
        }
        const int nv = model.nv();
        std::copy(v, v + B * static_cast<std::size_t>(nv), v_plus);
        auto d = constraint_batch(model, workspace, set, q, 2 * B);
        return direct_run_keep_factors(model, workspace, set, settings, q,
            static_cast<const T*>(nullptr), ConstraintExternal<T> { }, d, kept, v_plus, true, jump,
            impulse, [&](auto& context, auto& block, int, T* r) {
                context.v_input = block.input(v, nv);
                articulus::detail::algorithm_core::forward_velocities(context);
                articulus::detail::algorithm_core::impulse_free_residual(
                    context, Pack<T, Width>(restitution), r);
            });
    }

    template <class T, int Width>
    void direct_impulse_dynamics_vjp_from_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* jump, const T* impulse, T restitution, const T* v_plus_bar, const T* impulse_bar,
        const ConstraintSettings<T>& settings, const DirectFactors<T, Width>& kept, T* q_bar,
        T* v_bar)
    {
        if (workspace.batch_size() == 0) {
            return;
        }
        const int nv = model.nv(), m = set.force_dimension();
        workspace.reserve_constraints(set.size(), m);
        T* w2 = workspace.constraint_values(1, m);
        T* W1 = workspace.step_storage().da.data();
        direct_cotangent_solve_from_factors(
            model, workspace, set, settings, kept, v_plus_bar, impulse_bar, W1, w2);
        constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr), true,
            ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                const T* pack_v = block.input(v, nv);
                const T* pack_jump = block.input(jump, nv);
                const T* pack_w1 = block.input(W1, nv);
                const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                T* w = block.output(nv);
                T* zero = block.output(nv);
                T* pack_q_bar = block.output(nv);
                T* pack_v_bar = block.output(nv);
                T* through = block.output(nv);
                T* scratch_tau = block.output(nv);
                T* scratch_a_bar = block.output(nv);
                block_axpy<T, Width>(w, pack_jump, T(1) + restitution, pack_v, nv);
                context.v_input = zero;
                context.dv_input = zero;
                context.q_bar_output = pack_q_bar;
                context.v_bar_output = pack_v_bar;
                context.a_bar_output = through;
                articulus::detail::algorithm_core::contact_world_transforms(context);
                articulus::detail::algorithm_core::impulse_dynamics_pullback(context, pack_jump,
                    impulse, w, pack_w1, scratch_tau, scratch_a_bar, w2,
                    workspace.constraint_values(0, m));
                block_axpy<T, Width>(pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                block.store(pack_q_bar, q_bar, nv);
                block.store(pack_v_bar, v_bar, nv);
            });
        add_redundant_vjp_from_factors(
            model, workspace, set, settings, q, kept, impulse, impulse_bar, q_bar);
    }

} // namespace articulus::simd::detail
