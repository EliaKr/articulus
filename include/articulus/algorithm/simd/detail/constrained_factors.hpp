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
                        const Pack<T, Width> value
                            = load_coordinate<T, Width>(pack_a, dof, context.io_batch_size, 0);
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
                    // As in constrained_aba_vjp: the first attempt with a force cotangent stops
                    // at its first stall, and the projected rerun takes over.
                    const auto solve = [&](const auto& with) {
                        return articulus::detail::algorithm_core::constrained_aba_cotangent(context,
                            root, with, pack_a, lambda, pack_a_bar, cotangent_of_lambda,
                            scratch_tau, workspace.constraint_values(0, m),
                            workspace.constraint_values(1, m), pack_tau_bar);
                    };
                    record_cotangent_status(workspace, packed_robot,
                        cotangent_of_lambda != nullptr && cotangent_of_lambda == lambda_bar
                            ? solve(articulus::detail::algorithm_core::stop_at_stall(settings))
                            : solve(settings));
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
            auto d = constraint_batch(model, workspace, set, q, B * static_cast<std::size_t>(m));
            project_cotangents(model, workspace, set, settings, q, d, lambda_bar, d.extra);
            run(d.extra);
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
        step_axpy(v, dt, a, v_next, step_size(model, workspace));
        step_integrate(model, workspace, q, v_next, dt, q_next);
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
            step_add(applied_q_bar, q_bar, step_size(model, workspace));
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
                        const Pack<T, Width> value
                            = load_coordinate<T, Width>(pack_jump, dof, context.io_batch_size, 0);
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
                    // As in impulse_dynamics_vjp: the first attempt stops at its first stall.
                    const auto solve = [&](const auto& with) {
                        return articulus::detail::algorithm_core::impulse_dynamics_cotangent(
                            context, with, pack_jump, impulse, w, pack_v_plus_bar,
                            cotangent_of_impulse, w1, scratch_tau, scratch_a_bar,
                            workspace.constraint_values(0, m), workspace.constraint_values(1, m));
                    };
                    record_cotangent_status(workspace, packed_robot,
                        cotangent_of_impulse != nullptr && cotangent_of_impulse == impulse_bar
                            ? solve(articulus::detail::algorithm_core::stop_at_stall(settings))
                            : solve(settings));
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
            auto d = constraint_batch(model, workspace, set, q, B * static_cast<std::size_t>(m));
            project_cotangents(model, workspace, set, settings, q, d, impulse_bar, d.extra);
            run(d.extra);
        }
    }

} // namespace articulus::simd::detail
