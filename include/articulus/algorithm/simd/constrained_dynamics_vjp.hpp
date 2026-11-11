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
            const articulus::detail::algorithm_core::ConstraintStatus<Pack<T, Width>>& status)
        {
            T residual { };
            const int base = packed_robot * Width;
            for (int lane = 0; lane < Width && base + lane < workspace.batch_size(); ++lane) {
                const T value = status.residual_squared.lane(lane);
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
        template <ArrayLayout Layout, class T, int Width>
        void constraint_maps(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d)
        {
            begin_frame_pass(d);
            constraint_run<Layout>(model, workspace, set, settings, q,
                static_cast<const T*>(nullptr), false, ConstraintExternal<T> { },
                [&](auto& context, auto&, int) {
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    constraint_frame_pass(context, d);
                });
        }

        // `given` (contact batch array) onto what can change least-norm frame forces, each robot's
        // To P From given, into `projected`.
        template <ArrayLayout Layout, class T, int Width>
        void project_cotangents(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d, const T* given, T* projected)
        {
            const std::size_t B = d.B, K = d.K;
            constraint_maps<Layout>(model, workspace, set, settings, q, d);
            workspace.parallel_for(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                gather<Layout>(given, K, B, robot, vectors);
                if (articulus::detail::direct_singular(direct)) {
                    articulus::detail::direct_project_cotangent(direct, vectors, vectors);
                }
                scatter<Layout>(projected, K, B, robot, vectors);
            });
        }

        // The direct solves of a cotangent: each robot's K (w1, y) = (b1, -lambda_bar), with
        // lambda_bar projected for redundant contacts; w1 into `w1_out` and w2 = -y into `w2_out`.
        template <ArrayLayout Layout, class T, int Width>
        void direct_cotangent(Workspace<T, Width>& workspace, const ConstraintSettings<T>& settings,
            ConstraintBatch<T>& d, const T* b1_in, const T* lambda_bar, T* w1_out, T* w2_out)
        {
            direct_solves<Layout>(workspace, settings, d, b1_in, lambda_bar, T(-1), true, w1_out,
                false, w2_out, T(-1));
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> constrained_aba_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* a_bar, const T* lambda_bar,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
            const T* references, const ConstraintExternal<T>& external = { })
        {
            const int nv = model.nv(), m = set.force_dimension();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            if (settings.solver == ConstraintSolver::Direct) {
                const ConstraintResult<T> result = constrained_aba<Layout>(
                    model, workspace, set, q, v, tau, settings, a, lambda, references, external);
                auto d = constraint_batch<Layout>(model, workspace, set, q, 2 * B);
                T* w2 = workspace.constraint_values(1, m);
                constraint_maps<Layout>(model, workspace, set, settings, q, d);
                direct_cotangent<Layout>(workspace, settings, d, a_bar, lambda_bar, tau_bar, w2);
                constraint_run<Layout>(model, workspace, set, settings, q, references, true,
                    external, [&](auto& context, auto& block, int packed_robot) {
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
                return result;
            }
            const auto run = [&](const T* cotangent_of_lambda) {
                return constraint_run<Layout>(model, workspace, set, settings, q, references, true,
                    external, [&](auto& context, auto& block, int packed_robot) {
                        context.v_input = block.input(v, nv);
                        context.tau_input = block.input(tau, nv);
                        const T* pack_a_bar = block.input(a_bar, nv);
                        T* pack_a = block.output(nv);
                        T* pack_q_bar = block.output(nv);
                        T* pack_v_bar = block.output(nv);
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
                        // The first attempt with a force cotangent stops at its first stall: the
                        // projected rerun takes over.
                        const auto solve = [&](const auto& with) {
                            return articulus::detail::algorithm_core::constrained_aba_cotangent(
                                context, root, with, pack_a, lambda, pack_a_bar,
                                cotangent_of_lambda, scratch_tau, workspace.constraint_values(0, m),
                                workspace.constraint_values(1, m), pack_tau_bar);
                        };
                        record_cotangent_status(workspace, packed_robot,
                            cotangent_of_lambda != nullptr && cotangent_of_lambda == lambda_bar
                                ? solve(articulus::detail::algorithm_core::stop_at_stall(settings))
                                : solve(settings));
                        for (T* output : { pack_a, pack_q_bar, pack_v_bar, pack_tau_bar }) {
                            context.poison(output);
                        }
                        block.store(pack_a, a, nv);
                        block.store(pack_q_bar, q_bar, nv);
                        block.store(pack_v_bar, v_bar, nv);
                        block.store(pack_tau_bar, tau_bar, nv);
                    });
            };
            ConstraintResult<T> result = run(lambda_bar);
            if (lambda_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
                auto d = constraint_batch<Layout>(
                    model, workspace, set, q, B * static_cast<std::size_t>(m));
                project_cotangents<Layout>(
                    model, workspace, set, settings, q, d, lambda_bar, d.extra);
                result = run(d.extra);
            }
            return result;
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* v_plus_bar, const T* impulse_bar,
            const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* q_bar, T* v_bar)
        {
            const int nv = model.nv(), m = set.force_dimension();
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t count = B * static_cast<std::size_t>(nv);
            if (settings.solver == ConstraintSolver::Direct) {
                const ConstraintResult<T> result = impulse_dynamics<Layout>(
                    model, workspace, set, q, v, restitution, settings, v_plus, impulse);
                auto d = constraint_batch<Layout>(model, workspace, set, q, 2 * B + count);
                T* W1 = d.extra + 2 * B;
                T* w2 = workspace.constraint_values(1, m);
                constraint_maps<Layout>(model, workspace, set, settings, q, d);
                direct_cotangent<Layout>(workspace, settings, d, v_plus_bar, impulse_bar, W1, w2);
                constraint_run<Layout>(model, workspace, set, settings, q,
                    static_cast<const T*>(nullptr), true, ConstraintExternal<T> { },
                    [&](auto& context, auto& block, int) {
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
                        articulus::detail::algorithm_core::impulse_dynamics_pullback(context, jump,
                            impulse, w, pack_w1, scratch_tau, scratch_a_bar, w2,
                            workspace.constraint_values(0, m));
                        block_axpy<T, Width>(
                            pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                        block.store(pack_q_bar, q_bar, nv);
                        block.store(pack_v_bar, v_bar, nv);
                    });
                return result;
            }
            const auto run = [&](const T* cotangent_of_impulse) {
                return constraint_run<Layout>(model, workspace, set, settings, q,
                    static_cast<const T*>(nullptr), true, ConstraintExternal<T> { },
                    [&](auto& context, auto& block, int packed_robot) {
                        const T* pack_v = block.input(v, nv);
                        const T* pack_v_plus_bar = block.input(v_plus_bar, nv);
                        T* jump = block.output(nv);
                        T* pack_q_bar = block.output(nv);
                        T* pack_v_bar = block.output(nv);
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
                        // As in constrained_aba_vjp: the first attempt stops at its first stall.
                        const auto solve = [&](const auto& with) {
                            return articulus::detail::algorithm_core::impulse_dynamics_cotangent(
                                context, with, jump, impulse, w, pack_v_plus_bar,
                                cotangent_of_impulse, w1, scratch_tau, scratch_a_bar,
                                workspace.constraint_values(0, m),
                                workspace.constraint_values(1, m));
                        };
                        record_cotangent_status(workspace, packed_robot,
                            cotangent_of_impulse != nullptr && cotangent_of_impulse == impulse_bar
                                ? solve(articulus::detail::algorithm_core::stop_at_stall(settings))
                                : solve(settings));
                        block_axpy<T, Width>(jump, jump, T(1), pack_v, nv);
                        block_axpy<T, Width>(
                            pack_v_bar, pack_v_plus_bar, T(1) + restitution, through, nv);
                        for (T* output : { jump, pack_q_bar, pack_v_bar }) {
                            context.poison(output);
                        }
                        block.store(jump, v_plus, nv);
                        block.store(pack_q_bar, q_bar, nv);
                        block.store(pack_v_bar, v_bar, nv);
                    });
            };
            ConstraintResult<T> result = run(impulse_bar);
            if (impulse_bar != nullptr && cotangents_unconverged(workspace, settings.tolerance)) {
                auto d = constraint_batch<Layout>(
                    model, workspace, set, q, B * static_cast<std::size_t>(m));
                project_cotangents<Layout>(
                    model, workspace, set, settings, q, d, impulse_bar, d.extra);
                result = run(d.extra);
            }
            return result;
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_vjp`, for every robot (coordinate-major arrays). */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* a_bar,
        const T* lambda_bar, const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar,
        T* v_bar, T* tau_bar, const T* references = nullptr, const T* external_forces = nullptr)
    {
        return detail::constrained_aba_vjp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, tau, a_bar, lambda_bar, settings, a, lambda, q_bar, v_bar, tau_bar, references,
            detail::ConstraintExternal<T> { external_forces });
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics_vjp`, for every robot (coordinate-major arrays). */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* v_plus_bar,
        const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* q_bar, T* v_bar)
    {
        return detail::impulse_dynamics_vjp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, restitution, v_plus_bar, impulse_bar, settings, v_plus, impulse, q_bar, v_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        ConstraintResult<T> constrained_aba_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* a_bar, const T* lambda_bar,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
            const T* references = nullptr, const T* external_forces = nullptr)
        {
            return simd::detail::constrained_aba_vjp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, tau, a_bar, lambda_bar, settings, a, lambda, q_bar, v_bar, tau_bar,
                references, simd::detail::ConstraintExternal<T> { external_forces });
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* v_plus_bar, const T* impulse_bar,
            const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* q_bar, T* v_bar)
        {
            return simd::detail::impulse_dynamics_vjp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, restitution, v_plus_bar, impulse_bar, settings, v_plus, impulse, q_bar,
                v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
