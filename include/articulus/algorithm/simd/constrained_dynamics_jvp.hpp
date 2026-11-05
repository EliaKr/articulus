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

namespace articulus::simd
{

    namespace detail
    {

        // The direct solves of a tangent: `rhs(context, block, packed_robot, R, Rc)` writes the
        // right-hand side's coordinates into R (batch layout) and its contact rows into Rc; then
        // each robot's x and y go to x_out and y_out.
        template <ArrayLayout Layout, class T, int Width, class Rhs>
        void direct_tangent(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const T* references, ConstraintBatch<T>& d, T* x_out, T* y_out, Rhs&& rhs)
        {
            const std::size_t B = d.B, N = d.N, K = d.K;
            T* R = d.extra + 2 * B;
            T* Rc = workspace.constraint_values(1, set.force_dimension());
            begin_frame_pass(d);
            constraint_run<Layout>(model, workspace, set, settings, q, references, false,
                [&](auto& context, auto& block, int packed_robot) {
                    rhs(context, block, packed_robot, R, Rc);
                    constraint_frame_pass(context, d);
                });
            workspace.parallel_for(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                T* b1 = vectors;
                T* b2 = b1 + N;
                T* x = b2 + K;
                T* y = x + N;
                gather<Layout>(R, N, B, robot, b1);
                gather<Layout>(Rc, K, B, robot, b2);
                articulus::detail::direct_solve(direct, b1, b2, x, y);
                scatter<Layout>(x_out, N, B, robot, x, true);
                scatter<Layout>(y_out, K, B, robot, y);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> constrained_aba_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
            const T* references)
        {
            const int nv = model.nv(), m = set.force_dimension();
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
                const ConstraintResult<T> result = constrained_aba<Layout>(
                    model, workspace, set, q, v, tau, settings, a, lambda, references);
                auto d = constraint_batch<Layout>(
                    model, workspace, set, q, 2 * B + B * static_cast<std::size_t>(nv));
                std::fill(da, da + B * static_cast<std::size_t>(nv), T(0));
                direct_tangent<Layout>(model, workspace, set, settings, q, references, d, da,
                    dlambda, [&](auto& context, auto& block, int packed_robot, T* R, T* Rc) {
                        context.v_input = block.input(v, nv);
                        const T* pack_a = block.input(a, nv);
                        context.dq_input = block.input(dq, nv);
                        context.dv_input = block.input(dv, nv);
                        const T* pack_dtau = block.input(dtau, nv);
                        T* scratch_tau = block.output(nv);
                        T* rhs = block.output(nv);
                        articulus::detail::algorithm_core::contact_world_transforms(context);
                        articulus::detail::algorithm_core::constrained_aba_tangent_rhs(context,
                            workspace.root_acceleration(packed_robot), settings, pack_a, lambda,
                            pack_dtau, scratch_tau, rhs, workspace.constraint_values(0, m), Rc);
                        block.store(rhs, R, nv);
                    });
                return result;
            }
            return constraint_run<Layout>(model, workspace, set, settings, q, references, false,
                [&](auto& context, auto& block, int packed_robot) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_dtau = block.input(dtau, nv);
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
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    articulus::detail::algorithm_core::constrained_aba_tangent(context, root,
                        settings, pack_a, lambda, pack_dtau, scratch_tau, rhs,
                        workspace.constraint_values(0, m), workspace.constraint_values(1, m),
                        pack_da, dlambda);
                    context.poison(pack_a);
                    context.poison(pack_da);
                    block.store(pack_a, a, nv);
                    block.store(pack_da, da, nv);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* dq, const T* dv, const ConstraintSettings<T>& settings,
            T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
        {
            const int nv = model.nv(), m = set.force_dimension();
            if (settings.solver == ConstraintSolver::Direct) {
                const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
                const std::size_t count = B * static_cast<std::size_t>(nv);
                const ConstraintResult<T> result = impulse_dynamics<Layout>(
                    model, workspace, set, q, v, restitution, settings, v_plus, impulse);
                auto d = constraint_batch<Layout>(model, workspace, set, q, 2 * B + count);
                std::copy(dv, dv + count, dv_plus);
                direct_tangent<Layout>(model, workspace, set, settings, q,
                    static_cast<const T*>(nullptr), d, dv_plus, dimpulse,
                    [&](auto& context, auto& block, int, T* R, T* Rc) {
                        const T* pack_v = block.input(v, nv);
                        const T* pack_v_plus = block.input(v_plus, nv);
                        const T* pack_dv = block.input(dv, nv);
                        context.dq_input = block.input(dq, nv);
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
                return result;
            }
            return constraint_run<Layout>(model, workspace, set, settings, q,
                static_cast<const T*>(nullptr), false,
                [&](auto& context, auto& block, int packed_robot) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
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
                    block_axpy<T, Width>(dw, zero, T(1) + restitution, pack_dv, nv);
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::impulse_dynamics_tangent(context, settings,
                        jump, impulse, w, dw, scratch_tau, rhs, workspace.constraint_values(0, m),
                        workspace.constraint_values(1, m), djump, dimpulse);
                    block_axpy<T, Width>(jump, jump, T(1), pack_v, nv);
                    block_axpy<T, Width>(djump, djump, T(1), pack_dv, nv);
                    context.poison(jump);
                    context.poison(djump);
                    block.store(jump, v_plus, nv);
                    block.store(djump, dv_plus, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_jvp`, for every robot (coordinate-major arrays). */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr)
    {
        return detail::constrained_aba_jvp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, tau, dq, dv, dtau, settings, a, lambda, da, dlambda, references);
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics_jvp`, for every robot (coordinate-major arrays). */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution, const T* dq, const T* dv,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
    {
        return detail::impulse_dynamics_jvp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, restitution, dq, dv, settings, v_plus, impulse, dv_plus, dimpulse);
    }

    namespace robot_major
    {

        template <class T, int Width>
        ConstraintResult<T> constrained_aba_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau,
            const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
            const T* references = nullptr)
        {
            return simd::detail::constrained_aba_jvp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, tau, dq, dv, dtau, settings, a, lambda, da, dlambda, references);
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const T* dq, const T* dv, const ConstraintSettings<T>& settings,
            T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
        {
            return simd::detail::impulse_dynamics_jvp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, restitution, dq, dv, settings, v_plus, impulse, dv_plus, dimpulse);
        }

    } // namespace robot_major

} // namespace articulus::simd
