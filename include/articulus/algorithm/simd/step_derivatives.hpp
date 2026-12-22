#pragma once

// clang-format off
/**
 * @file step_derivatives.hpp
 * @brief Packed CPU SIMD dense Jacobians of `step` and `constrained_step`.
 *
 * @details
 * Robot-major dense @f$n_v\times n_v@f$ outputs (`out[(robot * nv + row) * nv + col]`),
 * matching `simd::aba_derivatives` and `simd::constrained_aba_derivatives`. Any output pointer
 * may be null; `q_next` may alias `q` and `v_next` may alias `v`.
 *
 * @see articulus::step_derivatives, articulus::constrained_step_derivatives, simd/step.hpp
 */
// clang-format on

#include <articulus/algorithm/detail/core/step_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/step.hpp>

#include <cstddef>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void step_compose_derivatives_batch(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T dt, const T* da_dq, const T* da_dv,
            const T* da_dtau, T* q_next, T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau,
            T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau)
        {
            const ModelView<T> view = model.view();
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t nv2 = nv * nv;
            for_each_step_robot(workspace, [&](int robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                articulus::detail::algorithm_core::step_compose_derivatives(view,
                    q != nullptr ? q + r * nq : nullptr, v + r * nv, a + r * nv, dt,
                    da_dq != nullptr ? da_dq + r * nv2 : nullptr,
                    da_dv != nullptr ? da_dv + r * nv2 : nullptr,
                    da_dtau != nullptr ? da_dtau + r * nv2 : nullptr,
                    q_next != nullptr ? q_next + r * nq : nullptr,
                    v_next != nullptr ? v_next + r * nv : nullptr,
                    dq_next_dq != nullptr ? dq_next_dq + r * nv2 : nullptr,
                    dq_next_dv != nullptr ? dq_next_dv + r * nv2 : nullptr,
                    dq_next_dtau != nullptr ? dq_next_dtau + r * nv2 : nullptr,
                    dv_next_dq != nullptr ? dv_next_dq + r * nv2 : nullptr,
                    dv_next_dv != nullptr ? dv_next_dv + r * nv2 : nullptr,
                    dv_next_dtau != nullptr ? dv_next_dtau + r * nv2 : nullptr);
            });
        }

        template <class T, int Width>
        void step_derivatives_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* tau, T dt, const T* external_forces,
            const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next_dq, T* dq_next_dv,
            T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            articulus::detail::require_finite_nonnegative(dt, "step_derivatives dt");
#endif
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t nv2 = nv * nv;
            const std::size_t scratch_matrices = (dv_next_dq == nullptr ? 1u : 0u)
                + (dv_next_dv == nullptr ? 1u : 0u) + (dv_next_dtau == nullptr ? 1u : 0u);
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            if (storage.derivative_matrices.size() < scratch_matrices * B * nv2) {
                storage.derivative_matrices.resize(scratch_matrices * B * nv2);
            }
            T* scratch = storage.derivative_matrices.data();
            std::size_t offset = 0;
            T* da_dq = dv_next_dq != nullptr ? dv_next_dq : (scratch + offset);
            if (dv_next_dq == nullptr) {
                offset += B * nv2;
            }
            T* da_dv = dv_next_dv != nullptr ? dv_next_dv : (scratch + offset);
            if (dv_next_dv == nullptr) {
                offset += B * nv2;
            }
            T* da_dtau = dv_next_dtau != nullptr ? dv_next_dtau : (scratch + offset);

            detail::aba_derivatives_impl<true>(
                model, workspace, q, v, tau, external_forces, da_dq, da_dv, da_dtau, a, contacts);
            step_compose_derivatives_batch(model, workspace, q, v, a, dt, da_dq, da_dv, da_dtau,
                q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
                dv_next_dtau);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_derivatives_impl(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next,
            T* lambda, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
            T* dv_next_dtau, T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references,
            const T* external_forces)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            articulus::detail::require_finite_nonnegative(dt, "constrained_step_derivatives dt");
#endif
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t nv2 = nv * nv;
            const bool need_q = (dq_next_dq != nullptr) || (dv_next_dq != nullptr);
            const bool need_v = (dq_next_dv != nullptr) || (dv_next_dv != nullptr);
            const bool need_tau = (dq_next_dtau != nullptr) || (dv_next_dtau != nullptr);
            const std::size_t scratch_matrices = (need_q && dv_next_dq == nullptr ? 1u : 0u)
                + (need_v && dv_next_dv == nullptr ? 1u : 0u)
                + (need_tau && dv_next_dtau == nullptr ? 1u : 0u);
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            if (storage.derivative_matrices.size() < scratch_matrices * B * nv2) {
                storage.derivative_matrices.resize(scratch_matrices * B * nv2);
            }
            T* scratch = storage.derivative_matrices.data();
            std::size_t offset = 0;
            T* da_dq = need_q ? (dv_next_dq != nullptr ? dv_next_dq : (scratch + offset)) : nullptr;
            if (need_q && dv_next_dq == nullptr) {
                offset += B * nv2;
            }
            T* da_dv = need_v ? (dv_next_dv != nullptr ? dv_next_dv : (scratch + offset)) : nullptr;
            if (need_v && dv_next_dv == nullptr) {
                offset += B * nv2;
            }
            T* da_dtau = need_tau ? (dv_next_dtau != nullptr ? dv_next_dtau : (scratch + offset))
                                  : nullptr;

            const ConstraintResult<T> result = constrained_aba_derivatives(model, workspace, set, q,
                v, tau, settings, a, lambda, da_dq, da_dv, da_dtau, dlambda_dq, dlambda_dv,
                dlambda_dtau, references, external_forces);
            step_compose_derivatives_batch(model, workspace, q, v, a, dt, da_dq, da_dv, da_dtau,
                q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
                dv_next_dtau);
            return result;
        }

    } // namespace detail

    /** @brief Dense Jacobians of `simd::step` in `(q, v, tau)` (any output may be null). */
    template <class T, int Width>
    void step_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, T dt, T* q_next, T* v_next, T* dq_next_dq, T* dq_next_dv,
        T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau)
    {
        detail::step_derivatives_impl(model, workspace, q, v, tau, dt,
            static_cast<const T*>(nullptr), static_cast<const ContactForces<T>*>(nullptr), q_next,
            v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv, dv_next_dtau);
    }

    /** @brief With body-local wrenches and optional contact forces (either may be null).
     * @overload
     */
    template <class T, int Width>
    void step_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts,
        T* q_next, T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq,
        T* dv_next_dv, T* dv_next_dtau)
    {
        detail::step_derivatives_impl(model, workspace, q, v, tau, dt, external_forces, contacts,
            q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
            dv_next_dtau);
    }

    /** @brief Dense Jacobians of `simd::constrained_step` in `(q, v, tau)` (any output may be
     * null). */
    template <class T, int Width>
    ConstraintResult<T> constrained_step_derivatives(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau, T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau,
        const T* references = nullptr, const T* external_forces = nullptr)
    {
        return detail::constrained_step_derivatives_impl(model, workspace, set, q, v, tau, dt,
            settings, q_next, v_next, lambda, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq,
            dv_next_dv, dv_next_dtau, dlambda_dq, dlambda_dv, dlambda_dtau, references,
            external_forces);
    }

} // namespace articulus::simd
