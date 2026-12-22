#pragma once

// clang-format off
/**
 * @file step_derivatives.hpp
 * @brief Dense analytical Jacobians of scalar `step` and `constrained_step`.
 *
 * @details
 * For one semi-implicit Euler step @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$,
 * computes the dense @f$n_v\times n_v@f$ row-major Jacobians
 * @f$\partial q'/\partial(q,v,\tau)@f$ and @f$\partial v'/\partial(q,v,\tau)@f$
 * (and @f$\partial\lambda/\partial(q,v,\tau)@f$ for `constrained_step_derivatives`)
 * by composing `aba_derivatives` / `constrained_aba_derivatives` with the block-diagonal
 * `integrate` Jacobians at @f$v'@f$. Any output pointer may be null.
 *
 * @see step.hpp, step_jvp.hpp, step_vjp.hpp, aba_derivatives.hpp, constrained_dynamics_derivatives.hpp
 */
// clang-format on

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/detail/core/step_derivatives.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void step_derivatives_impl(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T dt,
            const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
            T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
            T* dv_next_dtau)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "step_derivatives timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t nv2 = nv * nv;
            const std::size_t scratch_matrices = (dv_next_dq == nullptr ? 1u : 0u)
                + (dv_next_dv == nullptr ? 1u : 0u) + (dv_next_dtau == nullptr ? 1u : 0u);
            T* scratch
                = scratch_matrices > 0 ? derivatives.step_storage(scratch_matrices * nv2) : nullptr;
            std::size_t offset = 0;
            T* da_dq = dv_next_dq != nullptr ? dv_next_dq : (scratch + (offset++) * nv2);
            T* da_dv = dv_next_dv != nullptr ? dv_next_dv : (scratch + (offset++) * nv2);
            T* da_dtau = dv_next_dtau != nullptr ? dv_next_dtau : (scratch + (offset++) * nv2);
            T* a = workspace.step_storage(nv);

            try {
                if (contacts != nullptr) {
                    aba_derivatives(model, workspace, derivatives, q, v, tau, external_forces,
                        *contacts, da_dq, da_dv, da_dtau, a);
                } else {
                    aba_derivatives(model, workspace, derivatives, q, v, tau, external_forces,
                        da_dq, da_dv, da_dtau, a);
                }
            } catch (...) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                if (q_next != nullptr) {
                    std::fill(q_next, q_next + model.nq, nan);
                }
                if (v_next != nullptr) {
                    std::fill(v_next, v_next + nv, nan);
                }
                for (T* matrix : { dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
                         dv_next_dtau }) {
                    if (matrix != nullptr) {
                        std::fill(matrix, matrix + nv2, nan);
                    }
                }
                throw;
            }
            algorithm_core::step_compose_derivatives(model, q, v, a, dt, da_dq, da_dv, da_dtau,
                q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
                dv_next_dtau);
        }

        template <class T>
        ConstraintResult<T> constrained_step_derivatives_impl(const ModelView<T>& model,
            Workspace<T>& workspace, DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next_dq,
            T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau,
            T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references,
            const SpatialForce<T>* external_forces)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "constrained_step_derivatives timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t nv2 = nv * nv;
            const bool need_q = (dq_next_dq != nullptr) || (dv_next_dq != nullptr);
            const bool need_v = (dq_next_dv != nullptr) || (dv_next_dv != nullptr);
            const bool need_tau = (dq_next_dtau != nullptr) || (dv_next_dtau != nullptr);
            const std::size_t scratch_matrices = (need_q && dv_next_dq == nullptr ? 1u : 0u)
                + (need_v && dv_next_dv == nullptr ? 1u : 0u)
                + (need_tau && dv_next_dtau == nullptr ? 1u : 0u);
            T* scratch
                = scratch_matrices > 0 ? derivatives.step_storage(scratch_matrices * nv2) : nullptr;
            std::size_t offset = 0;
            T* da_dq = need_q ? (dv_next_dq != nullptr ? dv_next_dq : (scratch + (offset++) * nv2))
                              : nullptr;
            T* da_dv = need_v ? (dv_next_dv != nullptr ? dv_next_dv : (scratch + (offset++) * nv2))
                              : nullptr;
            T* da_dtau = need_tau
                ? (dv_next_dtau != nullptr ? dv_next_dtau : (scratch + (offset++) * nv2))
                : nullptr;
            T* a = workspace.step_storage(nv);

            const ConstraintResult<T> result = constrained_aba_derivatives(model, workspace,
                derivatives, jvp, set, q, v, tau, settings, a, lambda, da_dq, da_dv, da_dtau,
                dlambda_dq, dlambda_dv, dlambda_dtau, references, external_forces);
            algorithm_core::step_compose_derivatives(model, q, v, a, dt, da_dq, da_dv, da_dtau,
                q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
                dv_next_dtau);
            return result;
        }

    } // namespace detail

    /** @brief Dense Jacobians of `step(q, v, tau, dt)` in `(q, v, tau)` (any output may be null).
     */
    template <class T>
    void step_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T dt, T* q_next,
        T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau)
    {
        detail::step_derivatives_impl(model, workspace, derivatives, q, v, tau, dt,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next, dq_next_dq, dq_next_dv,
            dq_next_dtau, dv_next_dq, dv_next_dv, dv_next_dtau);
    }

    /** @overload */
    template <class T>
    void step_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T dt, T* q_next,
        T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        step_derivatives(model.view(), workspace, derivatives, q, v, tau, dt, q_next, v_next,
            dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv, dv_next_dtau);
    }

    /** @brief With body-local wrenches and optional contact forces (either may be null).
     * @overload
     */
    template <class T>
    void step_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T dt,
        const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau)
    {
        detail::step_derivatives_impl(model, workspace, derivatives, q, v, tau, dt, external_forces,
            contacts, q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
            dv_next_dtau);
    }

    /** @overload */
    template <class T>
    void step_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T dt,
        const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        step_derivatives(model.view(), workspace, derivatives, q, v, tau, dt, external_forces,
            contacts, q_next, v_next, dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv,
            dv_next_dtau);
    }

    // clang-format off
    /**
     * @brief Dense Jacobians of `constrained_step(q, v, tau, dt)` in `(q, v, tau)` (any output may be null).
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_step_derivatives(const ModelView<T>& model,
        Workspace<T>& workspace, DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next_dq,
        T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
        return detail::constrained_step_derivatives_impl(model, workspace, derivatives, jvp, set, q,
            v, tau, dt, settings, q_next, v_next, lambda, dq_next_dq, dq_next_dv, dq_next_dtau,
            dv_next_dq, dv_next_dv, dv_next_dtau, dlambda_dq, dlambda_dv, dlambda_dtau, references,
            external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const T* q, const T* v, const T* tau, T dt, const ConstraintSettings<T>& settings,
        T* q_next, T* v_next, T* lambda, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau,
        T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau, T* dlambda_dq, T* dlambda_dv,
        T* dlambda_dtau, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::validate_jvp_workspace(model, jvp);
#endif
        return constrained_step_derivatives(model.view(), workspace, derivatives, jvp, set, q, v,
            tau, dt, settings, q_next, v_next, lambda, dq_next_dq, dq_next_dv, dq_next_dtau,
            dv_next_dq, dv_next_dv, dv_next_dtau, dlambda_dq, dlambda_dv, dlambda_dtau, references,
            external_forces);
    }

} // namespace articulus
