#pragma once

// clang-format off
/**
 * @file step.hpp
 * @brief Scalar semi-implicit Euler steps for unconstrained and constrained dynamics.
 *
 * @details
 * One step is @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$, with @f$a@f$
 * from `aba` (with optional body-local wrenches and given contact forces) for `step`, and from
 * `constrained_aba` (with optional Baumgarte references, applied contact forces
 * @f$\tau+J_a(q)^{\mathsf T}f_a@f$, and body-local wrenches) for `constrained_step`.
 *
 * Outputs may alias the matching inputs (`q_next` with `q`, `v_next` with `v`).
 * Scratch lives in `workspace` (zero per-call allocations).
 *
 * @see step_jvp.hpp, step_vjp.hpp, step_derivatives.hpp, simd/step.hpp, cuda/step.hpp
 */
// clang-format on

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/contacts.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void step_advance_scalar(const ModelView<T>& model, const T* q, const T* v, const T* a,
            T dt, T* q_next, T* v_next)
        {
            for (int i = 0; i < model.nv; ++i) {
                v_next[i] = v[i] + dt * a[i];
            }
            integrate(model, q, v_next, dt, q_next);
        }

        template <class T>
        void step_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
            const T* tau, T dt, const SpatialForce<T>* external_forces,
            const ContactForces<T>* contacts, T* q_next, T* v_next)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "step timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
#endif
            T* a = workspace.step_storage(static_cast<std::size_t>(model.nv));
            try {
                if (contacts != nullptr) {
                    aba(model, workspace, q, v, tau, external_forces, *contacts, a);
                } else {
                    aba(model, workspace, q, v, tau, external_forces, a);
                }
            } catch (...) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                if (q_next != nullptr) {
                    std::fill(q_next, q_next + model.nq, nan);
                }
                if (v_next != nullptr) {
                    std::fill(v_next, v_next + model.nv, nan);
                }
                throw;
            }
            step_advance_scalar(model, q, v, a, dt, q_next, v_next);
        }

        template <class T>
        ConstraintResult<T> constrained_step_impl(const ModelView<T>& model,
            Workspace<T>& workspace, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
            T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
            const T* references, const ContactForces<T>* applied,
            const SpatialForce<T>* external_forces)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "constrained_step timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            T* scratch = workspace.step_storage(nv * 2);
            T* a = scratch;
            T* tau_eff = scratch + nv;
            const T* tau_input = tau;
            if (applied != nullptr) {
                contact_jacobian_transpose_matvec(model, workspace, *applied, q, tau_eff);
                for (std::size_t i = 0; i < nv; ++i) {
                    tau_eff[i] += tau[i];
                }
                tau_input = tau_eff;
            }
            const ConstraintResult<T> result = constrained_aba(model, workspace, set, q, v,
                tau_input, settings, a, lambda, references, external_forces);
            step_advance_scalar(model, q, v, a, dt, q_next, v_next);
            return result;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief One semi-implicit Euler step:
     * @f$v'=v+\Delta t\,\mathrm{ABA}(q,v,\tau)@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$.
     */
    // clang-format on
    template <class T>
    void step(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T dt, T* q_next, T* v_next)
    {
        detail::step_impl(model, workspace, q, v, tau, dt,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next);
    }

    /** @overload */
    template <class T>
    void step(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        T dt, T* q_next, T* v_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        step(model.view(), workspace, q, v, tau, dt, q_next, v_next);
    }

    /** @brief With given contact forces. @overload */
    template <class T>
    void step(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T dt, const ContactForces<T>& contacts, T* q_next, T* v_next)
    {
        detail::step_impl(model, workspace, q, v, tau, dt,
            static_cast<const SpatialForce<T>*>(nullptr), &contacts, q_next, v_next);
    }

    /** @overload */
    template <class T>
    void step(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        T dt, const ContactForces<T>& contacts, T* q_next, T* v_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        step(model.view(), workspace, q, v, tau, dt, contacts, q_next, v_next);
    }

    /** @brief With body-local wrenches and optional contact forces (either may be null).
     * @overload
     */
    template <class T>
    void step(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T dt, const SpatialForce<T>* external_forces,
        const ContactForces<T>* contacts, T* q_next, T* v_next)
    {
        detail::step_impl(
            model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
    }

    /** @overload */
    template <class T>
    void step(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        T dt, const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        step(model.view(), workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
    }

    // clang-format off
    /**
     * @brief One semi-implicit Euler step of `constrained_aba`:
     * @f$(a,\lambda)=\mathrm{constrained\_aba}(q,v,\tau+J_a^{\mathsf T}f_a;f_{\mathrm{ext}})@f$,
     * @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_step(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
        return detail::constrained_step_impl(model, workspace, set, q, v, tau, dt, settings, q_next,
            v_next, lambda, references, applied, external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_step(model.view(), workspace, set, q, v, tau, dt, settings, q_next,
            v_next, lambda, references, applied, external_forces);
    }

} // namespace articulus
