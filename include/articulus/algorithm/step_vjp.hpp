#pragma once

// clang-format off
/**
 * @file step_vjp.hpp
 * @brief Reverse-mode derivatives (VJPs) of scalar `step` and `constrained_step`.
 *
 * @see step.hpp, step_jvp.hpp, step_derivatives.hpp
 */
// clang-format on

#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/step.hpp>

#include <cstddef>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void step_vjp_integrate_pullback(const ModelView<T>& model, const T* q, const T* v_next,
            T dt, const T* q_next_bar, const T* v_next_bar, T* q_bar_int, T* v_bar_tot, T* a_bar)
        {
            const int nv = model.nv;
            if (q_next_bar != nullptr) {
                integrate_vjp(model, q, v_next, dt, q_next_bar, q_bar_int, v_bar_tot);
            } else {
                for (int i = 0; i < nv; ++i) {
                    q_bar_int[i] = T(0);
                    v_bar_tot[i] = T(0);
                }
            }
            for (int i = 0; i < nv; ++i) {
                if (v_next_bar != nullptr) {
                    v_bar_tot[i] += v_next_bar[i];
                }
                a_bar[i] = dt * v_bar_tot[i];
            }
        }

        template <class T>
        void step_vjp_impl(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
            const T* q, const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
            const T* v_next_bar, const SpatialForce<T>* external_forces,
            const ContactForces<T>* contacts, T* q_bar, T* v_bar, T* tau_bar,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_vjp_workspace(model, vjp);
            require_finite_nonnegative(dt, "step_vjp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_finite_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next input");
            require_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar output");
            if (param_cotangents != nullptr) {
                validate_parameter_cotangents(model, *param_cotangents, true);
            }
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            T* scratch = workspace.step_storage(nv * 4);
            T* q_bar_int = scratch;
            T* v_bar_tot = scratch + nv;
            T* a_bar = scratch + nv * 2;
            T* a_discard = scratch + nv * 3;
            step_vjp_integrate_pullback(
                model, q, v_next, dt, q_next_bar, v_next_bar, q_bar_int, v_bar_tot, a_bar);
            aba_vjp_unchecked(model, workspace, vjp, q, v, tau, a_bar, external_forces, a_discard,
                tau_bar, q_bar, v_bar, contacts, param_cotangents);
            for (std::size_t i = 0; i < nv; ++i) {
                if (q_bar != nullptr) {
                    q_bar[i] += q_bar_int[i];
                }
                if (v_bar != nullptr) {
                    v_bar[i] += v_bar_tot[i];
                }
            }
        }

        template <class T>
        ConstraintResult<T> constrained_step_vjp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q,
            const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
            const T* v_next_bar, const T* lambda_bar, const ConstraintSettings<T>& settings,
            T* lambda, T* q_bar, T* v_bar, T* tau_bar, const T* references,
            const ContactForces<T>* applied, const SpatialForce<T>* external_forces,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_vjp_workspace(model, vjp);
            require_finite_nonnegative(dt, "constrained_step_vjp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_finite_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next input");
            require_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar output");
            if (param_cotangents != nullptr) {
                validate_parameter_cotangents(model, *param_cotangents, true);
            }
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            T* scratch = workspace.step_storage(nv * 6);
            T* q_bar_int = scratch;
            T* v_bar_tot = scratch + nv;
            T* a_bar = scratch + nv * 2;
            T* a_discard = scratch + nv * 3;
            T* tau_eff = scratch + nv * 4;
            T* q_bar_applied = scratch + nv * 5;

            step_vjp_integrate_pullback(
                model, q, v_next, dt, q_next_bar, v_next_bar, q_bar_int, v_bar_tot, a_bar);

            const T* tau_input = tau;
            if (applied != nullptr) {
                contact_jacobian_transpose_matvec(model, workspace, *applied, q, tau_eff);
                for (std::size_t i = 0; i < nv; ++i) {
                    tau_eff[i] += tau[i];
                }
                tau_input = tau_eff;
            }

            const ConstraintResult<T> result = constrained_aba_vjp_impl(model, workspace, vjp, set,
                q, v, tau_input, a_bar, lambda_bar, settings, a_discard, lambda, q_bar, v_bar,
                tau_bar, param_cotangents, references, external_forces);

            if (applied != nullptr) {
                contact_jacobian_transpose_matvec_vjp_impl(model, workspace, *applied, q, tau_bar,
                    tau_eff, q_bar != nullptr ? q_bar_applied : static_cast<T*>(nullptr),
                    param_cotangents, false);
                if (q_bar != nullptr) {
                    for (std::size_t i = 0; i < nv; ++i) {
                        q_bar[i] += q_bar_applied[i];
                    }
                }
            }
            for (std::size_t i = 0; i < nv; ++i) {
                if (q_bar != nullptr) {
                    q_bar[i] += q_bar_int[i];
                }
                if (v_bar != nullptr) {
                    v_bar[i] += v_bar_tot[i];
                }
            }
            return result;
        }

    } // namespace detail

    /** @brief Reverse-mode cotangents of `step` for `(q_next_bar, v_next_bar)` (either may be
     * null). */
    template <class T>
    void step_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp_impl(model, workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_bar, v_bar, tau_bar);
    }

    /** @overload */
    template <class T>
    void step_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        T* q_bar, T* v_bar, T* tau_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        step_vjp(model.view(), workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar,
            v_bar, tau_bar);
    }

    /** @brief With given contact forces (`contacts.cotangents` receives force
     * cotangents). @overload */
    template <class T>
    void step_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const ContactForces<T>& contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp_impl(model, workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            static_cast<const SpatialForce<T>*>(nullptr), &contacts, q_bar, v_bar, tau_bar);
    }

    /** @overload */
    template <class T>
    void step_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const ContactForces<T>& contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        step_vjp(model.view(), workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            contacts, q_bar, v_bar, tau_bar);
    }

    /** @brief With body-local wrenches and optional contact forces (either may be null).
     * @overload
     */
    template <class T>
    void step_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const SpatialForce<T>* external_forces,
        const ContactForces<T>* contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp_impl(model, workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            external_forces, contacts, q_bar, v_bar, tau_bar);
    }

    /** @overload */
    template <class T>
    void step_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_bar,
        T* v_bar, T* tau_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        step_vjp(model.view(), workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            external_forces, contacts, q_bar, v_bar, tau_bar);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T>
    void step_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T>& param_cotangents, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::step_vjp_impl(model, workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            external_forces, contacts, q_bar, v_bar, tau_bar, &param_cotangents);
    }

    /** @overload */
    template <class T>
    void step_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        T* q_bar, T* v_bar, T* tau_bar, ParameterCotangents<T>& param_cotangents,
        const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        step_vjp(model.view(), workspace, vjp, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar,
            v_bar, tau_bar, param_cotangents, external_forces, contacts);
    }

    /** @brief Reverse-mode cotangents of `constrained_step` for `(q_next_bar, v_next_bar,
     * lambda_bar)`. */
    template <class T>
    ConstraintResult<T> constrained_step_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
        return detail::constrained_step_vjp_impl(model, workspace, vjp, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references,
            applied, external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        return constrained_step_vjp(model.view(), workspace, vjp, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references,
            applied, external_forces);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T>
    ConstraintResult<T> constrained_step_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T>& param_cotangents, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
        return detail::constrained_step_vjp_impl(model, workspace, vjp, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references,
            applied, external_forces, &param_cotangents);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T>& param_cotangents, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        return constrained_step_vjp(model.view(), workspace, vjp, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar,
            param_cotangents, references, applied, external_forces);
    }

} // namespace articulus
