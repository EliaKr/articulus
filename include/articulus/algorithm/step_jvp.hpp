#pragma once

// clang-format off
/**
 * @file step_jvp.hpp
 * @brief Forward-mode derivatives (JVPs) of scalar `step` and `constrained_step`.
 *
 * @see step.hpp, step_vjp.hpp, step_derivatives.hpp
 */
// clang-format on

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/step.hpp>

#include <cstddef>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void step_advance_jvp_scalar(const ModelView<T>& model, const T* q, const T* v, const T* a,
            const T* dq, const T* dv, const T* da, T dt, T* q_next, T* v_next, T* dq_next,
            T* dv_next)
        {
            for (int i = 0; i < model.nv; ++i) {
                v_next[i] = v[i] + dt * a[i];
                dv_next[i] = (dv != nullptr ? dv[i] : T(0)) + dt * da[i];
            }
            integrate_jvp(model, q, v_next, dt, dq, dv_next, q_next, dq_next);
        }

        template <class T>
        void step_advance_jvp_group_scalar(const ModelView<T>& model, const T* q, const T* v,
            const T* a, const TangentGroup<T>& tangents, const T* da, T dt, T* q_next, T* v_next,
            T* dq_next, T* dv_next)
        {
            const int nv = model.nv;
            const std::size_t nv_size = static_cast<std::size_t>(nv);
            for (int i = 0; i < nv; ++i) {
                v_next[i] = v[i] + dt * a[i];
            }
            if (q_next != nullptr) {
                integrate(model, q, v_next, dt, q_next);
            }
            for (int k = 0; k < tangents.count; ++k) {
                const T* dq_k = tangents.dq != nullptr ? tangents.dq + k * nv_size : nullptr;
                const T* dv_k = tangents.dv != nullptr ? tangents.dv + k * nv_size : nullptr;
                const T* da_k = da + k * nv_size;
                T* dq_next_k = dq_next + k * nv_size;
                T* dv_next_k = dv_next + k * nv_size;
                for (int i = 0; i < nv; ++i) {
                    dv_next_k[i] = (dv_k != nullptr ? dv_k[i] : T(0)) + dt * da_k[i];
                }
                integrate_jvp(
                    model, q, v_next, dt, dq_k, dv_next_k, static_cast<T*>(nullptr), dq_next_k);
            }
        }

        template <class T>
        void step_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
            const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
            const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
            const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next, T* dv_next,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_jvp_workspace(model, jvp);
            require_finite_nonnegative(dt, "step_jvp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
            require_buffer(dq_next, static_cast<std::size_t>(model.nv), "dq_next output");
            require_buffer(dv_next, static_cast<std::size_t>(model.nv), "dv_next output");
            if (param_tangents != nullptr) {
                validate_parameter_tangents(model, *param_tangents, true);
            }
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            T* scratch = workspace.step_storage(nv * 2);
            T* a = scratch;
            T* da = scratch + nv;
            aba_jvp_unchecked(model, workspace, jvp, q, v, tau, dq, dv, dtau, external_forces,
                external_force_tangents, a, da, contacts, param_tangents);
            step_advance_jvp_scalar(
                model, q, v, a, dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
        }

        template <class T>
        void step_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* tau,
            const TangentGroup<T>& tangents, T dt, const SpatialForce<T>* external_forces,
            const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
        {
            require_tangent_count(tangents.count, "step_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_jvp_workspace(model, jvp);
            require_finite_nonnegative(dt, "step_jvp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
            const std::size_t group_nv
                = static_cast<std::size_t>(tangents.count) * static_cast<std::size_t>(model.nv);
            require_buffer(dq_next, group_nv, "dq_next output");
            require_buffer(dv_next, group_nv, "dv_next output");
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t count = static_cast<std::size_t>(tangents.count);
            T* scratch = workspace.step_storage(nv * (1 + count));
            T* a = scratch;
            T* da = scratch + nv;
            aba_jvp_group_unchecked(
                model, workspace, jvp, q, v, tau, tangents, external_forces, a, da, contacts);
            step_advance_jvp_group_scalar(
                model, q, v, a, tangents, da, dt, q_next, v_next, dq_next, dv_next);
        }

        template <class T>
        ConstraintResult<T> constrained_step_jvp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
            T* dv_next, T* dlambda, const T* references, const ContactForces<T>* applied,
            const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "constrained_step_jvp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
            require_buffer(dq_next, static_cast<std::size_t>(model.nv), "dq_next output");
            require_buffer(dv_next, static_cast<std::size_t>(model.nv), "dv_next output");
            if (param_tangents != nullptr) {
                validate_parameter_tangents(model, *param_tangents, true);
            }
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            T* scratch = workspace.step_storage(nv * 4);
            T* a = scratch;
            T* da = scratch + nv;
            T* tau_eff = scratch + nv * 2;
            T* dtau_eff = scratch + nv * 3;
            const T* tau_input = tau;
            const T* dtau_input = dtau;
            if (applied != nullptr) {
                contact_jacobian_transpose_matvec_jvp_impl(
                    model, workspace, *applied, q, dq, param_tangents, tau_eff, dtau_eff);
                for (std::size_t i = 0; i < nv; ++i) {
                    tau_eff[i] += tau[i];
                    if (dtau != nullptr) {
                        dtau_eff[i] += dtau[i];
                    }
                }
                tau_input = tau_eff;
                dtau_input = dtau_eff;
            }
            const ConstraintResult<T> result = constrained_aba_jvp_impl(model, workspace, jvp, set,
                q, v, tau_input, dq, dv, dtau_input, param_tangents, settings, a, lambda, da,
                dlambda, references, external_forces, external_force_tangents);
            step_advance_jvp_scalar(
                model, q, v, a, dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
            return result;
        }

        template <class T>
        ConstraintResult<T> constrained_step_jvp_group_impl(const ModelView<T>& model,
            Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q,
            const T* v, const T* tau, const TangentGroup<T>& group, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
            T* dv_next, T* dlambda, const T* references, const ContactForces<T>* applied,
            const SpatialForce<T>* external_forces)
        {
            require_tangent_count(group.count, "constrained_step_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_finite_nonnegative(dt, "constrained_step_jvp timestep");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_buffer(q_next, static_cast<std::size_t>(model.nq), "q_next output");
            require_buffer(v_next, static_cast<std::size_t>(model.nv), "v_next output");
            const std::size_t group_nv
                = static_cast<std::size_t>(group.count) * static_cast<std::size_t>(model.nv);
            require_buffer(dq_next, group_nv, "dq_next output");
            require_buffer(dv_next, group_nv, "dv_next output");
#endif
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t count = static_cast<std::size_t>(group.count);
            T* scratch = workspace.step_storage(nv * (2 + 2 * count));
            T* a = scratch;
            T* da = scratch + nv;
            T* tau_eff = scratch + nv * (1 + count);
            T* dtau_eff = scratch + nv * (2 + count);
            const T* tau_input = tau;
            TangentGroup<T> group_eff = group;
            if (applied != nullptr) {
                contact_jacobian_transpose_matvec_jvp(
                    model, workspace, *applied, q, group, tau_eff, dtau_eff);
                for (std::size_t i = 0; i < nv; ++i) {
                    tau_eff[i] += tau[i];
                }
                if (group.dtau != nullptr) {
                    for (std::size_t i = 0; i < count * nv; ++i) {
                        dtau_eff[i] += group.dtau[i];
                    }
                }
                tau_input = tau_eff;
                group_eff.dtau = dtau_eff;
            }
            const ConstraintResult<T> result
                = constrained_aba_jvp(model, workspace, jvp, set, q, v, tau_input, group_eff,
                    settings, a, lambda, da, dlambda, references, external_forces);
            step_advance_jvp_group_scalar(
                model, q, v, a, group, da, dt, q_next, v_next, dq_next, dv_next);
            return result;
        }

    } // namespace detail

    /** @brief `step` and its tangent along `(dq, dv, dtau)`. */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp_impl(model, workspace, jvp, q, v, tau, dq, dv, dtau, dt,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt, T* q_next,
        T* v_next, T* dq_next, T* dv_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau, dt, q_next, v_next, dq_next,
            dv_next);
    }

    /** @brief With given contact forces and optional tangents. @overload */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const ContactForces<T>& contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp_impl(model, workspace, jvp, q, v, tau, dq, dv, dtau, dt,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr), &contacts, q_next, v_next, dq_next,
            dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const ContactForces<T>& contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau, dt, contacts, q_next,
            v_next, dq_next, dv_next);
    }

    /** @brief With body-local wrenches, their tangents, and optional contact forces. @overload */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp_impl(model, workspace, jvp, q, v, tau, dq, dv, dtau, dt, external_forces,
            external_force_tangents, contacts, q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau, dt, external_forces,
            external_force_tangents, contacts, q_next, v_next, dq_next, dv_next);
    }

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const ParameterTangents<T>& param_tangents, T dt, T* q_next, T* v_next, T* dq_next,
        T* dv_next, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::step_jvp_impl(model, workspace, jvp, q, v, tau, dq, dv, dtau, dt, external_forces,
            external_force_tangents, contacts, q_next, v_next, dq_next, dv_next, &param_tangents);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const ParameterTangents<T>& param_tangents, T dt, T* q_next, T* v_next, T* dq_next,
        T* dv_next, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau, param_tangents, dt, q_next,
            v_next, dq_next, dv_next, external_forces, external_force_tangents, contacts);
    }

    /** @brief Multi-tangent `step_jvp` using a `TangentGroup<T>`. @overload */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const TangentGroup<T>& tangents, T dt,
        const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp_group_impl(model, workspace, jvp, q, v, tau, tangents, dt, external_forces,
            contacts, q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const TangentGroup<T>& tangents, T dt,
        const SpatialForce<T>* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next, T* dq_next, T* dv_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, tangents, dt, external_forces, contacts,
            q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const TangentGroup<T>& tangents, T dt, T* q_next,
        T* v_next, T* dq_next, T* dv_next)
    {
        step_jvp(model, workspace, jvp, q, v, tau, tangents, dt,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T>
    void step_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const TangentGroup<T>& tangents, T dt, T* q_next, T* v_next,
        T* dq_next, T* dv_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        step_jvp(model.view(), workspace, jvp, q, v, tau, tangents, dt, q_next, v_next, dq_next,
            dv_next);
    }

    /** @brief `constrained_step` and its tangent along `(dq, dv, dtau)`. */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, T dt, const ConstraintSettings<T>& settings,
        T* q_next, T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
        return detail::constrained_step_jvp_impl(model, workspace, jvp, set, q, v, tau, dq, dv,
            dtau, dt, settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references,
            applied, external_forces, external_force_tangents);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, T dt, const ConstraintSettings<T>& settings,
        T* q_next, T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        return constrained_step_jvp(model.view(), workspace, jvp, set, q, v, tau, dq, dv, dtau, dt,
            settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces, external_force_tangents);
    }

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ParameterTangents<T>& param_tangents, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
        T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
        return detail::constrained_step_jvp_impl(model, workspace, jvp, set, q, v, tau, dq, dv,
            dtau, dt, settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references,
            applied, external_forces, external_force_tangents, &param_tangents);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ParameterTangents<T>& param_tangents, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
        T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        return constrained_step_jvp(model.view(), workspace, jvp, set, q, v, tau, dq, dv, dtau,
            param_tangents, dt, settings, q_next, v_next, lambda, dq_next, dv_next, dlambda,
            references, applied, external_forces, external_force_tangents);
    }

    /** @brief Multi-tangent `constrained_step_jvp` using a `TangentGroup<T>`. @overload */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, T dt, const ConstraintSettings<T>& settings, T* q_next,
        T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
        return detail::constrained_step_jvp_group_impl(model, workspace, jvp, set, q, v, tau, group,
            dt, settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, T dt, const ConstraintSettings<T>& settings, T* q_next,
        T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        return constrained_step_jvp(model.view(), workspace, jvp, set, q, v, tau, group, dt,
            settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces);
    }

} // namespace articulus
