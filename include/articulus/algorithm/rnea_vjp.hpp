#pragma once

// clang-format off
/**
 * @file rnea_vjp.hpp
 * @brief Reverse-mode (vector-Jacobian product) companion to RNEA.
 *
 * @details
 * Analytical (not finite-difference, not autodiff), but for a single
 * cotangent direction rather than the full Jacobian: given a cotangent
 * @f$\bar\tau@f$ on RNEA's own output, computes
 * @f$\bar q=\partial\tau/\partial q^{\mathsf T}\bar\tau@f$,
 * @f$\bar v=\partial\tau/\partial v^{\mathsf T}\bar\tau@f$, and
 * @f$\bar a=M(q)^{\mathsf T}\bar\tau=M(q)\bar\tau@f$ in one extra
 * @f$O(N_b)@f$ tree pass, without assembling either @f$n_v\times n_v@f$
 * Jacobian `rnea_derivatives()`/`crba()` would need for that same
 * contraction. Prefer this over `rnea_derivatives` + `crba` + two
 * matrix-vector products whenever only one cotangent direction is needed
 * (e.g. backpropagating a scalar loss through RNEA).
 *
 * @guide{math,Part "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void rnea_vjp_impl(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
            const T* v, const T* a, const T* tau_bar, const SpatialForce<T>* external_forces,
            T* tau, T* q_bar, T* v_bar, T* a_bar, const ContactForces<T>* contacts = nullptr,
            bool with_gravity = true, ParameterCotangents<T>* param_cotangents = nullptr)
        {
            DynamicsContext<T, HasMimic> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, tau };
            vjp.zero();
            if (q_bar != nullptr) {
                std::fill(q_bar, q_bar + model.nv, T(0));
            }
            if (v_bar != nullptr) {
                std::fill(v_bar, v_bar + model.nv, T(0));
            }
            if (a_bar != nullptr) {
                std::fill(a_bar, a_bar + model.nv, T(0));
            }
            if (param_cotangents != nullptr && !param_cotangents->empty()) {
                zero_parameter_cotangents(*param_cotangents, model.njoints, model.nv);
                context.param_cotangents = param_cotangents;
                context.parameter_gravity_active = with_gravity;
            }
            context.tau_bar_input = tau_bar;
            context.velocity_cotangent_data = vjp.velocity_cotangent_data();
            context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
            context.force_cotangent_data = vjp.force_cotangent_data();
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            algorithm_core::rnea_vjp(context,
                with_gravity ? SpatialMotion<T> { Vec3<T> { }, -model.gravity }
                             : SpatialMotion<T> { });
        }

        template <class T>
        void rnea_vjp_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const T* tau_bar,
            const SpatialForce<T>* external_forces, T* tau, T* q_bar, T* v_bar, T* a_bar,
            const ContactForces<T>* contacts = nullptr, bool with_gravity = true,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            if (model.nmimic > 0) {
                rnea_vjp_impl<true>(model, workspace, vjp, v, a, tau_bar, external_forces, tau,
                    q_bar, v_bar, a_bar, contacts, with_gravity, param_cotangents);
            } else {
                rnea_vjp_impl<false>(model, workspace, vjp, v, a, tau_bar, external_forces, tau,
                    q_bar, v_bar, a_bar, contacts, with_gravity, param_cotangents);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and the cotangents @f$(\bar q,\bar v,\bar a)@f$ of a given @f$\bar\tau@f$.
     *
     * @param model Articulated model (mimic joints are supported).
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param vjp VJP scratch paired with `model` (see `VjpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param tau_bar Cotangent on `tau`, length `nv`.
     * @param external_forces Optional array of one body-frame wrench per body; `nullptr` for none.
     * @param tau Output generalized forces, length `nv` (same as `rnea(model, workspace, q, v, a,
     *        external_forces, tau)`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), length `nv`.
     * @param v_bar Output cotangent on `v`, length `nv`.
     * @param a_bar Output cotangent on `a`, length `nv`.
     *
     * @math
     * Reverses `rnea`'s own forward/backward recursion one pass at a time, each pass transposed
     * against the real primal code; see `detail/core/rnea_vjp.hpp` for the per-step identities.
     * Satisfies the adjoint identity @f$\bar\tau^{\mathsf T}\delta\tau=\bar q^{\mathsf T}\delta q+\bar
     * v^{\mathsf T}\delta v+\bar a^{\mathsf T}\delta a@f$ for every tangent direction `rnea_jvp` would accept,
     * to floating-point precision (not just up to a finite-difference step).
     *
     * @impl
     * One ordinary `rnea()` call (needed for its primal `v`, `a`, `c`, and body-frame force, which
     * the reverse pass reads) plus one more backward+forward tree pass. @f$O(N_b)@f$ total, with no
     * @f$n_v@f$- or @f$n_v^2@f$-sized output ever built.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape (about 2x a plain `rnea` call).
     *
     * @see rnea, rnea_jvp, rnea_derivatives, crba
     * @guide{math,Part "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const T* tau_bar,
        const SpatialForce<T>* external_forces, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_finite_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar output");
#endif
        detail::rnea_vjp_unchecked(
            model, workspace, vjp, q, v, a, tau_bar, external_forces, tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* a, const T* tau_bar, const SpatialForce<T>* external_forces, T* tau,
        T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        detail::require_finite_buffer(
            tau_bar, static_cast<std::size_t>(model.nv()), "tau_bar input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv()), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv()), "v_bar output");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv()), "a_bar output");
#endif
        detail::rnea_vjp_unchecked(model.view(), workspace, vjp, q, v, a, tau_bar, external_forces,
            tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        rnea_vjp(model, workspace, vjp, q, v, a, tau_bar,
            static_cast<const SpatialForce<T>*>(nullptr), tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        rnea_vjp(model, workspace, vjp, q, v, a, tau_bar,
            static_cast<const SpatialForce<T>*>(nullptr), tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.cotangents` (overwritten, or null) receives
     * @f$\bar\lambda=-J_c\bar\tau@f$, and @f$\bar q@f$ includes the turning of the forces given in world
     * coordinates.
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const T* tau_bar,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* tau, T* q_bar,
        T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_finite_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar output");
        detail::validate_contacts(model, contacts);
#endif
        detail::rnea_vjp_unchecked(model, workspace, vjp, q, v, a, tau_bar, external_forces, tau,
            q_bar, v_bar, a_bar, &contacts);
    }

    /** @overload */
    template <class T>
    void rnea_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* a, const T* tau_bar, const SpatialForce<T>* external_forces,
        const ContactForces<T>& contacts, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        rnea_vjp(model.view(), workspace, vjp, q, v, a, tau_bar, external_forces, contacts, tau,
            q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief RNEA VJP with model parameter cotangents (`q_bar`, `v_bar`, `a_bar` may be null).
     */
    // clang-format on
    template <class T>
    void rnea_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar,
        ParameterCotangents<T>& param_cotangents, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_finite_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        if (contacts != nullptr) {
            detail::validate_contacts(model, *contacts);
        }
        detail::validate_parameter_cotangents(model, param_cotangents);
#endif
        detail::rnea_vjp_unchecked(model, workspace, vjp, q, v, a, tau_bar, external_forces, tau,
            q_bar, v_bar, a_bar, contacts, true, &param_cotangents);
    }

    /** @overload */
    template <class T>
    void rnea_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar,
        ParameterCotangents<T>& param_cotangents, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        rnea_vjp(model.view(), workspace, vjp, q, v, a, tau_bar, tau, q_bar, v_bar, a_bar,
            param_cotangents, external_forces, contacts);
    }

} // namespace articulus
