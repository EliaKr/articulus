#pragma once

// clang-format off
/**
 * @file aba_vjp.hpp
 * @brief Reverse-mode (vector-Jacobian product) companion to ABA.
 *
 * @details
 * Analytical (not finite-difference, not autodiff), but for a single
 * cotangent direction rather than the full Jacobian: given a cotangent
 * @f$\bar a@f$ on ABA's own output @f$\ddot q@f$, computes
 * @f$\bar\tau=M(q)^{-1}\bar a@f$, @f$\bar q@f$, and @f$\bar v@f$ without
 * assembling @f$\partial\ddot q/\partial q@f$, @f$\partial\ddot
 * q/\partial v@f$, or a dense @f$M(q)^{-1}@f$. Built from differentiating
 * the identity @f$\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))\equiv\tau@f$ in
 * each of its three arguments and dualizing: with @f$z=M(q)^{-1}\bar a@f$
 * (a matrix-free solve reusing `aba()`'s own cached factorization, exactly
 * like `aba_jvp`'s own solve), @f$\bar\tau=z@f$ and @f$\bar
 * q,\bar v@f$ are `rnea_vjp`'s own @f$\bar q,\bar v@f$ seeded with @f$z@f$
 * as its @f$\bar\tau@f$, negated.
 *
 * For a model with mimic joints, the matrix-free solve instead reuses the
 * constraint-embedding factorization `aba_mimic.hpp`'s cluster recursion
 * leaves behind, via the same RHS-only pass `aba_jvp` uses (see
 * `detail/core/aba_vjp_mimic.hpp`).
 *
 * @guide{math,Part "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

#include <algorithm>
#include <limits>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void aba_vjp_mimic_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            VjpWorkspace<T>& vjp, const T* q, const T* v, const T* tau, const T* a_bar,
            const SpatialForce<T>* external_forces, T* a, T* tau_bar, T* q_bar, T* v_bar,
            const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            detail::compute_velocities(model, workspace, v);

            DynamicsContext<T, true> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr, tau, a, workspace.articulated_inertia.data(),
                workspace.articulated_U.data(), workspace.articulated_bias.data(),
                workspace.articulated_D_factor.data(),
                workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };
            auto& scratch = workspace.mimic_aba;
            context.mimic_ub_data = scratch.ub.data();
            context.mimic_ustar_data = scratch.ustar.data();
            context.mimic_dacc_data = scratch.dacc.data();
            context.mimic_dstar_data = scratch.dstar.data();
            context.mimic_eacc_data = scratch.eacc.data();
            context.mimic_estar_data = scratch.estar.data();
            context.mimic_value_data = scratch.value.data();
            context.mimic_tmp_data = scratch.tmp.data();
            context.mimic_sq_offset_data = scratch.sq_offset.data();

            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            try {
                algorithm_core::initialize_aba(context);
                algorithm_core::initialize_mimic_clusters(context);
                if (!algorithm_core::backward_aba_clustered<true>(context)) {
                    context.handle_aba_failure(0);
                }
                algorithm_core::forward_aba_clustered(
                    context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
                context.finish_aba();

                context.a_input = a;
                context.acceleration_bar_input = a_bar;
                context.tau_output = tau_bar; // primal RNEA force recompute, discarded.
                context.dtau_output = tau_bar; // a_bar written here via store_torque_tangent.
                context.ddq_output = tau_bar; // z = M^-1 . a_bar, then this call's own output.
                vjp.zero();
                if (q_bar != nullptr) {
                    std::fill(q_bar, q_bar + model.nv, T(0));
                }
                if (v_bar != nullptr) {
                    std::fill(v_bar, v_bar + model.nv, T(0));
                }
                if (param_cotangents != nullptr && !param_cotangents->empty()) {
                    zero_parameter_cotangents(*param_cotangents, model.njoints, model.nv);
                    context.param_cotangents = param_cotangents;
                }
                context.velocity_cotangent_data = vjp.velocity_cotangent_data();
                context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
                context.force_cotangent_data = vjp.force_cotangent_data();
                context.tangent_force_data = vjp.mass_solve_force_data();
                context.tangent_acceleration_data = vjp.mass_solve_acceleration_data();
                context.tau_bar_input
                    = tau_bar; // alias: z, written above, read by rnea_vjp_reverse.
                context.q_bar_output = q_bar;
                context.v_bar_output = v_bar;
                context.a_bar_output = vjp.discard_a_bar_data();
                algorithm_core::aba_vjp_reverse_clustered(context);
            } catch (...) {
                std::fill(a, a + model.nv, std::numeric_limits<T>::quiet_NaN());
                std::fill(tau_bar, tau_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                if (q_bar != nullptr) {
                    std::fill(q_bar, q_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                }
                if (v_bar != nullptr) {
                    std::fill(v_bar, v_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                }
                throw;
            }
        }

        template <class T>
        void aba_vjp_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            VjpWorkspace<T>& vjp, const T* q, const T* v, const T* tau, const T* a_bar,
            const SpatialForce<T>* external_forces, T* a, T* tau_bar, T* q_bar, T* v_bar,
            const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            if (model.nmimic > 0) {
                aba_vjp_mimic_unchecked(model, workspace, vjp, q, v, tau, a_bar, external_forces, a,
                    tau_bar, q_bar, v_bar, contacts, param_cotangents);
                return;
            }

            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);

            DynamicsContext<T, false> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr, tau, a, workspace.articulated_inertia.data(),
                workspace.articulated_U.data(), workspace.articulated_bias.data(),
                workspace.articulated_D_factor.data(),
                workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };

            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            try {
                algorithm_core::forward_velocities(context);
                algorithm_core::initialize_aba(context);
                if (!algorithm_core::backward_aba(context)) {
                    context.handle_aba_failure(0);
                }
                algorithm_core::forward_aba(
                    context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
                context.finish_aba();

                context.a_input = a;
                context.acceleration_bar_input = a_bar;
                context.tau_output = tau_bar;
                context.dtau_output = tau_bar;
                context.ddq_output = tau_bar;
                vjp.zero();
                if (q_bar != nullptr) {
                    std::fill(q_bar, q_bar + model.nv, T(0));
                }
                if (v_bar != nullptr) {
                    std::fill(v_bar, v_bar + model.nv, T(0));
                }
                if (param_cotangents != nullptr && !param_cotangents->empty()) {
                    zero_parameter_cotangents(*param_cotangents, model.njoints, model.nv);
                    context.param_cotangents = param_cotangents;
                }
                context.velocity_cotangent_data = vjp.velocity_cotangent_data();
                context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
                context.force_cotangent_data = vjp.force_cotangent_data();
                context.tangent_force_data = vjp.mass_solve_force_data();
                context.tangent_acceleration_data = vjp.mass_solve_acceleration_data();
                context.tau_bar_input = tau_bar;
                context.q_bar_output = q_bar;
                context.v_bar_output = v_bar;
                context.a_bar_output = vjp.discard_a_bar_data();
                algorithm_core::aba_vjp_reverse(context);
            } catch (...) {
                std::fill(a, a + model.nv, std::numeric_limits<T>::quiet_NaN());
                std::fill(tau_bar, tau_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                if (q_bar != nullptr) {
                    std::fill(q_bar, q_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                }
                if (v_bar != nullptr) {
                    std::fill(v_bar, v_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
                }
                throw;
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and the cotangents @f$(\bar\tau,\bar q,\bar v)@f$ of a given @f$\bar a@f$.
     *
     * @param model Articulated model (mimic joints are supported).
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param vjp VJP scratch paired with `model` (see `VjpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param tau Applied generalized forces, length `nv`.
     * @param a_bar Cotangent on `a`, length `nv`.
     * @param external_forces Optional body-frame wrench per body; `nullptr` for none.
     * @param a Output generalized acceleration, length `nv` (same as `aba(model, workspace, q,
     *        v, tau, external_forces, a)`).
     * @param tau_bar Output cotangent on `tau`, length `nv`.
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), length `nv`.
     * @param v_bar Output cotangent on `v`, length `nv`.
     *
     * @math
     * Differentiating @f$\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))\equiv\tau@f$ and dualizing:
     * @f$\bar\tau=M(q)^{-1}\bar a=:z@f$ (a matrix-free solve reusing `aba()`'s own cached
     * factorization), then @f$\bar q=-\bar q_{\mathrm{rnea\_vjp}}(z)@f$, @f$\bar
     * v=-\bar v_{\mathrm{rnea\_vjp}}(z)@f$.
     *
     * @impl
     * One ordinary `aba()` call, one matrix-free @f$M(q)^{-1}\bar a@f$ solve reusing the cached
     * articulated-inertia factorization, and one `rnea_vjp`-style reverse pass seeded with that
     * solve's result; see `detail/core/aba_vjp.hpp`.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape.
     *
     * @hint
     * Exact check without finite differences: for every tangent direction @f$(\delta q,\delta
     * v,\delta\tau)@f$ `aba_jvp` would accept, @f$\bar a^{\mathsf T}\delta\ddot q=\bar\tau^{\mathsf T}\delta\tau+
     * \bar q^{\mathsf T}\delta q+\bar v^{\mathsf T}\delta v@f$ to floating-point precision.
     *
     * @see aba, aba_jvp, rnea_vjp, aba_derivatives
     * @guide{math,Part "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void aba_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, const T* a_bar,
        const SpatialForce<T>* external_forces, T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::require_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
#endif
        detail::aba_vjp_unchecked(
            model, workspace, vjp, q, v, tau, a_bar, external_forces, a, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, const T* a_bar, const SpatialForce<T>* external_forces, T* a,
        T* tau_bar, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv()), "a_bar input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a output");
        detail::require_buffer(tau_bar, static_cast<std::size_t>(model.nv()), "tau_bar output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv()), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv()), "v_bar output");
#endif
        detail::aba_vjp_unchecked(model.view(), workspace, vjp, q, v, tau, a_bar, external_forces,
            a, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void aba_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
        aba_vjp(model, workspace, vjp, q, v, tau, a_bar,
            static_cast<const SpatialForce<T>*>(nullptr), a, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
        aba_vjp(model, workspace, vjp, q, v, tau, a_bar,
            static_cast<const SpatialForce<T>*>(nullptr), a, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.cotangents` (overwritten, or null) receives
     * @f$\bar\lambda=J_cM^{-1}\bar a@f$, and @f$\bar q@f$ includes the turning of the forces given in world
     * coordinates.
     */
    // clang-format on
    template <class T>
    void aba_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, const T* a_bar,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* a, T* tau_bar,
        T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::require_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv), "v_bar output");
        detail::validate_contacts(model, contacts);
#endif
        detail::aba_vjp_unchecked(model, workspace, vjp, q, v, tau, a_bar, external_forces, a,
            tau_bar, q_bar, v_bar, &contacts);
    }

    /** @overload */
    template <class T>
    void aba_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, const T* a_bar, const SpatialForce<T>* external_forces,
        const ContactForces<T>& contacts, T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        aba_vjp(model.view(), workspace, vjp, q, v, tau, a_bar, external_forces, contacts, a,
            tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief ABA VJP with model parameter cotangents (`q_bar`, `v_bar` may be null).
     */
    // clang-format on
    template <class T>
    void aba_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar,
        ParameterCotangents<T>& param_cotangents, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a_bar, static_cast<std::size_t>(model.nv), "a_bar input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::require_buffer(tau_bar, static_cast<std::size_t>(model.nv), "tau_bar output");
        if (contacts != nullptr) {
            detail::validate_contacts(model, *contacts);
        }
        detail::validate_parameter_cotangents(model, param_cotangents);
#endif
        detail::aba_vjp_unchecked(model, workspace, vjp, q, v, tau, a_bar, external_forces, a,
            tau_bar, q_bar, v_bar, contacts, &param_cotangents);
    }

    /** @overload */
    template <class T>
    void aba_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q,
        const T* v, const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar,
        ParameterCotangents<T>& param_cotangents, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        aba_vjp(model.view(), workspace, vjp, q, v, tau, a_bar, a, tau_bar, q_bar, v_bar,
            param_cotangents, external_forces, contacts);
    }

} // namespace articulus
