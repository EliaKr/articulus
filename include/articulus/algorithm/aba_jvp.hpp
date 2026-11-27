#pragma once

// clang-format off
/**
 * @file aba_jvp.hpp
 * @brief Forward-mode (Jacobian-vector product) companion to ABA.
 *
 * @details
 * Analytical (not finite-difference, not autodiff), but for a single
 * directional derivative rather than the full Jacobian: given a tangent
 * direction @f$(\delta q,\delta v,\delta\tau)@f$, computes
 * @f$\delta\ddot q@f$ without assembling @f$\partial\ddot q/\partial q@f$,
 * @f$\partial\ddot q/\partial v@f$, or a dense @f$M(q)^{-1}@f$. Built from
 * differentiating the identity @f$\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))
 * \equiv\tau@f$: @f$M(q)\,\delta\ddot q+g=\delta\tau@f$ with
 * @f$g=\partial\tau/\partial q\,\delta q+\partial\tau/\partial v\,\delta
 * v@f$ (RNEA's own `rnea_jvp`, evaluated at the ABA-consistent
 * @f$a=\ddot q@f$ with @f$\delta a=0@f$), so
 * @f$\delta\ddot q=M(q)^{-1}(\delta\tau-g)@f$, applied via a matrix-free
 * solve reusing the same articulated-inertia factorization `aba()`'s own
 * backward pass already computed.
 *
 * For a model with mimic joints, the matrix-free solve instead reuses the
 * constraint-embedding factorization `aba_mimic.hpp`'s cluster recursion
 * leaves behind (U, D-factor/Dinv, Ub, Ustar, Dstar), via a second RHS-only
 * pass through the same elimination tree (see `detail/core/aba_jvp_mimic.hpp`).
 *
 * @guide{math,Part "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <limits>
#include <stdexcept>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void aba_jvp_mimic_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
            const T* dtau, const SpatialForce<T>* external_forces,
            const SpatialForce<T>* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr)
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
                context.dq_input = dq;
                context.dv_input = dv;
                context.da_input = nullptr;
                context.tangent_velocity_data = jvp.tangent_velocity_data();
                context.tangent_acceleration_data = jvp.tangent_acceleration_data();
                context.tangent_force_data = jvp.tangent_force_data();
                context.external_force_tangents = external_force_tangents;
                context.tau_output = da;
                context.dtau_output = da;
                context.ddq_output = da;
                context.tau_input = dtau;
                algorithm_core::aba_jvp_tangent_clustered(context);
            } catch (...) {
                std::fill(a, a + model.nv, std::numeric_limits<T>::quiet_NaN());
                std::fill(da, da + model.nv, std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

        template <class T>
        void aba_jvp_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
            const T* dtau, const SpatialForce<T>* external_forces,
            const SpatialForce<T>* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr)
        {
            if (model.nmimic > 0) {
                aba_jvp_mimic_unchecked(model, workspace, jvp, q, v, tau, dq, dv, dtau,
                    external_forces, external_force_tangents, a, da, contacts);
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

                // rnea_jvp's tangent pass needs joint_acceleration() (-> S.a)
                // to recover the ABA-consistent primal acceleration: a,
                // the buffer forward_aba() above just finished writing.
                context.a_input = a;
                context.dq_input = dq;
                context.dv_input = dv;
                context.da_input = nullptr; // joint_acceleration_tangent() reads this as zero.
                context.tangent_velocity_data = jvp.tangent_velocity_data();
                context.tangent_acceleration_data = jvp.tangent_acceleration_data();
                context.tangent_force_data = jvp.tangent_force_data();
                context.external_force_tangents = external_force_tangents;
                // All three below alias da, written in sequence within
                // aba_jvp_tangent() and never read back across a later write:
                // tau_output (primal RNEA force recompute, discarded) first,
                // then dtau_output (g, then the residual r = dtau - g), then
                // ddq_output (the final answer, once dtau_output is spent).
                context.tau_output = da;
                context.dtau_output = da;
                context.ddq_output = da;
                context.tau_input = dtau; // residual_component() reads r = tau() - g via this.
                algorithm_core::aba_jvp_tangent(context);
            } catch (...) {
                std::fill(a, a + model.nv, std::numeric_limits<T>::quiet_NaN());
                std::fill(da, da + model.nv, std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and its directional derivative @f$\delta\ddot q@f$ in one pass.
     *
     * @param model Articulated model (mimic joints are supported).
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param tau Applied generalized forces, length `nv`.
     * @param dq Tangent direction for `q` (same tangent layout as `v`), length `nv`.
     * @param dv Tangent direction for `v`, length `nv`.
     * @param dtau Tangent direction for `tau`, length `nv`.
     * @param external_forces Optional body-frame wrench per body; `nullptr` for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`; `nullptr`
     *        for none (a fixed, not perturbed, external wrench).
     * @param a Output generalized acceleration, length `nv` (same as `aba(model, workspace, q,
     *        v, tau, external_forces, a)`).
     * @param da Output directional derivative, length `nv`.
     *
     * @math
     * Differentiating @f$\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))\equiv\tau@f$ in direction
     * @f$(\delta q,\delta v,\delta\tau)@f$ gives
     * @f$M(q)\,\delta\ddot q+g=\delta\tau@f$ with
     * @f$g=\partial\tau/\partial q\,\delta q+\partial\tau/\partial v\,\delta v@f$ evaluated at the
     * true @f$a=\ddot q@f$ -- exactly `rnea_jvp`'s own tangent pass with `da = 0`, since RNEA is
     * affine in its acceleration argument so differentiating it at the true @f$\ddot q@f$ already
     * folds in the @f$\partial M/\partial q\,\ddot q@f$ term. @f$\delta\ddot q=M(q)^{-1}(\delta
     * \tau-g)@f$ is then a matrix-free solve reusing the @f$U@f$, Cholesky factor/@f$D^{-1}@f$
     * `aba()`'s own backward pass already left behind -- no dense @f$M^{-1}@f$, no new
     * factorization.
     *
     * @impl
     * One ordinary `aba()` call, one `rnea_jvp`-style tangent pass (`da = 0`) to get `g`, and one
     * backward+forward sweep reusing the cached articulated-inertia factorization to solve
     * @f$M\,\delta\ddot q=\delta\tau-g@f$; see `detail/core/aba_jvp.hpp`.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape.
     *
     * @hint
     * Exact check without finite differences: a full `rnea_jvp` with `da = da` (and the same
     * `dq`, `dv`) must reproduce `dtau` exactly.
     *
     * @see aba, rnea_jvp, aba_derivatives
     * @guide{math,Part "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void aba_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        T* a, T* da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
        detail::require_buffer(dv, static_cast<std::size_t>(model.nv), "dv input");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv), "dtau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::require_buffer(da, static_cast<std::size_t>(model.nv), "da output");
#endif
        detail::aba_jvp_unchecked(model, workspace, jvp, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        T* a, T* da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        detail::require_buffer(dq, static_cast<std::size_t>(model.nv()), "dq input");
        detail::require_buffer(dv, static_cast<std::size_t>(model.nv()), "dv input");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv()), "dtau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a output");
        detail::require_buffer(da, static_cast<std::size_t>(model.nv()), "da output");
#endif
        detail::aba_jvp_unchecked(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau,
            external_forces, external_force_tangents, a, da);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void aba_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T* a, T* da)
    {
        aba_jvp(model, workspace, jvp, q, v, tau, dq, dv, dtau,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr), a, da);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau, T* a, T* da)
    {
        aba_jvp(model, workspace, jvp, q, v, tau, dq, dv, dtau,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr), a, da);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.tangents` is the tangent of their forces (null for none), and the forces given
     * in world coordinates turn with their bodies along @f$\delta q@f$.
     */
    // clang-format on
    template <class T>
    void aba_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>& contacts, T* a, T* da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::require_buffer(da, static_cast<std::size_t>(model.nv), "da output");
        detail::validate_contacts(model, contacts);
#endif
        detail::aba_jvp_unchecked(model, workspace, jvp, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da, &contacts);
    }

    /** @overload */
    template <class T>
    void aba_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>& contacts, T* a, T* da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        aba_jvp(model.view(), workspace, jvp, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, contacts, a, da);
    }

} // namespace articulus
