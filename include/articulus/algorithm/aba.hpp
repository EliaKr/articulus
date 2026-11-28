#pragma once

// clang-format off
/**
 * @file aba.hpp
 * @brief Articulated-body forward dynamics for one robot.
 *
 * @details
 * ABA answers "which accelerations do these forces produce?" without forming or
 * factoring the dense mass matrix.
 *
 * @failure
 * The joint-space inertia @f$D=S^{\mathsf T}I^AS@f$ of every joint must be positive.
 * Testing it costs a comparison (or a pivot test) per joint on every call, so like
 * every other per-call check it runs **only when**
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on. With validation on, a rejected
 * robot's whole output is set to NaN and the single-robot call throws
 * `std::domain_error` (batched SIMD/CUDA calls never throw). With validation off,
 * a non-positive-definite model violates a precondition and the result is
 * unspecified (typically inf/NaN). A model singular at every state is caught once,
 * in any build, by `check_joint_space_inertia` (algorithm/joint_space_inertia.hpp),
 * which the URDF loader runs.
 *
 * @guide{math,Section "ABA: articulated-body forward dynamics"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/kinematics.hpp>

namespace articulus
{
    namespace detail
    {

        // The ABA context on the workspace's buffers; a mimic model's also gets the
        // constraint-embedding scratch of algorithm/detail/core/aba_mimic.hpp.
        template <bool HasMimic, class T>
        DynamicsContext<T, HasMimic> aba_context(const ModelView<T>& model, Workspace<T>& workspace,
            const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            DynamicsContext<T, HasMimic> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr, tau, a, workspace.articulated_inertia.data(),
                workspace.articulated_U.data(), workspace.articulated_bias.data(),
                workspace.articulated_D_factor.data(),
                workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };
            if constexpr (HasMimic) {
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
            }
            return context;
        }

        // The recursion on a context: the constraint-embedding one of a mimic model, otherwise
        // the plain elimination.
        template <class Context>
        void run_aba(Context& context, const ModelView<typename Context::value_type>& model)
        {
            using T = typename Context::value_type;
            if constexpr (Context::has_mimic) {
                algorithm_core::aba_clustered(
                    context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
            } else {
                algorithm_core::aba(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
            }
        }

        // ABA for a model with mimic joints: the constraint-embedding recursion
        // of algorithm/detail/core/aba_mimic.hpp on the public state.
        // Kinematics and velocities (compute_dynamics_kinematics, compute_velocities) must be
        // done. Also called directly by aba_derivatives.hpp, which has already done both.
        template <class T>
        void run_aba_mimic(const ModelView<T>& model, Workspace<T>& workspace, const T* v,
            const T* tau, const SpatialForce<T>* external_forces, T* a,
            const ContactForces<T>* contacts = nullptr)
        {
            auto context = aba_context<true>(model, workspace, v, tau, external_forces, a);
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            run_aba(context, model);
        }

        // Dispatch on whether the model has mimic joints, matching the `_impl<HasMimic>`
        // pattern used by rnea_impl/kinematics/jacobian: HasMimic = true calls the
        // constraint-embedding recursion above, HasMimic = false the plain elimination.
        // Kinematics and velocities must already be computed (see aba_entry below).
        template <bool HasMimic, class T>
        void aba_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* v, const T* tau,
            const SpatialForce<T>* external_forces, T* a,
            const ContactForces<T>* contacts = nullptr)
        {
            if constexpr (HasMimic) {
                run_aba_mimic(model, workspace, v, tau, external_forces, a, contacts);
            } else {
                auto context = aba_context<false>(model, workspace, v, tau, external_forces, a);
                AttachedContacts<T> attached;
                attach_contacts(context, workspace, contacts, attached);
                run_aba(context, model);
            }
        }

        template <class T>
        void aba_entry(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
            const T* tau, const SpatialForce<T>* external_forces, T* a,
            const ContactForces<T>* contacts = nullptr)
        {
            compute_dynamics_kinematics(model, q, workspace);
            compute_velocities(model, workspace, v);
            if (model.nmimic > 0) {
                aba_impl<true>(model, workspace, v, tau, external_forces, a, contacts);
            } else {
                aba_impl<false>(model, workspace, v, tau, external_forces, a, contacts);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute generalized accelerations from `(q, v, tau)`.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param tau Applied generalized forces, length `nv`.
     * @param external_forces Optional body-frame wrench per body (root included), or `nullptr`.
     * @param a Output generalized acceleration, length `nv`.
     *
     * Optional external wrenches are one body-aligned force per body,
     * including the root, expressed in body coordinates. ABA uses articulated
     * elimination and does not form a dense mass matrix.
     *
     * @math
     * Solves @f$M(q)a+h(q,v,g,F^{\mathrm{ext}})=\tau@f$ for @f$a@f$ by eliminating one
     * joint at a time. Backward pass (leaves first), starting from
     * @f$I^A_i=I_i@f$, @f$p^A_i=V_i\times^{*}(I_iV_i)-F^{\mathrm{ext}}_i@f$:
     * @f[
     *   U=I^AS,\quad D=S^{\mathsf T}U,\quad u=\tau-S^{\mathsf T}p^A,
     * @f]
     * @f[
     *   \bar I^A=I^A-UD^{-1}U^{\mathsf T},\qquad
     *   \bar p^A=p^A+\bar I^Ac+UD^{-1}u ,
     * @f]
     * @f[
     *   I^A_{p(i)}\mathrel{+}={}^{i}X_{p(i)}^{\mathsf T}\bar I^A_i\,{}^{i}X_{p(i)},\qquad
     *   p^A_{p(i)}\mathrel{+}={}^{i}X_{p(i)}^{\mathsf T}\bar p^A_i .
     * @f]
     * Forward pass (parents first), from @f${}^{0}A_0=(0,-g)@f$:
     * @f[
     *   A^{\mathrm{lock}}_i={}^{i}X_{p(i)}A_{p(i)}+c_i,\quad
     *   a_i=D^{-1}\bigl(u-U^{\mathsf T}A^{\mathrm{lock}}_i\bigr),\quad
     *   A_i=A^{\mathrm{lock}}_i+S_ia_i .
     * @f]
     * The elimination is a Schur complement: @f$\bar I^A@f$ stays positive
     * semidefinite whenever @f$I^A@f$ is and @f$D>0@f$.
     *
     * @impl
     * One-DoF joints (the common case) use one reciprocal and a rank-one update; multi-DoF
     * joints (SO(3), SE(3), ...) store a Cholesky factor of @f$D@f$ (a fixed
     * @f$6\times6@f$ slot per joint) that the forward pass reuses. The articulated inertia
     * transform exploits the @f$3+3@f$ block structure and preserves symmetry.
     * `inverse_mass_matrix` and `aba_derivatives` reuse the same backward-pass products.
     *
     * @complexity @f$O(N_b)@f$ plus small joint blocks; no dense @f$n_v^3@f$ work.
     *
     * @failure
     * See the file documentation: the positivity check is enabled by
     * `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; with it, a failing robot's output is all
     * NaN and this call throws `std::domain_error`.
     *
     * @hint
     * Round trip test: `aba(q, v, rnea(q, v, a))` must return `a`. For a fixed base,
     * gravity enters through the root acceleration `(0, -g)`; use
     * `Model::with_gravity` to change it.
     *
     * @see rnea, inverse_mass_matrix, aba_derivatives
     */
    // clang-format on
    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
#endif
        workspace.invalidate_body_state();
        detail::aba_entry(model, workspace, q, v, tau, external_forces, a);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a output");
#endif
        aba(model.view(), workspace, q, v, tau, external_forces, a);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: solves @f$Ma=\tau-h+J_c^{\mathsf T}\lambda@f$, the contacts adding to any body
     * wrenches in `external_forces` (which may be null).
     */
    // clang-format on
    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, const ContactForces<T>& contacts,
        T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
        detail::validate_contacts(model, contacts);
#endif
        workspace.invalidate_body_state();
        detail::aba_entry(model, workspace, q, v, tau, external_forces, a, &contacts);
    }

    /** @overload */
    template <class T>
    void aba(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        aba(model.view(), workspace, q, v, tau, external_forces, contacts, a);
    }

} // namespace articulus
