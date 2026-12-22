#pragma once

// clang-format off
/**
 * @file rnea.hpp
 * @brief Recursive Newton--Euler inverse dynamics for one robot.
 *
 * @details
 * RNEA answers "which generalized forces produce this motion?". It is exact,
 * allocation-free, and the reference every other dynamics routine is tested
 * against (`crba` via @f$M e_j=\mathrm{RNEA}(q,v,e_j)-\mathrm{RNEA}(q,v,0)@f$, `aba`
 * by round trip).
 *
 * @guide{math,Section "RNEA: recursive Newton--Euler inverse dynamics"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/kinematics.hpp>

namespace articulus
{

    namespace detail
    {

        // external_forces is body-aligned, including the root at index zero. Each
        // force is expressed in the corresponding body frame. A null pointer
        // means that no external forces are applied.
        template <bool HasMimic, class T>
        void rnea_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* tau,
            const ContactForces<T>* contacts = nullptr)
        {
            DynamicsContext<T, HasMimic> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, tau };
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            algorithm_core::rnea(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

        template <class T>
        void rnea_unchecked(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* v, const T* a, const SpatialForce<T>* external_forces, T* tau,
            const ContactForces<T>* contacts = nullptr)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            if (model.nmimic > 0) {
                rnea_impl<true>(model, workspace, v, a, external_forces, tau, contacts);
            } else {
                rnea_impl<false>(model, workspace, v, a, external_forces, tau, contacts);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute generalized forces @f$\tau@f$ from @f$(q,v,a)@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity (tangent), length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param external_forces Optional array of one body-frame wrench per body (including
     *        the root, index 0). `nullptr` means no external forces.
     * @param tau Output generalized forces, length `nv`.
     *
     * Optional external forces contain one body-aligned wrench per body,
     * including the root, expressed in body coordinates. The output uses the
     * model's concatenated `nv` tangent ordering.
     *
     * @math
     * Forward pass (parents first), with the gravity-offset root acceleration
     * @f${}^{0}A_0=(0,-g)@f$:
     * @f[
     *   {}^{i}V_i={}^{i}X_{p(i)}\,{}^{p(i)}V_{p(i)}+S_iv_i,\qquad
     *   {}^{i}A_i={}^{i}X_{p(i)}\,{}^{p(i)}A_{p(i)}+S_ia_i+{}^{i}V_i\times S_iv_i ,
     * @f]
     * @f[
     *   {}^{i}F_i=I_i\,{}^{i}A_i+{}^{i}V_i\times^{*}(I_i\,{}^{i}V_i)-{}^{i}F^{\mathrm{ext}}_i .
     * @f]
     * Backward pass (children first): the wrench across joint @f$i@f$ accumulates the
     * subtree,
     * @f[
     *   F^{\mathrm{tot}}_i=F_i+\sum_{c\in\mathrm{children}(i)}({}^{c}X_i)^{\mathsf T}F^{\mathrm{tot}}_c,
     *   \qquad \tau_i=S_i^{\mathsf T}F^{\mathrm{tot}}_i .
     * @f]
     * A positive external wrench *helps* the body, so it is subtracted from the
     * force the joints must supply. RNEA is affine in `a`:
     * @f$\tau=M(q)a+h(q,v,g,F^{\mathrm{ext}})@f$.
     *
     * @frames
     * Every body quantity is expressed in that body's own frame; external wrenches
     * are body-frame wrenches applied at the body origin. Spatial vectors are
     * angular-first.
     *
     * @impl
     * Two loops (increasing then decreasing body index). RNEA needs only the local
     * transforms @f${}^{i}X_{p(i)}@f$, so world poses are never built. Joint torque is
     * one dot product per DoF (a typed 3-term dot for purely angular or linear
     * joints).
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape.
     *
     * @hint
     * Gravity compensation: `rnea(q, 0, 0, ...)`. Mass-matrix column @f$j@f$:
     * `rnea(q, v, e_j) - rnea(q, v, 0)` (exact, no discretization). Pass external
     * forces in the **body** frame; transforming them yourself is a common
     * sign/frame error.
     *
     * @see aba, crba, rnea_derivatives
     * @guide{math,Section "RNEA: recursive Newton--Euler inverse dynamics"}
     */
    // clang-format on
    template <class T>
    void rnea(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
#endif
        detail::rnea_unchecked(model, workspace, q, v, a, external_forces, tau);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau output");
#endif
        detail::rnea_unchecked(model.view(), workspace, q, v, a, external_forces, tau);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: @f$\tau=\mathrm{RNEA}(q,v,a)-J_c^{\mathsf T}\lambda@f$, the contacts adding to any
     * body wrenches in `external_forces` (which may be null).
     */
    // clang-format on
    template <class T>
    void rnea(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, const ContactForces<T>& contacts,
        T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::validate_contacts(model, contacts);
#endif
        detail::rnea_unchecked(model, workspace, q, v, a, external_forces, tau, &contacts);
    }

    /** @overload */
    template <class T>
    void rnea(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        rnea(model.view(), workspace, q, v, a, external_forces, contacts, tau);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void rnea(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

} // namespace articulus
