#pragma once

// clang-format off
/**
 * @file rnea_jvp.hpp
 * @brief Forward-mode (Jacobian-vector product) companion to RNEA.
 *
 * @details
 * Analytical (not finite-difference, not autodiff), but for a single
 * directional derivative rather than the full Jacobian: given a tangent
 * direction @f$(\delta q,\delta v,\delta a)@f$, computes
 * @f$\delta\tau=\partial\tau/\partial q\,\delta q+\partial\tau/\partial v\,\delta v
 * +M(q)\,\delta a@f$ in one extra @f$O(N_b)@f$ tree pass, without assembling
 * either @f$n_v\times n_v@f$ Jacobian `rnea_derivatives()`/`crba()` would need
 * for that same contraction. Prefer this over `rnea_derivatives` + `crba` +
 * two matrix-vector products whenever only one direction is needed.
 *
 * @guide{math,Part "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void rnea_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
            const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
            T* tau, T* dtau, const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            DynamicsContext<T, HasMimic> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, tau };
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            context.external_force_tangents = external_force_tangents;
            context.dtau_output = dtau;
            context.param_tangents = (param_tangents != nullptr && !param_tangents->empty())
                ? param_tangents
                : nullptr;
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            algorithm_core::rnea_jvp(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

        template <class T>
        void rnea_jvp_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, const SpatialForce<T>* external_forces,
            const SpatialForce<T>* external_force_tangents, T* tau, T* dtau,
            const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            if (model.nmimic > 0) {
                rnea_jvp_impl<true>(model, workspace, jvp, v, a, dq, dv, da, external_forces,
                    external_force_tangents, tau, dtau, contacts, param_tangents);
            } else {
                rnea_jvp_impl<false>(model, workspace, jvp, v, a, dq, dv, da, external_forces,
                    external_force_tangents, tau, dtau, contacts, param_tangents);
            }
        }

        template <bool HasMimic, class T>
        void rnea_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* v, const T* a, const TangentGroup<T>& tangents,
            const SpatialForce<T>* external_forces, T* tau, T* dtau,
            const ContactForces<T>* contacts = nullptr)
        {
            static_assert(sizeof(SpatialForce<T>) == 6 * sizeof(T));
            DynamicsContext<T, HasMimic> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, tau };
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            algorithm_core::rnea(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });

            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t fm = contacts != nullptr && contacts->set != nullptr
                ? static_cast<std::size_t>(contacts->set->force_dimension())
                : 0;
            const auto* ext_tangents
                = reinterpret_cast<const SpatialForce<T>*>(tangents.d_external_forces);
            const T* contact_tangents = tangents.d_contact_forces != nullptr
                ? tangents.d_contact_forces
                : (contacts != nullptr ? contacts->tangents : nullptr);
            const bool has_params = !tangents.parameters.empty();
            for (int j = 0; j < tangents.count; ++j) {
                const std::size_t offset = static_cast<std::size_t>(j) * nv;
                context.dq_input = tangents.dq != nullptr ? tangents.dq + offset : nullptr;
                context.dv_input = tangents.dv != nullptr ? tangents.dv + offset : nullptr;
                context.da_input = tangents.da != nullptr ? tangents.da + offset : nullptr;
                context.external_force_tangents = ext_tangents != nullptr
                    ? ext_tangents + static_cast<std::size_t>(j) * nb
                    : nullptr;
                context.contact_force_tangents = contact_tangents != nullptr
                    ? contact_tangents + static_cast<std::size_t>(j) * fm
                    : nullptr;
                ParameterTangents<T> param_slice;
                if (has_params) {
                    param_slice = tangents.parameters_at(j, model.njoints, model.nv);
                    context.param_tangents = &param_slice;
                } else {
                    context.param_tangents = nullptr;
                }
                context.dtau_output = dtau + offset;
                algorithm_core::rnea_jvp_tangent(context);
            }
        }

        template <class T>
        void rnea_jvp_group_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a,
            const TangentGroup<T>& tangents, const SpatialForce<T>* external_forces, T* tau,
            T* dtau, const ContactForces<T>* contacts = nullptr)
        {
            require_tangent_count(tangents.count, "rnea_jvp");
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            if (model.nmimic > 0) {
                rnea_jvp_group_impl<true>(
                    model, workspace, jvp, v, a, tangents, external_forces, tau, dtau, contacts);
            } else {
                rnea_jvp_group_impl<false>(
                    model, workspace, jvp, v, a, tangents, external_forces, tau, dtau, contacts);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and its directional derivative @f$\delta\tau@f$ in one pass.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param dq Tangent direction for `q` (same tangent layout as `v`), length `nv`.
     * @param dv Tangent direction for `v`, length `nv`.
     * @param da Tangent direction for `a`, length `nv`.
     * @param external_forces Optional array of one body-frame wrench per body; `nullptr` for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`, held
     *        constant in each body's own frame like `external_forces` itself; `nullptr` for none
     *        (a fixed, not perturbed, external wrench).
     * @param tau Output generalized forces, length `nv` (same as `rnea(model, workspace, q, v, a,
     *        external_forces, tau)`).
     * @param dtau Output directional derivative, length `nv`.
     *
     * @math
     * Mirrors `rnea`'s own forward/backward recursion with a tangent
     * companion at every step, instead of `rnea_derivatives`' world-frame
     * full-Jacobian trick; see `detail/core/rnea_jvp.hpp` for the per-step
     * identities. The configuration tangent `dq` uses the same right
     * (body-local) trivialization as `rnea_derivatives`'s columns,
     * @f$q\oplus\varepsilon\,\delta q=q\,\mathrm{Exp}(\varepsilon\,\delta q)@f$.
     *
     * @impl
     * One ordinary `rnea()` call (needed for its primal `v`, `a`, `c`, and
     * body-frame force, which the tangent pass reads) plus one more
     * forward+backward tree pass. @f$O(N_b)@f$ total, with no @f$n_v@f$- or
     * @f$n_v^2@f$-sized output ever built.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape (about 2x a plain `rnea` call).
     *
     * @hint
     * Exact check without finite differences: summing `rnea_jvp` over the `nv` standard
     * basis directions for `dq` (zero `dv`, `da`) reproduces `rnea_derivatives`'s `dtau_dq`
     * column by column, and likewise `da` alone reproduces `crba`'s `M(q)` acting on that
     * direction.
     *
     * @see rnea, rnea_derivatives, crba
     * @guide{math,Part "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        T* tau, T* dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_finite_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
        detail::require_finite_buffer(dv, static_cast<std::size_t>(model.nv), "dv input");
        detail::require_finite_buffer(da, static_cast<std::size_t>(model.nv), "da input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv), "dtau output");
#endif
        detail::rnea_jvp_unchecked(model, workspace, jvp, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        T* tau, T* dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        detail::require_finite_buffer(dq, static_cast<std::size_t>(model.nv()), "dq input");
        detail::require_finite_buffer(dv, static_cast<std::size_t>(model.nv()), "dv input");
        detail::require_finite_buffer(da, static_cast<std::size_t>(model.nv()), "da input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau output");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv()), "dtau output");
#endif
        detail::rnea_jvp_unchecked(model.view(), workspace, jvp, q, v, a, dq, dv, da,
            external_forces, external_force_tangents, tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, jvp, q, v, a, dq, dv, da,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr), tau, dtau);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, jvp, q, v, a, dq, dv, da,
            static_cast<const SpatialForce<T>*>(nullptr),
            static_cast<const SpatialForce<T>*>(nullptr), tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.tangents` is the tangent of their forces (null for none), and the forces given
     * in world coordinates turn with their bodies along @f$\delta q@f$.
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>& contacts, T* tau, T* dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_finite_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
        detail::require_finite_buffer(dv, static_cast<std::size_t>(model.nv), "dv input");
        detail::require_finite_buffer(da, static_cast<std::size_t>(model.nv), "da input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv), "dtau output");
        detail::validate_contacts(model, contacts);
#endif
        detail::rnea_jvp_unchecked(model, workspace, jvp, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, &contacts);
    }

    /** @overload */
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents,
        const ContactForces<T>& contacts, T* tau, T* dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        rnea_jvp(model.view(), workspace, jvp, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, contacts, tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief Multi-tangent RNEA JVP: runs primal `rnea` once and evaluates `tangents.count`
     * tangent directions (`dq`, `dv`, `da`, optional `d_external_forces`, `d_contact_forces`)
     * into `dtau` `(count, nv)` without recomputing the primal pass.
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const TangentGroup<T>& tangents,
        const SpatialForce<T>* external_forces, T* tau, T* dtau,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::require_tangent_count(tangents.count, "rnea_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(dtau,
            static_cast<std::size_t>(tangents.count) * static_cast<std::size_t>(model.nv),
            "dtau output");
        if (contacts != nullptr) {
            detail::validate_contacts(model, *contacts);
        }
        detail::validate_parameter_tangents(model, tangents.parameters);
#endif
        detail::rnea_jvp_group_unchecked(
            model, workspace, jvp, q, v, a, tangents, external_forces, tau, dtau, contacts);
    }

    // clang-format off
    /**
     * @overload
     * @brief Single-tangent RNEA JVP with model parameter tangents (`dq`, `dv`, `da` may be null).
     */
    // clang-format on
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const ParameterTangents<T>& param_tangents, T* tau, T* dtau,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
        detail::require_buffer(dtau, static_cast<std::size_t>(model.nv), "dtau output");
        if (contacts != nullptr) {
            detail::validate_contacts(model, *contacts);
        }
        detail::validate_parameter_tangents(model, param_tangents);
#endif
        detail::rnea_jvp_unchecked(model, workspace, jvp, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, contacts, &param_tangents);
    }

    /** @overload */
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const ParameterTangents<T>& param_tangents, T* tau, T* dtau,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        rnea_jvp(model.view(), workspace, jvp, q, v, a, dq, dv, da, param_tangents, tau, dtau,
            external_forces, external_force_tangents, contacts);
    }

    /** @overload */
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const TangentGroup<T>& tangents,
        const SpatialForce<T>* external_forces, T* tau, T* dtau,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        rnea_jvp(
            model.view(), workspace, jvp, q, v, a, tangents, external_forces, tau, dtau, contacts);
    }

    /** @overload */
    template <class T>
    void rnea_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const TangentGroup<T>& tangents, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, jvp, q, v, a, tangents,
            static_cast<const SpatialForce<T>*>(nullptr), tau, dtau);
    }

    /** @overload */
    template <class T>
    void rnea_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q,
        const T* v, const T* a, const TangentGroup<T>& tangents, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, jvp, q, v, a, tangents,
            static_cast<const SpatialForce<T>*>(nullptr), tau, dtau);
    }

} // namespace articulus
