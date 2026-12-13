#pragma once

// clang-format off
/**
 * @file nonlinear_effects_jvp.hpp
 * @brief The tangent of the nonlinear effects along @f$(\delta q,\delta v)@f$, through `rnea_jvp` at @f$a=0@f$.
 */
// clang-format on

#include <articulus/algorithm/nonlinear_effects.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$h@f$ and its tangent along @f$(\delta q,\delta v)@f$, through `rnea_jvp` at
     * @f$a=0@f$.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param dq Tangent of `q`, length `nv`.
     * @param dv Tangent of `v`, length `nv`.
     * @param external_forces Optional wrenches, held constant in each body's frame.
     * @param h Output @f$h(q,v)@f$, length `nv`.
     * @param dh Output tangent of `h`, length `nv`.
     */
    // clang-format on
    template <class T>
    void nonlinear_effects_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv,
        const SpatialForce<T>* external_forces, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, dq, dv, h, dh);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, &jvp, nullptr, q, arguments, external_forces);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv, T* h, T* dh)
    {
        nonlinear_effects_jvp(model, workspace, jvp, q, v, dq, dv,
            static_cast<const SpatialForce<T>*>(nullptr), h, dh);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* dq, const T* dv, const SpatialForce<T>* external_forces,
        T* h, T* dh)
    {
        nonlinear_effects_jvp(model.view(), workspace, jvp, q, v, dq, dv, external_forces, h, dh);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* dq, const T* dv, T* h, T* dh)
    {
        nonlinear_effects_jvp(model.view(), workspace, jvp, q, v, dq, dv, h, dh);
    }

    // clang-format off
    /** @brief With contacts, `contacts.tangents` their forces' tangent (or null). @overload */
    // clang-format on
    template <class T>
    void nonlinear_effects_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, dq, dv, h, dh);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_contacts(model, contacts);
#endif
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, &jvp, nullptr, q, arguments, external_forces, &contacts);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* dq, const T* dv, const SpatialForce<T>* external_forces,
        const ContactForces<T>& contacts, T* h, T* dh)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        nonlinear_effects_jvp(
            model.view(), workspace, jvp, q, v, dq, dv, external_forces, contacts, h, dh);
    }

    namespace detail
    {
        template <bool HasMimic, class T>
        void nonlinear_effects_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* v, const TangentGroup<T>& tangents,
            const SpatialForce<T>* external_forces, T* h, T* dh,
            const ContactForces<T>* contacts = nullptr)
        {
            static_assert(sizeof(SpatialForce<T>) == 6 * sizeof(T));
            DynamicsContext<T, HasMimic> base { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, h };
            base.tangent_velocity_data = jvp.tangent_velocity_data();
            base.tangent_acceleration_data = jvp.tangent_acceleration_data();
            base.tangent_force_data = jvp.tangent_force_data();
            AttachedContacts<T> attached;
            attach_contacts(base, workspace, contacts, attached);
            algorithm_core::ZeroAccelerationContext<DynamicsContext<T, HasMimic>> context(base);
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
            for (int j = 0; j < tangents.count; ++j) {
                const std::size_t offset = static_cast<std::size_t>(j) * nv;
                context.dq_input = tangents.dq != nullptr ? tangents.dq + offset : nullptr;
                context.dv_input = tangents.dv != nullptr ? tangents.dv + offset : nullptr;
                context.external_force_tangents = ext_tangents != nullptr
                    ? ext_tangents + static_cast<std::size_t>(j) * nb
                    : nullptr;
                context.contact_force_tangents = contact_tangents != nullptr
                    ? contact_tangents + static_cast<std::size_t>(j) * fm
                    : nullptr;
                context.dtau_output = dh + offset;
                algorithm_core::rnea_jvp_tangent(context);
            }
        }
    } // namespace detail

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const TangentGroup<T>& tangents,
        const SpatialForce<T>* external_forces, T* h, T* dh,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::require_tangent_count(tangents.count, "nonlinear_effects_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(h, static_cast<std::size_t>(model.nv), "h output");
        detail::require_buffer(dh,
            static_cast<std::size_t>(tangents.count) * static_cast<std::size_t>(model.nv),
            "dh output");
        if (contacts != nullptr) {
            detail::validate_contacts(model, *contacts);
        }
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            detail::nonlinear_effects_jvp_group_impl<true>(
                model, workspace, jvp, v, tangents, external_forces, h, dh, contacts);
        } else {
            detail::nonlinear_effects_jvp_group_impl<false>(
                model, workspace, jvp, v, tangents, external_forces, h, dh, contacts);
        }
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const TangentGroup<T>& tangents,
        const SpatialForce<T>* external_forces, T* h, T* dh,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        nonlinear_effects_jvp(
            model.view(), workspace, jvp, q, v, tangents, external_forces, h, dh, contacts);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const TangentGroup<T>& tangents, T* h, T* dh)
    {
        nonlinear_effects_jvp(model, workspace, jvp, q, v, tangents,
            static_cast<const SpatialForce<T>*>(nullptr), h, dh);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const TangentGroup<T>& tangents, T* h, T* dh)
    {
        nonlinear_effects_jvp(model, workspace, jvp, q, v, tangents,
            static_cast<const SpatialForce<T>*>(nullptr), h, dh);
    }

} // namespace articulus
