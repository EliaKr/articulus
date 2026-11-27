#pragma once

// clang-format off
/**
 * @file nonlinear_effects_jvp.hpp
 * @brief The tangent of the nonlinear effects along @f$(\delta q,\delta v)@f$, through `rnea_jvp` at @f$a=0@f$.
 */
// clang-format on

#include <articulus/algorithm/nonlinear_effects.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$h@f$ and its tangent along @f$(\delta q,\delta v)@f$, through `rnea_jvp` at
     * @f$a=0@f$.
     * @param external_forces Optional wrenches, held constant in each body's frame.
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
    /** @overload @brief With contacts, `contacts.tangents` their forces' tangent (or null). */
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

} // namespace articulus
