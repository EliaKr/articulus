#pragma once

// clang-format off
/**
 * @file nonlinear_effects_vjp.hpp
 * @brief The cotangents of the nonlinear effects, through `rnea_vjp` at @f$a=0@f$.
 */
// clang-format on

#include <articulus/algorithm/nonlinear_effects.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$h@f$ and the cotangents @f$(\bar q,\bar v)@f$ of @f$\bar h@f$, through `rnea_vjp` at
     * @f$a=0@f$.
     */
    // clang-format on
    template <class T>
    void nonlinear_effects_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* h_bar,
        const SpatialForce<T>* external_forces, T* h, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, v, h_bar, h, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y_bar = h_bar;
        arguments.y = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp>(
            model, workspace, nullptr, &vjp, q, arguments, external_forces);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* h_bar, T* h, T* q_bar, T* v_bar)
    {
        nonlinear_effects_vjp(model, workspace, vjp, q, v, h_bar,
            static_cast<const SpatialForce<T>*>(nullptr), h, q_bar, v_bar);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* h_bar, const SpatialForce<T>* external_forces, T* h,
        T* q_bar, T* v_bar)
    {
        nonlinear_effects_vjp(
            model.view(), workspace, vjp, q, v, h_bar, external_forces, h, q_bar, v_bar);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* h_bar, T* h, T* q_bar, T* v_bar)
    {
        nonlinear_effects_vjp(model.view(), workspace, vjp, q, v, h_bar, h, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts, `contacts.cotangents` receiving @f$\bar\lambda@f$ (or null).
     */
    // clang-format on
    template <class T>
    void nonlinear_effects_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* h_bar,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* h, T* q_bar,
        T* v_bar)
    {
        detail::require_coordinate_arrays(model, v, h_bar, h, q_bar, v_bar);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_contacts(model, contacts);
#endif
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y_bar = h_bar;
        arguments.y = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_vjp>(
            model, workspace, nullptr, &vjp, q, arguments, external_forces, &contacts);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* h_bar, const SpatialForce<T>* external_forces,
        const ContactForces<T>& contacts, T* h, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        nonlinear_effects_vjp(
            model.view(), workspace, vjp, q, v, h_bar, external_forces, contacts, h, q_bar, v_bar);
    }

} // namespace articulus
