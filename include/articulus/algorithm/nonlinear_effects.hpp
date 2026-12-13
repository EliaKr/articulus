#pragma once

// clang-format off
/**
 * @file nonlinear_effects.hpp
 * @brief The nonlinear effects @f$h(q,v)=C(q,v)v+g(q)@f$; their JVP and VJP are in `nonlinear_effects_jvp.hpp` and
 * `nonlinear_effects_vjp.hpp`.
 *
 * @details
 * This is `rnea` at @f$a=0@f$, without a buffer of zeros, and it follows RNEA's convention: damping
 * and friction are included (they are torques that depend only on @f$v@f$), as are external forces
 * where the overload takes them, and armature is not (it multiplies @f$a@f$). So
 * @f$C(q,v)v+g(q)@f$ equals this only on a model with neither damping nor friction, and no external
 * forces.
 *
 * @guide{implementation,Section "Coriolis matrix and nonlinear effects"}
 */
// clang-format on

#include <articulus/algorithm/detail/dynamics_products.hpp>

namespace articulus
{
    // clang-format off
    /**
     * @brief Compute @f$h(q,v)=\mathrm{RNEA}(q,v,0)@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param external_forces Optional array of one body-frame wrench per body; `nullptr` for none.
     * @param h Output, length `nv`.
     * @complexity @f$O(N_b)@f$.
     * @see rnea, coriolis_matrix
     */
    // clang-format on
    template <class T>
    void nonlinear_effects(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const SpatialForce<T>* external_forces, T* h)
    {
        detail::require_coordinate_arrays(model, v, h);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y = h;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, workspace, nullptr, nullptr, q, arguments, external_forces);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h)
    {
        nonlinear_effects(model, workspace, q, v, static_cast<const SpatialForce<T>*>(nullptr), h);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const SpatialForce<T>* external_forces, T* h)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        nonlinear_effects(model.view(), workspace, q, v, external_forces, h);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        nonlinear_effects(model.view(), workspace, q, v, h);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: @f$h-J_c^{\mathsf T}\lambda@f$, the contacts adding to any body wrenches in
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T>
    void nonlinear_effects(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* h)
    {
        detail::require_coordinate_arrays(model, v, h);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_contacts(model, contacts);
#endif
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.y = h;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects>(
            model, workspace, nullptr, nullptr, q, arguments, external_forces, &contacts);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* h)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        nonlinear_effects(model.view(), workspace, q, v, external_forces, contacts, h);
    }

} // namespace articulus
