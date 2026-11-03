#pragma once

// clang-format off
/**
 * @file nonlinear_effects.hpp
 * @brief The nonlinear effects @f$h(q,v)=C(q,v)v+g(q)@f$, and their JVP and VJP.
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
        nonlinear_effects(model.view(), workspace, q, v, external_forces, h);
    }

    /** @overload */
    template <class T>
    void nonlinear_effects(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h)
    {
        nonlinear_effects(model.view(), workspace, q, v, h);
    }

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

} // namespace articulus
