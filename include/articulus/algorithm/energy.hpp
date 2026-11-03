#pragma once

// clang-format off
/**
 * @file energy.hpp
 * @brief The generalized gravity @f$g(q)@f$ with its JVP and VJP, and the potential and kinetic energies with their gradients.
 *
 * @details
 * @f$g(q)@f$ is the torque that balances gravity, `rnea(q, 0, 0)` on a model without external forces, and the gradient
 * of the potential energy @f$V(q)=-M\,g\cdot c(q)@f$, so both cost one pass of the world map. The kinetic energy is
 * @f$T(q,v)=\tfrac12v^{\mathsf T}M(q)v@f$ for the @f$M@f$ that `crba` reports, armature included. Its gradient in
 * @f$q@f$ holds @f$v@f$ fixed in the joints' own coordinates, the body velocities for a floating base, in which
 * @f$T@f$ does not depend on the base's pose.
 *
 * @guide{implementation,Section "Gravity and energy"}
 */
// clang-format on

#include <articulus/algorithm/detail/dynamics_products.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The generalized gravity @f$g(q)@f$, `nv` values.
     * @complexity @f$O(N_b)@f$.
     * @see nonlinear_effects, potential_energy
     */
    // clang-format on
    template <class T>
    void generalized_gravity(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* g)
    {
        detail::require_coordinate_arrays(model, g);
        detail::DynamicsProductArguments<T> arguments;
        arguments.y = g;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity(const Model<T>& model, Workspace<T>& workspace, const T* q, T* g)
    {
        generalized_gravity(model.view(), workspace, q, g);
    }

    // clang-format off
    /**
     * @brief @f$g(q)@f$ and its tangent along @f$\delta q@f$.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_jvp(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, dq, g, dg);
        detail::DynamicsProductArguments<T> arguments;
        arguments.dq = dq;
        arguments.y = g;
        arguments.dy = dg;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity_jvp>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        generalized_gravity_jvp(model.view(), workspace, q, dq, g, dg);
    }

    // clang-format off
    /**
     * @brief @f$g(q)@f$ and the gradient @f$\bar q@f$ of @f$\bar g\cdot g(q)@f$, in one pass.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* g_bar, T* g, T* q_bar)
    {
        detail::require_coordinate_arrays(model, g_bar, g, q_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.y_bar = g_bar;
        arguments.y = g;
        arguments.q_bar = q_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity_vjp>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity_vjp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* g_bar, T* g, T* q_bar)
    {
        generalized_gravity_vjp(model.view(), workspace, q, g_bar, g, q_bar);
    }

    // clang-format off
    /**
     * @brief The potential energy @f$V(q)=-M\,g\cdot c(q)@f$, and with `q_bar` its gradient, which is
     * @f$g(q)@f$.
     * @param q_bar Output, `nv` values, or null.
     */
    // clang-format on
    template <class T>
    T potential_energy(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* q_bar = nullptr)
    {
        T energy { };
        detail::DynamicsProductArguments<T> arguments;
        arguments.h = &energy;
        arguments.q_bar = q_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::potential_energy>(
            model, workspace, nullptr, nullptr, q, arguments);
        return energy;
    }

    /** @overload */
    template <class T>
    T potential_energy(
        const Model<T>& model, Workspace<T>& workspace, const T* q, T* q_bar = nullptr)
    {
        return potential_energy(model.view(), workspace, q, q_bar);
    }

    // clang-format off
    /**
     * @brief The kinetic energy @f$T(q,v)=\tfrac12v^{\mathsf T}M(q)v@f$, and with `q_bar` and `v_bar` its
     * gradients; @f$\partial T/\partial v=M(q)v@f$.
     * @param q_bar Output, `nv` values, or null.
     * @param v_bar Output, `nv` values, or null.
     * @complexity @f$O(N_b)@f$, one pass and one more with a gradient.
     */
    // clang-format on
    template <class T>
    T kinetic_energy(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        T* q_bar = nullptr, T* v_bar = nullptr)
    {
        detail::require_coordinate_arrays(model, v);
        T energy { };
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.h = &energy;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::kinetic_energy>(
            model, workspace, nullptr, nullptr, q, arguments);
        return energy;
    }

    /** @overload */
    template <class T>
    T kinetic_energy(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        T* q_bar = nullptr, T* v_bar = nullptr)
    {
        return kinetic_energy(model.view(), workspace, q, v, q_bar, v_bar);
    }

} // namespace articulus
