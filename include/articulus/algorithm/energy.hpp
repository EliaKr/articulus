#pragma once

// clang-format off
/**
 * @file energy.hpp
 * @brief The generalized gravity @f$g(q)@f$, and the potential and kinetic energies with their gradients.
 *
 * @details
 * @f$g(q)@f$ is the torque that balances gravity, `rnea(q, 0, 0)` on a model without external forces, and the gradient
 * of the potential energy @f$V(q)=-M\,g^{\mathsf T} c(q)@f$, so both cost one pass of the world map. The kinetic energy is
 * @f$T(q,v)=\tfrac12v^{\mathsf T}M(q)v@f$ for the @f$M@f$ that `crba` reports, armature included. Its gradient in
 * @f$q@f$ holds @f$v@f$ fixed in the joints' own coordinates, the body velocities for a floating base, in which
 * @f$T@f$ does not depend on the base's pose.
 *
 * @guide{implementation,Section "Gravity and energy"}
 *
 * The tangents are in `energy_jvp.hpp` and the cotangents in `energy_vjp.hpp`.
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        generalized_gravity(model.view(), workspace, q, g);
    }

    // clang-format off
    /**
     * @brief The potential energy @f$V(q)=-M\,g^{\mathsf T} c(q)@f$, and with `q_bar` its gradient, which is
     * @f$g(q)@f$.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return potential_energy(model.view(), workspace, q, q_bar);
    }

    // clang-format off
    /**
     * @brief The kinetic energy @f$T(q,v)=\tfrac12v^{\mathsf T}M(q)v@f$, and with `q_bar` and `v_bar` its
     * gradients; @f$\partial T/\partial v=M(q)v@f$.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return kinetic_energy(model.view(), workspace, q, v, q_bar, v_bar);
    }

} // namespace articulus
