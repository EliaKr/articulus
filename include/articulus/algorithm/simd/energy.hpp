#pragma once

// clang-format off
/**
 * @file energy.hpp
 * @brief Packed CPU SIMD generalized gravity and energies.
 *
 * Same quantities and conventions as the scalar `algorithm/energy.hpp`, one robot per lane. Coordinate
 * arrays are robot-major, `array[robot * nv + coordinate]`, and energies `energy[robot]`.
 * Per-robot parameters (gravity, inertia, armature) are honored.
 *
 * The tangents are in `energy_jvp.hpp` and the cotangents in `energy_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/simd/detail/dynamics_products.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <DynamicsProduct Product, class T, int Width>
        void energy_product(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* dq, const T* y_bar, T* y, T* dy, T* energy, T* q_bar, T* v_bar)
        {
            DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.dq = dq;
            arguments.y_bar = y_bar;
            arguments.y = y;
            arguments.dy = dy;
            arguments.h = energy;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            run_dynamics_product<Product>(model, workspace, q, arguments);
        }

    } // namespace detail

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* g)
    {
        detail::require_coordinate_arrays(model, workspace, g);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity,
            T, Width>(
            model, workspace, q, nullptr, nullptr, nullptr, g, nullptr, nullptr, nullptr, nullptr);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: `articulus::potential_energy` into `energy[robot]`, and with `q_bar`
     * its gradient.
     */
    // clang-format on
    template <class T, int Width>
    void potential_energy(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        T* energy, T* q_bar = nullptr)
    {
        detail::energy_product<detail::DynamicsProduct::potential_energy,
            T, Width>(model, workspace, q, nullptr, nullptr, nullptr,
            nullptr, nullptr, energy, q_bar, nullptr);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: `articulus::kinetic_energy` into `energy[robot]`, and with `q_bar`
     * and `v_bar` its gradients.
     */
    // clang-format on
    template <class T, int Width>
    void kinetic_energy(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T* energy, T* q_bar = nullptr, T* v_bar = nullptr)
    {
        detail::require_coordinate_arrays(model, workspace, v);
        detail::energy_product<detail::DynamicsProduct::kinetic_energy,
            T, Width>(
            model, workspace, q, v, nullptr, nullptr, nullptr, nullptr, energy, q_bar, v_bar);
    }


} // namespace articulus::simd
