#pragma once

// clang-format off
/**
 * @file energy.hpp
 * @brief Packed CPU SIMD generalized gravity and energies.
 *
 * Same quantities and conventions as the scalar `algorithm/energy.hpp`, one robot per lane. Coordinate arrays are
 * `array[coordinate * batch + robot]` and energies `energy[robot]`; in `simd::robot_major`,
 * `array[robot * nv + coordinate]`. Per-robot parameters (gravity, inertia, armature) are honored.
 */
// clang-format on

#include <articulus/algorithm/simd/detail/dynamics_products.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <DynamicsProduct Product, ArrayLayout Layout, class T, int Width>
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
            run_dynamics_product<Product, Layout>(model, workspace, q, arguments);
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
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, nullptr, nullptr, nullptr, g, nullptr, nullptr, nullptr, nullptr);
    }

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity_jvp`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, workspace, dq, g, dg);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity_jvp,
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, nullptr, dq, nullptr, g, dg, nullptr, nullptr, nullptr);
    }

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity_vjp`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* g_bar, T* g, T* q_bar)
    {
        detail::require_coordinate_arrays(model, workspace, g_bar, g, q_bar);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity_vjp,
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, nullptr, nullptr, g_bar, g, nullptr, nullptr, q_bar, nullptr);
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
            ArrayLayout::coordinate_major, T, Width>(model, workspace, q, nullptr, nullptr, nullptr,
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
            ArrayLayout::coordinate_major, T, Width>(
            model, workspace, q, v, nullptr, nullptr, nullptr, nullptr, energy, q_bar, v_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void generalized_gravity(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* g)
        {
            detail::require_coordinate_arrays(model, workspace, g);
            detail::energy_product<detail::DynamicsProduct::generalized_gravity,
                ArrayLayout::robot_major, T, Width>(model, workspace, q, nullptr, nullptr, nullptr,
                g, nullptr, nullptr, nullptr, nullptr);
        }

        template <class T, int Width>
        void generalized_gravity_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* g, T* dg)
        {
            detail::require_coordinate_arrays(model, workspace, dq, g, dg);
            detail::energy_product<detail::DynamicsProduct::generalized_gravity_jvp,
                ArrayLayout::robot_major, T, Width>(
                model, workspace, q, nullptr, dq, nullptr, g, dg, nullptr, nullptr, nullptr);
        }

        template <class T, int Width>
        void generalized_gravity_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* g_bar, T* g, T* q_bar)
        {
            detail::require_coordinate_arrays(model, workspace, g_bar, g, q_bar);
            detail::energy_product<detail::DynamicsProduct::generalized_gravity_vjp,
                ArrayLayout::robot_major, T, Width>(
                model, workspace, q, nullptr, nullptr, g_bar, g, nullptr, nullptr, q_bar, nullptr);
        }

        template <class T, int Width>
        void potential_energy(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            T* energy, T* q_bar = nullptr)
        {
            detail::energy_product<detail::DynamicsProduct::potential_energy,
                ArrayLayout::robot_major, T, Width>(model, workspace, q, nullptr, nullptr, nullptr,
                nullptr, nullptr, energy, q_bar, nullptr);
        }

        template <class T, int Width>
        void kinetic_energy(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T* energy, T* q_bar = nullptr, T* v_bar = nullptr)
        {
            detail::require_coordinate_arrays(model, workspace, v);
            detail::energy_product<detail::DynamicsProduct::kinetic_energy,
                ArrayLayout::robot_major, T, Width>(
                model, workspace, q, v, nullptr, nullptr, nullptr, nullptr, energy, q_bar, v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
