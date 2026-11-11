#pragma once

// clang-format off
/**
 * @file centroidal_vjp.hpp
 * @brief Packed CPU SIMD cotangents: see `algorithm/centroidal_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_Gv@f$ and the cotangents of @f$\bar h@f$ (6 values): @f$\bar q@f$, and @f$\bar v=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_Gx@f$ and the cotangents of @f$\bar h@f$: @f$\bar q@f$, and @f$\bar x=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, x, q_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: @f$\bar q@f$, and @f$\bar f=A_G\bar y@f$ (6 values). This is `centroidal_map_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* y_bar, const T* f, T* y, T* q_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, workspace, y_bar, y, q_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$\dot h@f$ and the cotangents of @f$\bar{\dot h}@f$ (6 values) in @f$(q,v,a)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_time_variation_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dh_bar,
        T* q_bar, T* v_bar, T* a_bar, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, a, q_bar, v_bar, a_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.a = a;
        arguments.f = dh_bar;
        arguments.h = dh;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = a_bar;
        detail::run_dynamics_product<
            detail::DynamicsProduct::centroidal_momentum_time_variation_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=\dot A_G(q,v)x@f$ and the cotangents of @f$\bar h@f$ (6 values) in @f$(q,v,x)@f$; @f$\bar x=\dot A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* h_bar,
        T* q_bar, T* v_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=\dot A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: `centroidal_map_time_variation_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped, and @f$\bar f=\dot A_G\bar y@f$ (6 values).
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* y_bar, const T* f, T* y,
        T* q_bar, T* v_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_vjp`, with `map_bar[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* map_bar, T* q_bar)
    {
        detail::require_coordinate_arrays(model, workspace, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
            static_cast<T*>(nullptr));
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_vjp` with an inertia cotangent:
     * `map_bar[(column * 6 + entry) * batch + robot]` and `inertia_bar[(row * 6 + column) * batch +
     * robot]`, either null.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* map_bar, const T* inertia_bar, T* q_bar)
    {
        detail::require_coordinate_arrays(model, workspace, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
            static_cast<T*>(nullptr), inertia_bar);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_time_variation_vjp`, with `map_rate_bar[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* map_rate_bar, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, v, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), map_rate_bar, q_bar, v_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void centroidal_momentum_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = v;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.x_bar = v_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, x, q_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = x;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* y_bar, const T* f, T* y, T* q_bar,
            T* f_bar)
        {
            detail::require_coordinate_arrays(model, workspace, y_bar, y, q_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = y_bar;
            arguments.f = f;
            arguments.h = f_bar;
            arguments.q_bar = q_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_momentum_time_variation_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dh_bar,
            T* q_bar, T* v_bar, T* a_bar, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, v, a, q_bar, v_bar, a_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.a = a;
            arguments.f = dh_bar;
            arguments.h = dh;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = a_bar;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_momentum_time_variation_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* h_bar,
            T* q_bar, T* v_bar, T* x_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* y_bar, const T* f,
            T* y, T* q_bar, T* v_bar, T* f_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = y_bar;
            arguments.f = f;
            arguments.h = f_bar;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* map_bar, T* q_bar)
        {
            detail::require_coordinate_arrays(model, workspace, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, static_cast<const T*>(nullptr),
                static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
                static_cast<T*>(nullptr));
        }

        // `inertia_bar[robot * 36 + row * 6 + column]`, either cotangent null.
        template <class T, int Width>
        void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* map_bar, const T* inertia_bar, T* q_bar)
        {
            detail::require_coordinate_arrays(model, workspace, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, static_cast<const T*>(nullptr),
                static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
                static_cast<T*>(nullptr), inertia_bar);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* map_rate_bar, T* q_bar,
            T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, v, static_cast<const T*>(nullptr),
                static_cast<const T*>(nullptr), map_rate_bar, q_bar, v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
