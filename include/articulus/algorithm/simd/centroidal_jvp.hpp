#pragma once

// clang-format off
/**
 * @file centroidal_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/centroidal_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_Gv@f$ and its tangent along @f$(\delta q,\delta v)@f$, closed form.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.dq = dq;
        arguments.dx = dv;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_Gx@f$ and its tangent along @f$(\delta q,\delta x)@f$: @f$\dot A_G(q,\delta q)x+A_G\delta x@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const T* dq, const T* dx, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, x, dq, dx);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dx = dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=A_G^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta f)@f$: @f$\dot A_G(q,\delta q)^{\mathsf T}f+A_G^{\mathsf T}\delta f@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_transpose_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* dq, const T* f, const T* df, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, dq, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.dq = dq;
        arguments.df = df;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_transpose_matvec_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$\dot h@f$ and its tangent along @f$(\delta q,\delta v,\delta a)@f$, closed form through RNEA's tangents.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_time_variation_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dq,
        const T* dv, const T* da, T* dh, T* ddh)
    {
        detail::require_coordinate_arrays(model, workspace, v, a, dq, dv, da);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.a = a;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.da = da;
        arguments.h = dh;
        arguments.dh = ddh;
        detail::run_dynamics_product<
            detail::DynamicsProduct::centroidal_momentum_time_variation_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=\dot A_G(q,v)x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$, second order in @f$q@f$ with no second-order tensor.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_matvec_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* dq,
        const T* dv, const T* dx, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta v,\delta f)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* dq, const T* dv,
        const T* f, const T* df, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.f = f;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.df = df;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<
            detail::DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_time_variation_jvp`, each `[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* dq, const T* dv, T* map_rate, T* dmap_rate)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv);
        detail::dense_jvp_coordinate_major(model, workspace, q, v, dq, dv, static_cast<T*>(nullptr),
            static_cast<T*>(nullptr), map_rate, dmap_rate);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_jvp`: the map and its tangent in the layout of
     * `centroidal_map`, the inertias `inertia[(row * 6 + column) * batch + robot]`, any output null.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, T* map, T* map_tangent, T* inertia, T* inertia_tangent)
    {
        detail::require_coordinate_arrays(model, workspace, dq);
        detail::centroidal_map_run<ArrayLayout::coordinate_major>(
            model, workspace, q, dq, map, map_tangent, inertia, inertia_tangent);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void centroidal_momentum_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* dq, const T* dv, T* h, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = v;
            arguments.dq = dq;
            arguments.dx = dv;
            arguments.h = h;
            arguments.dh = dh;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* x, const T* dq, const T* dx, T* h, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, x, dq, dx);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = x;
            arguments.dq = dq;
            arguments.dx = dx;
            arguments.h = h;
            arguments.dh = dh;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_transpose_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* dq, const T* f, const T* df, T* y,
            T* dy)
        {
            detail::require_coordinate_arrays(model, workspace, dq, y, dy);
            detail::DynamicsProductArguments<T> arguments;
            arguments.f = f;
            arguments.dq = dq;
            arguments.df = df;
            arguments.y = y;
            arguments.dy = dy;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_map_transpose_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_momentum_time_variation_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dq,
            const T* dv, const T* da, T* dh, T* ddh)
        {
            detail::require_coordinate_arrays(model, workspace, v, a, dq, dv, da);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.a = a;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.da = da;
            arguments.h = dh;
            arguments.dh = ddh;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_momentum_time_variation_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* dq,
            const T* dv, const T* dx, T* h, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.dx = dx;
            arguments.h = h;
            arguments.dh = dh;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_transpose_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* dq, const T* dv,
            const T* f, const T* df, T* y, T* dy)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv, y, dy);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.f = f;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.df = df;
            arguments.y = y;
            arguments.dy = dy;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* dq, const T* dv,
            T* map_rate, T* dmap_rate)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv);
            detail::dense_jvp_robot_major(model, workspace, q, v, dq, dv, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr), map_rate, dmap_rate);
        }

        // `inertia[robot * 36 + row * 6 + column]`, as its tangent; any output null.
        template <class T, int Width>
        void centroidal_map_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* dq, T* map, T* map_tangent, T* inertia, T* inertia_tangent)
        {
            detail::require_coordinate_arrays(model, workspace, dq);
            detail::centroidal_map_run<ArrayLayout::robot_major>(
                model, workspace, q, dq, map, map_tangent, inertia, inertia_tangent);
        }

    } // namespace robot_major

} // namespace articulus::simd
