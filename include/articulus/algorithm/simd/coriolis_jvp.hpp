#pragma once

// clang-format off
/**
 * @file coriolis_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/coriolis_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=Cx@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=C^{\mathsf T}x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::coriolis_matrix_jvp`: @f$C@f$ (or null) and @f$dC@f$,
     * `[(row * nv + column) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* C, T* dC)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv);
        detail::dense_jvp_coordinate_major(model, workspace, q, v, dq, dv, C, dC,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr));
    }

    namespace robot_major
    {

        template <class T, int Width>
        void coriolis_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx, y, dy);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.dx = dx;
            arguments.y = y;
            arguments.dy = dy;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, dq, dv, dx, y, dy);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.dq = dq;
            arguments.dv = dv;
            arguments.dx = dx;
            arguments.y = y;
            arguments.dy = dy;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_matrix_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* dq, const T* dv, T* C, T* dC)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv);
            detail::dense_jvp_robot_major(model, workspace, q, v, dq, dv, C, dC,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr));
        }

    } // namespace robot_major

} // namespace articulus::simd
