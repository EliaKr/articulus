#pragma once

// clang-format off
/**
 * @file coriolis_vjp.hpp
 * @brief Packed CPU SIMD cotangents: see `algorithm/coriolis_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=Cx@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v,x)@f$; @f$\bar x=C^{\mathsf T}\bar y@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=C^{\mathsf T}x@f$ and the cotangents of @f$\bar y@f$: since @f$\bar y\cdot C^{\mathsf T}x=x\cdot C\bar y@f$ this is `coriolis_matvec_vjp` with the two swapped, and @f$\bar x=C\bar y@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.y_bar = x;
        arguments.y = x_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::coriolis_matrix_vjp`, with `C_bar[(row * nv + column) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* C_bar, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, v, C_bar,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), q_bar, v_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void coriolis_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
        {
            detail::require_coordinate_arrays(
                model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.y_bar = y_bar;
            arguments.y = y;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
        {
            detail::require_coordinate_arrays(
                model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = y_bar;
            arguments.y_bar = x;
            arguments.y = x_bar;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_matrix_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* C_bar, T* q_bar, T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, v, C_bar,
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), q_bar, v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
