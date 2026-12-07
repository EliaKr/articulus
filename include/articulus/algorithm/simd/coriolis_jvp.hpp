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
     * `[(robot * nv + row) * nv + column]`.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* C, T* dC, int tangent_group = 1)
    {
        detail::require_coordinate_arrays(model, workspace, v);
        if (tangent_group > 1) {
            detail::dense_jvp_group(model, workspace, q, v, dq, dv, C, dC, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr), tangent_group);
            return;
        }
        detail::require_coordinate_arrays(model, workspace, dq, dv);
        detail::dense_jvp(model, workspace, q, v, dq, dv, C, dC, static_cast<T*>(nullptr),
            static_cast<T*>(nullptr));
    }

    /** @overload */
    template <class T, int Width>
    void coriolis_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* x, const TangentGroup<T>& group, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.dx = group.dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product_jvp_group<detail::DynamicsProduct::coriolis_matvec_jvp>(
            model, workspace, q, arguments, group.count);
    }

    /** @overload */
    template <class T, int Width>
    void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, const TangentGroup<T>& group, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.dx = group.dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product_jvp_group<
            detail::DynamicsProduct::coriolis_transpose_matvec_jvp>(
            model, workspace, q, arguments, group.count);
    }

} // namespace articulus::simd
