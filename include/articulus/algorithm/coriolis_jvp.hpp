#pragma once

// clang-format off
/**
 * @file coriolis_jvp.hpp
 * @brief Tangents of the Coriolis matrix and its products along @f$(\delta q,\delta v)@f$.
 */
// clang-format on

#include <articulus/algorithm/coriolis.hpp>
#include <articulus/algorithm/detail/core/coriolis_jvp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$C(q,v)@f$ and its tangent @f$dC=\partial_qC[dq]+C(q,dv)@f$, both dense and row-major.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param dq Tangent of `q`, length `nv`.
     * @param dv Tangent of `v`, length `nv`.
     * @param C Output, @f$n_v\times n_v@f$, or null.
     * @param dC Output, @f$n_v\times n_v@f$.
     * @complexity One forward and one backward pass, @f$O(N_bd^2)@f$ for tree depth @f$d@f$, as
     * `coriolis_matrix`.
     * @see coriolis_matvec_jvp
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv, T* C,
        T* dC)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            dC, static_cast<std::size_t>(model.nv) * model.nv, "Coriolis matrix tangent output");
#endif
        detail::require_coordinate_arrays(model, v, dq, dv);
        detail::dense_jvp_run<T>(
            model, workspace, derivatives, q, v, dq, dv, C, dC, nullptr, nullptr);
    }

    /** @overload */
    template <class T>
    void coriolis_matrix_jvp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv, T* C,
        T* dC)
    {
        coriolis_matrix_jvp(model.view(), workspace, derivatives, q, v, dq, dv, C, dC);
    }

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
    {
        coriolis_matvec_jvp(model.view(), workspace, jvp, q, v, x, dq, dv, dx, y, dy);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const TangentGroup<T>& group,
        T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.dx = group.dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product_jvp_group<detail::DynamicsProduct::coriolis_matvec_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* x, const TangentGroup<T>& group, T* y, T* dy)
    {
        coriolis_matvec_jvp(model.view(), workspace, jvp, q, v, x, group, y, dy);
    }

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        coriolis_transpose_matvec_jvp(model.view(), workspace, jvp, q, v, x, dq, dv, dx, y, dy);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const TangentGroup<T>& group,
        T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, y);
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
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const TangentGroup<T>& group,
        T* y, T* dy)
    {
        coriolis_transpose_matvec_jvp(model.view(), workspace, jvp, q, v, x, group, y, dy);
    }

} // namespace articulus
