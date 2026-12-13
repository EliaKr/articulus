#pragma once

// clang-format off
/**
 * @file coriolis_vjp.hpp
 * @brief Cotangents of the Coriolis matrix and its products.
 */
// clang-format on

#include <articulus/algorithm/coriolis.hpp>
#include <articulus/algorithm/detail/core/coriolis_vjp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The gradients of @f$\operatorname{tr}(\bar C^{\mathsf T} C(q,v))@f$, for a dense row-major cotangent
     * @f$\bar C@f$: @f$\bar q@f$ and @f$\bar v@f$, overwritten.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param C_bar Cotangent of `C`, @f$n_v\times n_v@f$ row-major.
     * @param q_bar Output, `nv` values.
     * @param v_bar Output, or null.
     * @complexity One forward and one backward pass of `coriolis_matrix`, and one more of each
     * over 6-vectors.
     * @see coriolis_matvec_vjp
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* C_bar, T* q_bar,
        T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            C_bar, static_cast<std::size_t>(model.nv) * model.nv, "Coriolis matrix cotangent");
#endif
        detail::require_coordinate_arrays(model, v, q_bar);
        detail::dense_vjp_run<T>(
            model, workspace, derivatives, q, v, C_bar, nullptr, nullptr, q_bar, v_bar);
    }

    /** @overload */
    template <class T>
    void coriolis_matrix_vjp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* C_bar, T* q_bar,
        T* v_bar)
    {
        coriolis_matrix_vjp(model.view(), workspace, derivatives, q, v, C_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v,x)@f$; @f$\bar x=C^{\mathsf T}\bar y@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        coriolis_matvec_vjp(model.view(), workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
    }

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and the cotangents of @f$\bar y@f$: since @f$\bar y^{\mathsf T} C^{\mathsf T}x=x^{\mathsf T} C\bar y@f$ this is `coriolis_matvec_vjp` with the two swapped, and @f$\bar x=C\bar y@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.y_bar = x;
        arguments.y = x_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        coriolis_transpose_matvec_vjp(
            model.view(), workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
    }

} // namespace articulus
