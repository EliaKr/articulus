#pragma once

// clang-format off
/**
 * @file centroidal_vjp.hpp
 * @brief Cotangents of the centroidal momentum, the centroidal map, its time variation and their products.
 */
// clang-format on

#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/detail/core/centroidal_vjp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$h=A_Gv@f$ and the cotangents of @f$\bar h@f$ (6 values): @f$\bar q@f$, and @f$\bar v=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
    {
        detail::require_coordinate_arrays(model, v, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
    {
        centroidal_momentum_vjp(model.view(), workspace, vjp, q, v, h_bar, q_bar, v_bar, h);
    }

    // clang-format off
    /**
     * @brief @f$h=A_Gx@f$ and the cotangents of @f$\bar h@f$: @f$\bar q@f$, and @f$\bar x=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, x, q_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
    {
        centroidal_map_matvec_vjp(model.view(), workspace, vjp, q, x, h_bar, q_bar, x_bar, h);
    }

    // clang-format off
    /**
     * @brief @f$y=A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: @f$\bar q@f$, and @f$\bar f=A_G\bar y@f$ (6 values). This is `centroidal_map_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* y_bar, const T* f, T* y, T* q_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, y_bar, y, q_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_transpose_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* y_bar, const T* f, T* y, T* q_bar, T* f_bar)
    {
        centroidal_map_transpose_matvec_vjp(
            model.view(), workspace, vjp, q, y_bar, f, y, q_bar, f_bar);
    }

    // clang-format off
    /**
     * @brief @f$\dot h@f$ and the cotangents of @f$\bar{\dot h}@f$ (6 values) in @f$(q,v,a)@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const T* dh_bar, T* q_bar,
        T* v_bar, T* a_bar, T* dh)
    {
        detail::require_coordinate_arrays(model, v, a, q_bar, v_bar, a_bar);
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
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_time_variation_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const T* dh_bar, T* q_bar,
        T* v_bar, T* a_bar, T* dh)
    {
        centroidal_momentum_time_variation_vjp(
            model.view(), workspace, vjp, q, v, a, dh_bar, q_bar, v_bar, a_bar, dh);
    }

    // clang-format off
    /**
     * @brief @f$h=\dot A_G(q,v)x@f$ and the cotangents of @f$\bar h@f$ (6 values) in @f$(q,v,x)@f$; @f$\bar x=\dot A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec_vjp(const ModelView<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x,
        const T* h_bar, T* q_bar, T* v_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, v, x, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* h_bar, T* q_bar,
        T* v_bar, T* x_bar, T* h)
    {
        centroidal_map_time_variation_matvec_vjp(
            model.view(), workspace, vjp, q, v, x, h_bar, q_bar, v_bar, x_bar, h);
    }

    // clang-format off
    /**
     * @brief @f$y=\dot A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: `centroidal_map_time_variation_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped, and @f$\bar f=\dot A_G\bar y@f$ (6 values).
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_vjp(const ModelView<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q, const T* v, const T* y_bar,
        const T* f, T* y, T* q_bar, T* v_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, v, y_bar, y, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const T* q, const T* v, const T* y_bar,
        const T* f, T* y, T* q_bar, T* v_bar, T* f_bar)
    {
        centroidal_map_time_variation_transpose_matvec_vjp(
            model.view(), workspace, vjp, q, v, y_bar, f, y, q_bar, v_bar, f_bar);
    }

    // clang-format off
    /**
     * @brief The gradient @f$\bar q@f$ of @f$\operatorname{tr}(\bar A^{\mathsf T} A_G(q))@f$, for a cotangent
     * `map_bar[column * 6 + entry]`, overwritten.
     * @complexity One forward and one backward pass of `coriolis_matrix`, and one more of each
     * over 6-vectors.
     * @see centroidal_map_matvec_vjp, centroidal_map_transpose_matvec_vjp
     */
    // clang-format on
    template <class T>
    void centroidal_map_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* map_bar, T* q_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            map_bar, static_cast<std::size_t>(model.nv) * 6, "centroidal map cotangent");
#endif
        detail::require_coordinate_arrays(model, q_bar);
        detail::dense_vjp_run<T>(
            model, workspace, derivatives, q, nullptr, nullptr, map_bar, nullptr, q_bar, nullptr);
    }

    /** @overload */
    template <class T>
    void centroidal_map_vjp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* map_bar, T* q_bar)
    {
        centroidal_map_vjp(model.view(), workspace, derivatives, q, map_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief The gradient @f$\bar q@f$ of @f$\operatorname{tr}(\bar A^{\mathsf T} A_G(q))+\operatorname{tr}(\bar I^{\mathsf T} I_G(q))@f$, for
     * cotangents `map_bar[column * 6 + entry]` and `inertia_bar[row * 6 + column]` (either null)
     * on the map and on the inertia at the center of mass, overwritten.
     * @complexity As `centroidal_map_vjp`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* map_bar, const T* inertia_bar,
        T* q_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::require_coordinate_arrays(model, q_bar);
        detail::dense_vjp_run<T>(model, workspace, derivatives, q, nullptr, nullptr, map_bar,
            nullptr, q_bar, nullptr, inertia_bar);
    }

    /** @overload */
    template <class T>
    void centroidal_map_vjp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* map_bar, const T* inertia_bar,
        T* q_bar)
    {
        centroidal_map_vjp(model.view(), workspace, derivatives, q, map_bar, inertia_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief The gradients of @f$\operatorname{tr}(\bar D^{\mathsf T}\dot A_G(q,v))@f$, for a cotangent
     * `map_rate_bar[column * 6 + entry]`: @f$\bar q@f$ and @f$\bar v@f$, overwritten.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param map_rate_bar Cotangent of @f$\dot A_G@f$, `map_rate_bar[column * 6 + entry]`.
     * @param q_bar Output, `nv` values.
     * @param v_bar Output, or null.
     * @complexity As `centroidal_map_vjp`.
     * @see centroidal_map_time_variation_matvec_vjp
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* map_rate_bar,
        T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(map_rate_bar, static_cast<std::size_t>(model.nv) * 6,
            "centroidal map time variation cotangent");
#endif
        detail::require_coordinate_arrays(model, v, q_bar);
        detail::dense_vjp_run<T>(
            model, workspace, derivatives, q, v, nullptr, nullptr, map_rate_bar, q_bar, v_bar);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_vjp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* map_rate_bar,
        T* q_bar, T* v_bar)
    {
        centroidal_map_time_variation_vjp(
            model.view(), workspace, derivatives, q, v, map_rate_bar, q_bar, v_bar);
    }

} // namespace articulus
