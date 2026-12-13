#pragma once

// clang-format off
/**
 * @file centroidal_jvp.hpp
 * @brief Tangents of the centroidal momentum, the centroidal map, its time variation and their products.
 */
// clang-format on

#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/detail/core/centroidal_jvp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$h=A_Gv@f$ and its tangent along @f$(\delta q,\delta v)@f$, closed form.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, dq, dv);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.dq = dq;
        arguments.dx = dv;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv, T* h, T* dh)
    {
        centroidal_momentum_jvp(model.view(), workspace, jvp, q, v, dq, dv, h, dh);
    }

    // clang-format off
    /**
     * @brief @f$h=A_Gx@f$ and its tangent along @f$(\delta q,\delta x)@f$: @f$\dot A_G(q,\delta q)x+A_G\delta x@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const T* dq, const T* dx, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, x, dq, dx);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dx = dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const T* dq, const T* dx, T* h, T* dh)
    {
        centroidal_map_matvec_jvp(model.view(), workspace, jvp, q, x, dq, dx, h, dh);
    }

    // clang-format off
    /**
     * @brief @f$y=A_G^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta f)@f$: @f$\dot A_G(q,\delta q)^{\mathsf T}f+A_G^{\mathsf T}\delta f@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* dq, const T* f, const T* df, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, dq, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.dq = dq;
        arguments.df = df;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_transpose_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* dq, const T* f, const T* df, T* y, T* dy)
    {
        centroidal_map_transpose_matvec_jvp(model.view(), workspace, jvp, q, dq, f, df, y, dy);
    }

    // clang-format off
    /**
     * @brief @f$\dot h@f$ and its tangent along @f$(\delta q,\delta v,\delta a)@f$, closed form through RNEA's tangents.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, T* dh, T* ddh)
    {
        detail::require_coordinate_arrays(model, v, a, dq, dv, da);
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
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_time_variation_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, T* dh, T* ddh)
    {
        centroidal_momentum_time_variation_jvp(
            model.view(), workspace, jvp, q, v, a, dq, dv, da, dh, ddh);
    }

    // clang-format off
    /**
     * @brief @f$h=\dot A_G(q,v)x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$, second order in @f$q@f$ with no second-order tensor.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const ModelView<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x,
        const T* dq, const T* dv, const T* dx, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, x, dq, dv, dx);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* h, T* dh)
    {
        centroidal_map_time_variation_matvec_jvp(
            model.view(), workspace, jvp, q, v, x, dq, dv, dx, h, dh);
    }

    // clang-format off
    /**
     * @brief @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta v,\delta f)@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const ModelView<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq,
        const T* dv, const T* f, const T* df, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, dq, dv, y, dy);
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
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq,
        const T* dv, const T* f, const T* df, T* y, T* dy)
    {
        centroidal_map_time_variation_transpose_matvec_jvp(
            model.view(), workspace, jvp, q, v, dq, dv, f, df, y, dy);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const TangentGroup<T>& group, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.dq = group.dq;
        arguments.dx = group.dv;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product_jvp_group<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const TangentGroup<T>& group, T* h, T* dh)
    {
        centroidal_momentum_jvp(model.view(), workspace, jvp, q, v, group, h, dh);
    }

    /** @overload */
    template <class T>
    void centroidal_map_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const TangentGroup<T>& group, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.dq = group.dq;
        arguments.dx = group.dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product_jvp_group<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_map_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const TangentGroup<T>& group, T* h, T* dh)
    {
        centroidal_map_matvec_jvp(model.view(), workspace, jvp, q, x, group, h, dh);
    }

    /** @overload */
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* f, const TangentGroup<T>& group, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.dq = group.dq;
        arguments.df = group.df;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product_jvp_group<
            detail::DynamicsProduct::centroidal_map_transpose_matvec_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* f, const TangentGroup<T>& group, T* y, T* dy)
    {
        centroidal_map_transpose_matvec_jvp(model.view(), workspace, jvp, q, f, group, y, dy);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_time_variation_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const TangentGroup<T>& group,
        T* dh, T* ddh)
    {
        detail::require_coordinate_arrays(model, v, a);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.a = a;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.da = group.da;
        arguments.h = dh;
        arguments.dh = ddh;
        detail::run_dynamics_product_jvp_group<
            detail::DynamicsProduct::centroidal_momentum_time_variation_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_time_variation_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const TangentGroup<T>& group,
        T* dh, T* ddh)
    {
        centroidal_momentum_time_variation_jvp(
            model.view(), workspace, jvp, q, v, a, group, dh, ddh);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const ModelView<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x,
        const TangentGroup<T>& group, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.dx = group.dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product_jvp_group<
            detail::DynamicsProduct::centroidal_map_rate_matvec_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const TangentGroup<T>& group,
        T* h, T* dh)
    {
        centroidal_map_time_variation_matvec_jvp(
            model.view(), workspace, jvp, q, v, x, group, h, dh);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const ModelView<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* f,
        const TangentGroup<T>& group, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.f = f;
        arguments.dq = group.dq;
        arguments.dv = group.dv;
        arguments.df = group.df;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product_jvp_group<
            detail::DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp>(
            model, workspace, jvp, q, arguments, group.count);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const T* q, const T* v, const T* f,
        const TangentGroup<T>& group, T* y, T* dy)
    {
        centroidal_map_time_variation_transpose_matvec_jvp(
            model.view(), workspace, jvp, q, v, f, group, y, dy);
    }

    // clang-format off
    /**
     * @brief @f$\dot A_G(q,v)@f$ and its tangent @f$\partial_q\dot A_G[dq]+\dot A_G(q,dv)@f$,
     * each `array[column * 6 + entry]`.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param dq Tangent of `q`, length `nv`.
     * @param dv Tangent of `v`, length `nv`.
     * @param map_rate Output, or null.
     * @param dmap_rate Output tangent of `map_rate`, same layout.
     * @complexity One forward and one backward pass, as `coriolis_matrix_jvp`.
     * @see centroidal_map_time_variation_matvec_jvp
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv,
        T* map_rate, T* dmap_rate)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(dmap_rate, static_cast<std::size_t>(model.nv) * 6,
            "centroidal map time variation tangent output");
#endif
        detail::require_coordinate_arrays(model, v, dq, dv);
        detail::dense_jvp_run<T>(
            model, workspace, derivatives, q, v, dq, dv, nullptr, nullptr, map_rate, dmap_rate);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_jvp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv,
        T* map_rate, T* dmap_rate)
    {
        centroidal_map_time_variation_jvp(
            model.view(), workspace, derivatives, q, v, dq, dv, map_rate, dmap_rate);
    }

    // clang-format off
    /**
     * @brief @f$A_G(q)@f$ and the inertia @f$I_G(q)@f$ at the center of mass, with their tangents
     * along `dq`: @f$\dot A_G(q,dq)@f$ and @f$\dot I_G(q,dq)@f$.
     *
     * The map and its tangent are `array[column * 6 + entry]`, the inertias `array[row * 6 +
     * column]` as `centroidal_map`'s; any output may be null. Only the angular block of @f$I_G@f$
     * moves, so the tangent is zero elsewhere.
     * @complexity One forward and one backward pass, as `centroidal_map_time_variation`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, T* map, T* map_tangent, T* inertia, T* inertia_tangent)
    {
        detail::require_coordinate_arrays(model, dq);
        detail::centroidal_map_run(
            model, workspace, q, dq, map, map_tangent, inertia, inertia_tangent);
    }

    /** @overload */
    template <class T>
    void centroidal_map_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        T* map, T* map_tangent, T* inertia, T* inertia_tangent)
    {
        centroidal_map_jvp(
            model.view(), workspace, q, dq, map, map_tangent, inertia, inertia_tangent);
    }

} // namespace articulus
