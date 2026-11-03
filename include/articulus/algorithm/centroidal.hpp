#pragma once

// clang-format off
/**
 * @file centroidal.hpp
 * @brief Centroidal momentum, its time variation, the centroidal map and their products.
 *
 * @details
 * Everything is at the center of mass in world axes, **angular first**: a momentum is `h[0..3]` =
 * angular, `h[3..6]` = linear. The universe (body 0) never contributes mass, and the
 * time variation is the plain derivative with no gravity: its linear part is
 * @f$m\,\ddot p_{\mathrm{com}}@f$.
 *
 * @f$A_G(q)x@f$ is the momentum of the velocity @f$x@f$, and
 * @f$\dot A_G(q,w)x=\partial_q(A_G(q)x)[w]@f$. Matrices are `array[column * 6 + entry]`. Products
 * and their derivatives are one or two tree passes, with no second-order tensor; the derivatives in
 * @f$q@f$ use the same right trivialization as `rnea_jvp`.
 *
 * @guide{implementation,Section "Centroidal dynamics"}
 */
// clang-format on

#include <articulus/algorithm/detail/dense_derivatives.hpp>
#include <articulus/algorithm/detail/dynamics_products.hpp>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void centroidal_map_run(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* v, T* map, T* map_rate, T* inertia)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            const std::size_t entries = static_cast<std::size_t>(model.nv) * 6;
            if (map != nullptr) {
                std::fill(map, map + entries, T(0));
            }
            if (map_rate != nullptr) {
                std::fill(map_rate, map_rate + entries, T(0));
            }
            const auto run = [&](auto mimic) {
                auto context = dynamics_product_context<decltype(mimic)::value>(
                    model, workspace, nullptr, nullptr, nullptr);
                algorithm_core::centroidal_map_columns(context, v, map, map_rate, inertia);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The centroidal momentum @f$h=A_G(q)v@f$, 6 values, angular first.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h)
    {
        detail::require_coordinate_arrays(model, v);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.h = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h)
    {
        centroidal_momentum(model.view(), workspace, q, v, h);
    }

    // clang-format off
    /**
     * @brief @f$h=A_G(q)x@f$ without forming @f$A_G@f$: the momentum of @f$x@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* x, T* h)
    {
        detail::require_coordinate_arrays(model, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.h = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_matvec(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* x, T* h)
    {
        centroidal_map_matvec(model.view(), workspace, q, x, h);
    }

    // clang-format off
    /**
     * @brief @f$y=A_G(q)^{\mathsf T}f@f$ for a 6-value @f$f@f$, without forming @f$A_G@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* f, T* y)
    {
        detail::require_coordinate_arrays(model, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_transpose_matvec>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_transpose_matvec(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* f, T* y)
    {
        centroidal_map_transpose_matvec(model.view(), workspace, q, f, y);
    }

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
     * @brief The momentum @f$h@f$ and its time variation @f$\dot h=A_Ga+\dot A_Gv@f$, 6 values each, with no gravity.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, v, a);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.a = a;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_time_variation>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_momentum_time_variation(const Model<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, T* h, T* dh)
    {
        centroidal_momentum_time_variation(model.view(), workspace, q, v, a, h, dh);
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
     * @brief @f$h=\dot A_G(q,v)x@f$ without forming @f$\dot A_G@f$: the tangent in @f$q@f$ of the momentum of @f$x@f$ along @f$v@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, T* h)
    {
        detail::require_coordinate_arrays(model, v, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.dq = v;
        arguments.dh = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_matvec(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, T* h)
    {
        centroidal_map_time_variation_matvec(model.view(), workspace, jvp, q, v, x, h);
    }

    // clang-format off
    /**
     * @brief @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ without forming @f$\dot A_G@f$.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec(const ModelView<T>& model,
        Workspace<T>& workspace, const T* q, const T* v, const T* f, T* y)
    {
        detail::require_coordinate_arrays(model, v, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.f = f;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_transpose_matvec>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation_transpose_matvec(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* f, T* y)
    {
        centroidal_map_time_variation_transpose_matvec(model.view(), workspace, q, v, f, y);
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
     * @brief The centroidal map @f$A_G(q)@f$, @f$6\times n_v@f$, `map[column * 6 + entry]`.
     * @complexity @f$O(N_b)@f$ 6x6 operations plus one product per column.
     */
    // clang-format on
    template <class T>
    void centroidal_map(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* map)
    {
        detail::require_coordinate_arrays(model, map);
        detail::centroidal_map_run(model, workspace, q, static_cast<const T*>(nullptr), map,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr));
    }

    /** @overload */
    template <class T>
    void centroidal_map(const Model<T>& model, Workspace<T>& workspace, const T* q, T* map)
    {
        centroidal_map(model.view(), workspace, q, map);
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$ with the composite inertia and the momentum.
     * @param inertia Output, the @f$6\times6@f$ inertia at the center of mass in world axes,
     * `inertia[row * 6 + column]`, angular first: `diag(I_G, m 1)`.
     * @param momentum Output, @f$h=A_Gv@f$, 6 values.
     */
    // clang-format on
    template <class T>
    void centroidal_map(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        T* map, T* inertia, T* momentum)
    {
        detail::require_coordinate_arrays(model, v, map);
        detail::centroidal_map_run(model, workspace, q, static_cast<const T*>(nullptr), map,
            static_cast<T*>(nullptr), inertia);
        centroidal_momentum(model, workspace, q, v, momentum);
    }

    /** @overload */
    template <class T>
    void centroidal_map(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        T* map, T* inertia, T* momentum)
    {
        centroidal_map(model.view(), workspace, q, v, map, inertia, momentum);
    }

    // clang-format off
    /**
     * @brief @f$\dot A_G(q,v)@f$, with @f$\dot h=A_Ga+\dot A_Gv@f$, `map_rate[column * 6 + entry]`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* map_rate)
    {
        detail::require_coordinate_arrays(model, v, map_rate);
        detail::centroidal_map_run(
            model, workspace, q, v, static_cast<T*>(nullptr), map_rate, static_cast<T*>(nullptr));
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* map_rate)
    {
        centroidal_map_time_variation(model.view(), workspace, q, v, map_rate);
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$, @f$\dot A_G@f$, the composite inertia and the momentum.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, T* map, T* map_rate, T* inertia, T* momentum)
    {
        detail::require_coordinate_arrays(model, v, map, map_rate);
        detail::centroidal_map_run(model, workspace, q, v, map, map_rate, inertia);
        centroidal_momentum(model, workspace, q, v, momentum);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, T* map, T* map_rate, T* inertia, T* momentum)
    {
        centroidal_map_time_variation(
            model.view(), workspace, q, v, map, map_rate, inertia, momentum);
    }

    // clang-format off
    /**
     * @brief The gradient @f$\bar q@f$ of @f$\bar A\cdot A_G(q)@f$, for a cotangent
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
     * @brief @f$\dot A_G(q,v)@f$ and its tangent @f$\partial_q\dot A_G[dq]+\dot A_G(q,dv)@f$,
     * each `array[column * 6 + entry]`.
     * @param map_rate Output, or null.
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
     * @brief The gradients of @f$\bar D\cdot\dot A_G(q,v)@f$, for a cotangent
     * `map_rate_bar[column * 6 + entry]`: @f$\bar q@f$ and @f$\bar v@f$, overwritten.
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

    // clang-format off
    /**
     * @brief The dense derivatives of the centroidal dynamics, each `array[column * 6 + entry]`:
     * @f$\partial h/\partial q@f$, and @f$\partial\dot h@f$ in @f$q@f$, @f$v@f$ and @f$a@f$ (the last is
     * @f$A_G@f$).
     * @complexity One forward and one backward pass.
     */
    // clang-format on
    template <class T>
    void centroidal_dynamics_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::require_coordinate_arrays(model, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            auto context = detail::dynamics_product_context<decltype(mimic)::value>(
                model, workspace, nullptr, nullptr, nullptr);
            detail::algorithm_core::centroidal_dynamics_derivatives(
                context, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @overload */
    template <class T>
    void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
        centroidal_dynamics_derivatives(
            model.view(), workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
    }

} // namespace articulus
