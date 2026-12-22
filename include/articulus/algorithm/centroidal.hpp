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
 *
 * The tangents are in `centroidal_jvp.hpp`, the cotangents in `centroidal_vjp.hpp` and the dense derivatives in `centroidal_derivatives.hpp`.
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
            const T* v, T* map, T* map_rate, T* inertia, T* inertia_rate = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_positive_total_mass(model);
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            if (v != nullptr) {
                require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            }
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
                algorithm_core::centroidal_map_columns(
                    context, v, map, map_rate, inertia, inertia_rate);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T>
        void centroidal_momentum_from_map(
            const ModelView<T>& model, const T* map, const T* v, T* momentum)
        {
            if (momentum == nullptr) {
                return;
            }
            for (int entry = 0; entry < 6; ++entry) {
                T sum = T(0);
                for (int column = 0; column < model.nv; ++column) {
                    sum += map[static_cast<std::size_t>(column) * 6 + entry] * v[column];
                }
                momentum[entry] = sum;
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(f, 6, "f input");
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        centroidal_map_transpose_matvec(model.view(), workspace, q, f, y);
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        centroidal_momentum_time_variation(model.view(), workspace, q, v, a, h, dh);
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(f, 6, "f input");
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        centroidal_map_time_variation_transpose_matvec(model.view(), workspace, q, v, f, y);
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        centroidal_map(model.view(), workspace, q, map);
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$ with the composite inertia and the momentum.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param map Output @f$A_G@f$, `map[column * 6 + entry]`.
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        detail::centroidal_map_run(model, workspace, q, static_cast<const T*>(nullptr), map,
            static_cast<T*>(nullptr), inertia);
        detail::centroidal_momentum_from_map(model, map, v, momentum);
    }

    /** @overload */
    template <class T>
    void centroidal_map(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        T* map, T* inertia, T* momentum)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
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
        detail::centroidal_momentum_from_map(model, map, v, momentum);
    }

    /** @overload */
    template <class T>
    void centroidal_map_time_variation(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, T* map, T* map_rate, T* inertia, T* momentum)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        centroidal_map_time_variation(
            model.view(), workspace, q, v, map, map_rate, inertia, momentum);
    }

} // namespace articulus
