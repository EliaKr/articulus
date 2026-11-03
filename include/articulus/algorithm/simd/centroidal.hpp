#pragma once

// clang-format off
/**
 * @file centroidal.hpp
 * @brief Packed CPU SIMD centroidal dynamics, the centroidal map and their products.
 *
 * Same quantities and conventions as the scalar `algorithm/centroidal.hpp`, one robot per lane. Coordinate
 * arrays are `array[coordinate * batch + robot]`, 6-vectors `array[entry * batch + robot]` and
 * `6 x nv` matrices `array[(column * 6 + entry) * batch + robot]`; in `simd::robot_major`,
 * `array[robot * nv + coordinate]`, `array[robot * 6 + entry]` and
 * `array[robot * nv * 6 + column * 6 + entry]`. Per-robot parameters are honored.
 */
// clang-format on

#include <articulus/algorithm/simd/detail/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void centroidal_map_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T* map, T* map_rate, T* inertia)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? 1 : 0;
                    articulus::detail::algorithm_core::centroidal_map_columns(
                        context, pack_v, map, map_rate, inertia);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        void centroidal_map_run(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T* map, T* map_rate, T* inertia)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(model.nv()) * 6 * workspace.batch_size();
            if (map != nullptr) {
                std::fill_n(map, entries, T(0));
            }
            if (map_rate != nullptr) {
                std::fill_n(map_rate, entries, T(0));
            }
            if (model.num_mimic_joints() > 0) {
                centroidal_map_pass<true, Layout>(model, workspace, q, v, map, map_rate, inertia);
            } else {
                centroidal_map_pass<false, Layout>(model, workspace, q, v, map, map_rate, inertia);
            }
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void centroidal_derivatives_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? 1 : 0;
                    articulus::detail::algorithm_core::centroidal_dynamics_derivatives(
                        context, pack_v, pack_a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        void centroidal_derivatives_run(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            require_coordinate_arrays(model, workspace, v, a);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                centroidal_derivatives_pass<true, Layout>(
                    model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
            } else {
                centroidal_derivatives_pass<false, Layout>(
                    model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: The centroidal momentum @f$h=A_G(q)v@f$, 6 values, angular first.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.h = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_G(q)x@f$ without forming @f$A_G@f$: the momentum of @f$x@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_matvec(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.h = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=A_G(q)^{\mathsf T}f@f$ for a 6-value @f$f@f$, without forming @f$A_G@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_transpose_matvec(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* f, T* y)
    {
        detail::require_coordinate_arrays(model, workspace, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_transpose_matvec>(
            model, workspace, q, arguments);
    }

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
     * @brief Per robot, in the batch layouts: @f$h=A_Gv@f$ and the cotangents of @f$\bar h@f$ (6 values): @f$\bar q@f$, and @f$\bar v=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = v_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=A_Gx@f$ and the cotangents of @f$\bar h@f$: @f$\bar q@f$, and @f$\bar x=A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, x, q_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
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
     * @brief Per robot, in the batch layouts: @f$y=A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: @f$\bar q@f$, and @f$\bar f=A_G\bar y@f$ (6 values). This is `centroidal_map_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* y_bar, const T* f, T* y, T* q_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, workspace, y_bar, y, q_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: The momentum @f$h@f$ and its time variation @f$\dot h=A_Ga+\dot A_Gv@f$, 6 values each, with no gravity.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_time_variation(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, a);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.a = a;
        arguments.h = h;
        arguments.dh = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_time_variation>(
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
     * @brief Per robot, in the batch layouts: @f$\dot h@f$ and the cotangents of @f$\bar{\dot h}@f$ (6 values) in @f$(q,v,a)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_momentum_time_variation_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dh_bar,
        T* q_bar, T* v_bar, T* a_bar, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, a, q_bar, v_bar, a_bar);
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
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h=\dot A_G(q,v)x@f$ without forming @f$\dot A_G@f$: the tangent in @f$q@f$ of the momentum of @f$x@f$ along @f$v@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_matvec(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, x);
        detail::DynamicsProductArguments<T> arguments;
        arguments.x = x;
        arguments.dq = v;
        arguments.dh = h;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ without forming @f$\dot A_G@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_transpose_matvec(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* f, T* y)
    {
        detail::require_coordinate_arrays(model, workspace, v, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.f = f;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_transpose_matvec>(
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
     * @brief Per robot, in the batch layouts: @f$h=\dot A_G(q,v)x@f$ and the cotangents of @f$\bar h@f$ (6 values) in @f$(q,v,x)@f$; @f$\bar x=\dot A_G^{\mathsf T}\bar h@f$.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* h_bar,
        T* q_bar, T* v_bar, T* x_bar, T* h)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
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
     * @brief Per robot, in the batch layouts: @f$y=\dot A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: `centroidal_map_time_variation_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped, and @f$\bar f=\dot A_G\bar y@f$ (6 values).
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const T* q, const T* v, const T* y_bar, const T* f, T* y,
        T* q_bar, T* v_bar, T* f_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$ of every robot, `map[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* map)
    {
        detail::centroidal_map_run<ArrayLayout::coordinate_major>(model, workspace, q,
            static_cast<const T*>(nullptr), map, static_cast<T*>(nullptr),
            static_cast<T*>(nullptr));
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$, the composite inertia `inertia[(row * 6 + column) * batch + robot]` and the
     * momentum `momentum[entry * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T* map, T* inertia, T* momentum)
    {
        detail::centroidal_map_run<ArrayLayout::coordinate_major>(model, workspace, q,
            static_cast<const T*>(nullptr), map, static_cast<T*>(nullptr), inertia);
        centroidal_momentum(model, workspace, q, v, momentum);
    }

    // clang-format off
    /**
     * @brief @f$\dot A_G(q,v)@f$ of every robot, in the layout of `centroidal_map`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* map_rate)
    {
        detail::centroidal_map_run<ArrayLayout::coordinate_major>(
            model, workspace, q, v, static_cast<T*>(nullptr), map_rate, static_cast<T*>(nullptr));
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$, @f$\dot A_G@f$, the composite inertia and the momentum.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, T* map, T* map_rate, T* inertia, T* momentum)
    {
        detail::centroidal_map_run<ArrayLayout::coordinate_major>(
            model, workspace, q, v, map, map_rate, inertia);
        centroidal_momentum(model, workspace, q, v, momentum);
    }

    // clang-format off
    /**
     * @brief See `articulus::centroidal_dynamics_derivatives`, each
     * `array[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
        detail::centroidal_derivatives_run<ArrayLayout::coordinate_major>(
            model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
    }

    // Batch and BatchView overloads: the state comes from the batch.
    template <class T, class BatchType>
    void centroidal_momentum(const Model<T>& model, BatchType& batch, T* h)
    {
        centroidal_momentum(model, batch.workspace(), batch.q_data(), batch.v_data(), h);
    }

    template <class T, class BatchType>
    void centroidal_momentum_time_variation(const Model<T>& model, BatchType& batch, T* h, T* dh)
    {
        centroidal_momentum_time_variation(
            model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(), h, dh);
    }

    template <class T, class BatchType>
    void centroidal_map(const Model<T>& model, BatchType& batch, T* map)
    {
        centroidal_map(model, batch.workspace(), batch.q_data(), map);
    }

    template <class T, class BatchType>
    void centroidal_map_time_variation(const Model<T>& model, BatchType& batch, T* map_rate)
    {
        centroidal_map_time_variation(
            model, batch.workspace(), batch.q_data(), batch.v_data(), map_rate);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::centroidal_map_vjp`, with `map_bar[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* map_bar, T* q_bar)
    {
        detail::require_coordinate_arrays(model, workspace, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
            static_cast<T*>(nullptr));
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
     * @brief Per robot, see `articulus::centroidal_map_time_variation_vjp`, with `map_rate_bar[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map_time_variation_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* map_rate_bar, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, v, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), map_rate_bar, q_bar, v_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void centroidal_momentum(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = v;
            arguments.h = h;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_matvec(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, x);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = x;
            arguments.h = h;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_transpose_matvec(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* f, T* y)
        {
            detail::require_coordinate_arrays(model, workspace, y);
            detail::DynamicsProductArguments<T> arguments;
            arguments.f = f;
            arguments.y = y;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_transpose_matvec,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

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
        void centroidal_momentum_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* h_bar, T* q_bar, T* v_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = v;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.x_bar = v_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* x, const T* h_bar, T* q_bar, T* x_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, x, q_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = x;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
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
        void centroidal_map_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* y_bar, const T* f, T* y, T* q_bar,
            T* f_bar)
        {
            detail::require_coordinate_arrays(model, workspace, y_bar, y, q_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = y_bar;
            arguments.f = f;
            arguments.h = f_bar;
            arguments.q_bar = q_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_momentum_time_variation(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, T* h, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, v, a);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.a = a;
            arguments.h = h;
            arguments.dh = dh;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_momentum_time_variation,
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
        void centroidal_momentum_time_variation_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dh_bar,
            T* q_bar, T* v_bar, T* a_bar, T* dh)
        {
            detail::require_coordinate_arrays(model, workspace, v, a, q_bar, v_bar, a_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.a = a;
            arguments.f = dh_bar;
            arguments.h = dh;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = a_bar;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_momentum_time_variation_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_matvec(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, x);
            detail::DynamicsProductArguments<T> arguments;
            arguments.x = x;
            arguments.dq = v;
            arguments.dh = h;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_momentum_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map_time_variation_transpose_matvec(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* f, T* y)
        {
            detail::require_coordinate_arrays(model, workspace, v, y);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.f = f;
            arguments.y = y;
            detail::run_dynamics_product<
                detail::DynamicsProduct::centroidal_map_rate_transpose_matvec,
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
        void centroidal_map_time_variation_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* x, const T* h_bar,
            T* q_bar, T* v_bar, T* x_bar, T* h)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.f = h_bar;
            arguments.h = h;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp,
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
        void centroidal_map_time_variation_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* y_bar, const T* f,
            T* y, T* q_bar, T* v_bar, T* f_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, y_bar, y, q_bar, v_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = y_bar;
            arguments.f = f;
            arguments.h = f_bar;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::centroidal_map_rate_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void centroidal_map(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* map)
        {
            detail::centroidal_map_run<ArrayLayout::robot_major>(model, workspace, q,
                static_cast<const T*>(nullptr), map, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr));
        }

        template <class T, int Width>
        void centroidal_map_time_variation(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, T* map_rate)
        {
            detail::centroidal_map_run<ArrayLayout::robot_major>(model, workspace, q, v,
                static_cast<T*>(nullptr), map_rate, static_cast<T*>(nullptr));
        }

        // `inertia[robot * 36 + row * 6 + column]`, with `map` and `map_rate` optional.
        template <class T, int Width>
        void centroidal_map_time_variation(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, T* map, T* map_rate, T* inertia)
        {
            detail::centroidal_map_run<ArrayLayout::robot_major>(
                model, workspace, q, v, map, map_rate, inertia);
        }

        template <class T, int Width>
        void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            detail::centroidal_derivatives_run<ArrayLayout::robot_major>(
                model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        }

        template <class T, int Width>
        void centroidal_map_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* map_bar, T* q_bar)
        {
            detail::require_coordinate_arrays(model, workspace, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, static_cast<const T*>(nullptr),
                static_cast<const T*>(nullptr), map_bar, static_cast<const T*>(nullptr), q_bar,
                static_cast<T*>(nullptr));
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

        template <class T, int Width>
        void centroidal_map_time_variation_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* map_rate_bar, T* q_bar,
            T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, v, static_cast<const T*>(nullptr),
                static_cast<const T*>(nullptr), map_rate_bar, q_bar, v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
