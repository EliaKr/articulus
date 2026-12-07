#pragma once

// clang-format off
/**
 * @file centroidal.hpp
 * @brief Packed CPU SIMD centroidal dynamics, the centroidal map and their products.
 *
 * Same quantities and conventions as the scalar `algorithm/centroidal.hpp`, one robot per lane. Every
 * array is robot-major, each robot's values in the scalar order: coordinate arrays
 * `array[robot * nv + coordinate]`, 6-vectors `array[robot * 6 + entry]` and `6 x nv` matrices
 * `array[(robot * nv + column) * 6 + entry]`. Per-robot parameters are honored.
 *
 * The tangents are in `centroidal_jvp.hpp`, the cotangents in `centroidal_vjp.hpp` and the dense derivatives in `centroidal_derivatives.hpp`.
 */
// clang-format on

#include <articulus/algorithm/simd/detail/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void centroidal_map_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T* map, T* map_rate, T* inertia, T* inertia_rate)
        {
            const int nv = model.nv();
            const std::size_t map_entries = static_cast<std::size_t>(nv) * 6;
            const std::array<TileOutput<T>, 4> outputs { { { map, map_entries, TileStart::zero },
                { map_rate, map_entries, TileStart::zero }, { inertia, 36, TileStart::overwrite },
                { inertia_rate, 36, TileStart::overwrite } } };
            for_each_block_tile<HasMimic>(model, workspace, q, outputs,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block,
                    const OutputTile<T, 4>& tile) {
                    const T* pack_v = block.input(v, nv);
                    TiledDynamicsPassContext<T, Width, HasMimic> context { model, workspace,
                        nullptr, nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    tile.attach(context);
                    articulus::detail::algorithm_core::centroidal_map_columns(context, pack_v,
                        tile.output(0), tile.output(1), tile.output(2), tile.output(3));
                });
        }

        template <class T, int Width>
        void centroidal_map_run(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T* map, T* map_rate, T* inertia, T* inertia_rate = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                centroidal_map_pass<true>(
                    model, workspace, q, v, map, map_rate, inertia, inertia_rate);
            } else {
                centroidal_map_pass<false>(
                    model, workspace, q, v, map, map_rate, inertia, inertia_rate);
            }
        }

        template <bool HasMimic, class T, int Width>
        void centroidal_map_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* map, T* map_tangent, T* inertia, T* inertia_tangent,
            int count)
        {
            const int nv = model.nv();
            const std::size_t map_entries = static_cast<std::size_t>(nv) * 6;
            const std::array<TileOutput<T>, 2> outputs { { { map, map_entries, TileStart::zero },
                { inertia, 36, TileStart::overwrite } } };
            for_each_block_tile<HasMimic>(model, workspace, q, outputs,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block,
                    const OutputTile<T, 2>& tile) {
                    TiledDynamicsPassContext<T, Width, HasMimic> context { model, workspace,
                        nullptr, nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    tile.attach(context);
                    if (map != nullptr || inertia != nullptr) {
                        articulus::detail::algorithm_core::centroidal_map_columns(context,
                            static_cast<const T*>(nullptr), tile.output(0),
                            static_cast<T*>(nullptr), tile.output(1), static_cast<T*>(nullptr));
                    }
                    if (map_tangent == nullptr && inertia_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    std::vector<T> pack_dmap(map_tangent != nullptr ? map_entries * Width : 0);
                    std::vector<T> pack_dinertia(inertia_tangent != nullptr ? 36 * Width : 0);
                    for (int j = 0; j < count; ++j) {
                        block.gather_group(dq, nv, count, j, pack_dq);
                        if (map_tangent != nullptr) {
                            std::fill(pack_dmap.begin(), pack_dmap.end(), T(0));
                        }
                        articulus::detail::algorithm_core::centroidal_map_columns(context, pack_dq,
                            static_cast<T*>(nullptr),
                            map_tangent != nullptr ? pack_dmap.data() : nullptr,
                            static_cast<T*>(nullptr),
                            inertia_tangent != nullptr ? pack_dinertia.data() : nullptr);
                        if (map_tangent != nullptr) {
                            block.scatter_group(pack_dmap.data(), map_tangent,
                                static_cast<int>(map_entries), count, j);
                        }
                        if (inertia_tangent != nullptr) {
                            block.scatter_group(
                                pack_dinertia.data(), inertia_tangent, 36, count, j);
                        }
                    }
                });
        }

        template <class T, int Width>
        void centroidal_map_jvp_group_run(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* map, T* map_tangent, T* inertia, T* inertia_tangent,
            int count)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                centroidal_map_jvp_group_pass<true>(
                    model, workspace, q, dq, map, map_tangent, inertia, inertia_tangent, count);
            } else {
                centroidal_map_jvp_group_pass<false>(
                    model, workspace, q, dq, map, map_tangent, inertia, inertia_tangent, count);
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
     * @brief @f$A_G@f$ of every robot, `map[(robot * nv + column) * 6 + entry]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* map)
    {
        detail::centroidal_map_run(model, workspace, q, static_cast<const T*>(nullptr), map,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr));
    }

    // clang-format off
    /**
     * @brief @f$A_G@f$, the composite inertia `inertia[(robot * 6 + row) * 6 + column]` and the
     * momentum `momentum[robot * 6 + entry]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_map(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T* map, T* inertia, T* momentum)
    {
        detail::centroidal_map_run(model, workspace, q, static_cast<const T*>(nullptr), map,
            static_cast<T*>(nullptr), inertia);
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
        detail::centroidal_map_run(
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
        detail::centroidal_map_run(model, workspace, q, v, map, map_rate, inertia);
        centroidal_momentum(model, workspace, q, v, momentum);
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

    // `inertia[robot * 36 + row * 6 + column]`, with `map` and `map_rate` optional.
    template <class T, int Width>
    void centroidal_map_time_variation(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, T* map, T* map_rate, T* inertia)
    {
        detail::centroidal_map_run(model, workspace, q, v, map, map_rate, inertia);
    }

} // namespace articulus::simd
