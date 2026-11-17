#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief Packed CPU SIMD Coriolis matrix and its matrix-free products.
 *
 * Same quantities and conventions as the scalar `algorithm/coriolis.hpp`, one robot per lane. Every
 * array is robot-major, each robot's values in the scalar order: coordinate arrays
 * `array[robot * nv + coordinate]`, 6-vectors `array[robot * 6 + entry]` and `6 x nv` matrices
 * `array[(robot * nv + column) * 6 + entry]`. Per-robot parameters are honored.
 * The dense matrix is `C[(robot * nv + row) * nv + column]`.
 *
 * The tangents are in `coriolis_jvp.hpp` and the cotangents in `coriolis_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/coriolis.hpp>
#include <articulus/algorithm/simd/detail/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

#include <vector>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void coriolis_matrix_plain(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
        {
            workspace.invalidate_body_state();
            auto& storage = workspace.derivative_storage();
            using P = Pack<T, Width>;
            const int nv = model.nv();
            const std::array<TileOutput<T>, 1> outputs {
                { { C,
                    static_cast<std::size_t>(nv) * nv, TileStart::overwrite } }
            };
            for_each_block_tile<false>(model, workspace, q, outputs,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block,
                    const OutputTile<T, 1>& tile) {
                    const T* pack_v = block.input(v, nv);
                    DynamicsPassContext<T, Width> context { model, workspace, pack_v, nullptr,
                        packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    tile.attach(context);
                    context.storage = &storage;
                    const std::size_t count = static_cast<std::size_t>(nv) * nv;
                    std::fill(context.dtau_dq_block(), context.dtau_dq_block() + count, P { });
                    articulus::detail::algorithm_core::coriolis_matrix(context);
                    context.write_matrix(tile.output(0), context.dtau_dq_block());
                });
        }

        // G^T C_tree G, at the expanded state.
        template <class T, int Width>
        void coriolis_matrix_coordinate_major(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
        {
            if (!workspace.has_mimic()) {
                coriolis_matrix_plain(model, workspace, q, v, C);
                return;
            }
            auto& tree = workspace.tree_state();
            mimic_expand_positions(model, workspace, q, tree.q.data());
            mimic_expand_rates(model, workspace, v, tree.v.data());
            coriolis_matrix_plain(workspace.tree_model(),
                workspace.tree_workspace(), tree.q.data(), tree.v.data(), tree.dense_a.data());
            mimic_project_matrix(model, workspace, tree.dense_a.data(), C);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The dense Coriolis matrix of every robot, `C[(robot * nv + row) * nv + column]`.
     * The first call allocates the derivative scratch, as `rnea_derivatives` does.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
    {
        detail::require_coordinate_arrays(model, workspace, v);
        detail::coriolis_matrix_coordinate_major(model, workspace, q, v, C);
    }

    // Batch and BatchView overload: q and v come from the batch.
    template <class T, class BatchType>
    void coriolis_matrix(const Model<T>& model, BatchType& batch, T* C)
    {
        coriolis_matrix(model, batch.workspace(), batch.q_data(), batch.v_data(), C);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=C(q,v)x@f$ without forming @f$C@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matvec(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* x, T* y)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=C(q,v)^{\mathsf T}x@f$ without forming @f$C@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_transpose_matvec(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, T* y)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec>(
            model, workspace, q, arguments);
    }


} // namespace articulus::simd
