#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief Packed CPU SIMD Coriolis matrix and its matrix-free products.
 *
 * Same quantities and conventions as the scalar `algorithm/coriolis.hpp`, one robot per lane. Coordinate
 * arrays are `array[coordinate * batch + robot]`, 6-vectors `array[entry * batch + robot]` and
 * `6 x nv` matrices `array[(column * 6 + entry) * batch + robot]`; in `simd::robot_major`,
 * `array[robot * nv + coordinate]`, `array[robot * 6 + entry]` and
 * `array[robot * nv * 6 + column * 6 + entry]`. Per-robot parameters are honored.
 * The dense matrix is `C[(row * nv + column) * batch + robot]`, or in `simd::robot_major`,
 * `C[robot * nv * nv + row * nv + column]`.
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

        template <ArrayLayout Layout, class T, int Width>
        void coriolis_matrix_plain(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
        {
            workspace.invalidate_body_state();
            auto& storage = workspace.derivative_storage();
            using P = Pack<T, Width>;
            const int nv = model.nv();
            const int batch = workspace.batch_size();
            for_each_block_pack<false, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    DynamicsPassContext<T, Width> context { model, workspace, pack_v, nullptr,
                        packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.storage = &storage;
                    const std::size_t count = static_cast<std::size_t>(nv) * nv;
                    std::fill(context.dtau_dq_block(), context.dtau_dq_block() + count, P { });
                    articulus::detail::algorithm_core::coriolis_matrix(context);
                    if constexpr (Layout == ArrayLayout::robot_major) {
                        const int base = packed_robot * Width;
                        for (std::size_t entry = 0; entry < count; ++entry) {
                            const P value = context.dtau_dq_block()[entry];
                            for (int lane = 0; lane < Width && base + lane < batch; ++lane) {
                                C[static_cast<std::size_t>(base + lane) * count + entry]
                                    = value.lane(lane);
                            }
                        }
                    } else {
                        context.write_matrix(C, context.dtau_dq_block());
                    }
                });
        }

        // G^T C_tree G, at the expanded state.
        template <class T, int Width>
        void coriolis_matrix_coordinate_major(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
        {
            if (!workspace.has_mimic()) {
                coriolis_matrix_plain<ArrayLayout::coordinate_major>(model, workspace, q, v, C);
                return;
            }
            auto& tree = workspace.tree_state();
            mimic_expand_positions(model, workspace, q, tree.q.data());
            mimic_expand_rates(model, workspace, v, tree.v.data());
            coriolis_matrix_plain<ArrayLayout::coordinate_major>(workspace.tree_model(),
                workspace.tree_workspace(), tree.q.data(), tree.v.data(), tree.dense_a.data());
            mimic_project_matrix(model, workspace, tree.dense_a.data(), C);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The dense Coriolis matrix of every robot, `C[(row * nv + column) * batch + robot]`.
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
     * @brief Per robot, in the batch layouts: @f$y=Cx@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v,x)@f$; @f$\bar x=C^{\mathsf T}\bar y@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$y=C^{\mathsf T}x@f$ and the cotangents of @f$\bar y@f$: since @f$\bar y\cdot C^{\mathsf T}x=x\cdot C\bar y@f$ this is `coriolis_matvec_vjp` with the two swapped, and @f$\bar x=C\bar y@f$.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.y_bar = x;
        arguments.y = x_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, q, arguments);
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::coriolis_matrix_jvp`: @f$C@f$ (or null) and @f$dC@f$,
     * `[(row * nv + column) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* C, T* dC)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv);
        detail::dense_jvp_coordinate_major(model, workspace, q, v, dq, dv, C, dC,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr));
    }

    // clang-format off
    /**
     * @brief Per robot, see `articulus::coriolis_matrix_vjp`, with `C_bar[(row * nv + column) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void coriolis_matrix_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* C_bar, T* q_bar, T* v_bar)
    {
        detail::require_coordinate_arrays(model, workspace, v, q_bar);
        detail::dense_vjp_coordinate_major(model, workspace, q, v, C_bar,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), q_bar, v_bar);
    }

    namespace robot_major
    {

        // A mimic model's expansion runs in the coordinate-major layout, so that path copies its
        // inputs and its output once; the other paths do not.
        template <class T, int Width>
        void coriolis_matrix(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* C)
        {
            detail::require_coordinate_arrays(model, workspace, v);
            if (!workspace.has_mimic()) {
                detail::coriolis_matrix_plain<ArrayLayout::robot_major>(model, workspace, q, v, C);
                return;
            }
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            std::vector<T> packed_q(nq * batch), packed_v(nv * batch), packed_C(nv * nv * batch);
            for (std::size_t robot = 0; robot < batch; ++robot) {
                for (std::size_t i = 0; i < nq; ++i) {
                    packed_q[i * batch + robot] = q[robot * nq + i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    packed_v[i * batch + robot] = v[robot * nv + i];
                }
            }
            detail::coriolis_matrix_coordinate_major(
                model, workspace, packed_q.data(), packed_v.data(), packed_C.data());
            for (std::size_t robot = 0; robot < batch; ++robot) {
                for (std::size_t i = 0; i < nv * nv; ++i) {
                    C[robot * nv * nv + i] = packed_C[i * batch + robot];
                }
            }
        }

        template <class T, int Width>
        void coriolis_matvec(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* x, T* y)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, y);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.y = y;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_transpose_matvec(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* x, T* y)
        {
            detail::require_coordinate_arrays(model, workspace, v, x, y);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.y = y;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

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
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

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
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec_jvp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
        {
            detail::require_coordinate_arrays(
                model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = x;
            arguments.y_bar = y_bar;
            arguments.y = y;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = x_bar;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
        {
            detail::require_coordinate_arrays(
                model, workspace, v, x, y_bar, y, q_bar, v_bar, x_bar);
            detail::DynamicsProductArguments<T> arguments;
            arguments.v = v;
            arguments.x = y_bar;
            arguments.y_bar = x;
            arguments.y = x_bar;
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.x_bar = y;
            detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp,
                ArrayLayout::robot_major>(model, workspace, q, arguments);
        }

        template <class T, int Width>
        void coriolis_matrix_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* dq, const T* dv, T* C, T* dC)
        {
            detail::require_coordinate_arrays(model, workspace, v, dq, dv);
            detail::dense_jvp_robot_major(model, workspace, q, v, dq, dv, C, dC,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr));
        }

        template <class T, int Width>
        void coriolis_matrix_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* C_bar, T* q_bar, T* v_bar)
        {
            detail::require_coordinate_arrays(model, workspace, v, q_bar);
            detail::dense_vjp_robot_major(model, workspace, q, v, C_bar,
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), q_bar, v_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
