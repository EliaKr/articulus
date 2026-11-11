#pragma once

#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace articulus::simd::detail
{

    // The SIMD backend of core/dense_derivatives.hpp on a model without mimic joints:
    // `run(context, v, dq, dv)` per pack, the matrix and frame arrays read and written in
    // `Layout` straight in the caller's arrays, q_bar and v_bar (either null) through the pack's
    // block.
    template <ArrayLayout Layout, class T, int Width, class Run>
    void dense_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* dq, const T* dv, T* q_bar, T* v_bar, Run&& run)
    {
        workspace.invalidate_body_state();
        auto& storage = workspace.derivative_storage();
        const int nv = model.nv();
        for_each_block_pack<false, Layout>(model, workspace, q,
            [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                const T* pack_v = block.input(v, nv);
                const T* pack_dq = block.input(dq, nv);
                const T* pack_dv = block.input(dv, nv);
                T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                DynamicsPassContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot, nullptr, nullptr };
                context.slot = worker;
                block.attach(context);
                context.storage = &storage;
                context.frame_major_count = Layout == ArrayLayout::robot_major ? nv : 0;
                context.q_bar_output = pack_q_bar;
                context.v_bar_output = pack_v_bar;
                run(context, pack_v, pack_dq, pack_dv);
                if (q_bar != nullptr) {
                    block.store(pack_q_bar, q_bar, nv);
                }
                if (v_bar != nullptr) {
                    block.store(pack_v_bar, v_bar, nv);
                }
            });
    }

    template <class T> void fill_zero(T* array, std::size_t size)
    {
        if (array != nullptr) {
            std::fill_n(array, size, T(0));
        }
    }

    // The JVP of C and dA_G in the coordinate-major layout; a mimic model runs on its tree layout
    // and projects.
    template <class T, int Width>
    void dense_jvp_coordinate_major(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const auto jvp = [](auto& outputs) {
            return [outputs](auto& context, const T* pack_v, const T* pack_dq, const T* pack_dv) {
                articulus::detail::algorithm_core::dense_jvp(context, pack_v, pack_dq, pack_dv,
                    outputs[0], outputs[1], outputs[2], outputs[3]);
            };
        };
        if (!workspace.has_mimic()) {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            T* outputs[4] = { C, dC, rate, drate };
            fill_zero(C, n * n * batch);
            fill_zero(dC, n * n * batch);
            fill_zero(rate, n * 6 * batch);
            fill_zero(drate, n * 6 * batch);
            dense_pass<ArrayLayout::coordinate_major, T, Width>(
                model, workspace, q, v, dq, dv, nullptr, nullptr, jvp(outputs));
            return;
        }
        auto& tree = workspace.tree_state();
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv());
        T* tree_dq = tree.dense_vectors.data();
        T* tree_dv = tree_dq + nt * batch;
        mimic_expand_positions(model, workspace, q, tree.q.data());
        mimic_expand_rates(model, workspace, v, tree.v.data());
        mimic_expand_rates(model, workspace, dq, tree_dq);
        mimic_expand_rates(model, workspace, dv, tree_dv);
        T* outputs[4] = { C != nullptr ? tree.dense_a.data() : nullptr,
            dC != nullptr ? tree.dense_b.data() : nullptr,
            rate != nullptr ? tree.dense_frames.data() : nullptr,
            drate != nullptr ? tree.dense_frames.data() + nt * 6 * batch : nullptr };
        fill_zero(outputs[0], nt * nt * batch);
        fill_zero(outputs[1], nt * nt * batch);
        fill_zero(outputs[2], nt * 6 * batch);
        fill_zero(outputs[3], nt * 6 * batch);
        dense_pass<ArrayLayout::coordinate_major, T, Width>(workspace.tree_model(),
            workspace.tree_workspace(), tree.q.data(), tree.v.data(), tree_dq, tree_dv, nullptr,
            nullptr, jvp(outputs));
        if (C != nullptr) {
            mimic_project_matrix(model, workspace, outputs[0], C);
        }
        if (dC != nullptr) {
            mimic_project_matrix(model, workspace, outputs[1], dC);
        }
        if (rate != nullptr) {
            mimic_project_entries(model, workspace, 6, outputs[2], rate);
        }
        if (drate != nullptr) {
            mimic_project_entries(model, workspace, 6, outputs[3], drate);
        }
    }

    // The VJP of C, A_G, dA_G and I_G in the coordinate-major layout; a mimic model lifts the
    // cotangents onto its tree layout (I_G's needs none) and projects the gradients.
    template <class T, int Width>
    void dense_vjp_coordinate_major(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* C_bar, const T* map_bar, const T* rate_bar, T* q_bar,
        T* v_bar, const T* inertia_bar = nullptr)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const auto vjp = [inertia_bar](const T* c_bar, const T* m_bar, const T* r_bar) {
            return [=](auto& context, const T* pack_v, const T*, const T*) {
                articulus::detail::algorithm_core::dense_vjp(
                    context, pack_v, c_bar, m_bar, r_bar, inertia_bar);
            };
        };
        if (!workspace.has_mimic()) {
            dense_pass<ArrayLayout::coordinate_major, T, Width>(model, workspace, q, v, nullptr,
                nullptr, q_bar, v_bar, vjp(C_bar, map_bar, rate_bar));
            return;
        }
        auto& tree = workspace.tree_state();
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv());
        mimic_expand_positions(model, workspace, q, tree.q.data());
        if (v != nullptr) {
            mimic_expand_rates(model, workspace, v, tree.v.data());
        }
        const T* lifted[3] = { nullptr, nullptr, nullptr };
        if (C_bar != nullptr) {
            mimic_lift(model, workspace, 0, true, C_bar, tree.dense_a.data());
            lifted[0] = tree.dense_a.data();
        }
        if (map_bar != nullptr) {
            mimic_lift(model, workspace, 6, false, map_bar, tree.dense_frames.data());
            lifted[1] = tree.dense_frames.data();
        }
        if (rate_bar != nullptr) {
            T* destination = tree.dense_frames.data() + nt * 6 * batch;
            mimic_lift(model, workspace, 6, false, rate_bar, destination);
            lifted[2] = destination;
        }
        T* tree_q_bar = q_bar != nullptr ? tree.dense_vectors.data() : nullptr;
        T* tree_v_bar = v_bar != nullptr ? tree.dense_vectors.data() + nt * batch : nullptr;
        dense_pass<ArrayLayout::coordinate_major, T, Width>(workspace.tree_model(),
            workspace.tree_workspace(), tree.q.data(), v != nullptr ? tree.v.data() : nullptr,
            nullptr, nullptr, tree_q_bar, tree_v_bar, vjp(lifted[0], lifted[1], lifted[2]));
        if (q_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_q_bar, q_bar);
        }
        if (v_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_v_bar, v_bar);
        }
    }

    // Robot-major arrays of `entries` values per robot, to and from the coordinate-major layout.
    template <class T>
    std::vector<T> to_coordinate_major(const T* source, std::size_t entries, std::size_t batch)
    {
        std::vector<T> result;
        if (source == nullptr) {
            return result;
        }
        result.resize(entries * batch);
        for (std::size_t robot = 0; robot < batch; ++robot) {
            for (std::size_t i = 0; i < entries; ++i) {
                result[i * batch + robot] = source[robot * entries + i];
            }
        }
        return result;
    }

    template <class T>
    void from_coordinate_major(
        const std::vector<T>& source, T* destination, std::size_t entries, std::size_t batch)
    {
        if (destination == nullptr) {
            return;
        }
        for (std::size_t robot = 0; robot < batch; ++robot) {
            for (std::size_t i = 0; i < entries; ++i) {
                destination[robot * entries + i] = source[i * batch + robot];
            }
        }
    }

    template <class T> T* data_or_null(std::vector<T>& values)
    {
        return values.empty() ? nullptr : values.data();
    }

    template <class T> std::vector<T> output_like(const T* destination, std::size_t size)
    {
        return destination != nullptr ? std::vector<T>(size) : std::vector<T> { };
    }

    // The robot-major versions: straight on a model without mimic joints, and through the
    // coordinate-major path, with one copy of the arrays each way, on one with them.
    template <class T, int Width>
    void dense_jvp_robot_major(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t n = static_cast<std::size_t>(model.nv());
        if (!workspace.has_mimic()) {
            T* outputs[4] = { C, dC, rate, drate };
            fill_zero(C, n * n * batch);
            fill_zero(dC, n * n * batch);
            fill_zero(rate, n * 6 * batch);
            fill_zero(drate, n * 6 * batch);
            dense_pass<ArrayLayout::robot_major, T, Width>(model, workspace, q, v, dq, dv, nullptr,
                nullptr, [&](auto& context, const T* pack_v, const T* pack_dq, const T* pack_dv) {
                    articulus::detail::algorithm_core::dense_jvp(context, pack_v, pack_dq, pack_dv,
                        outputs[0], outputs[1], outputs[2], outputs[3]);
                });
            return;
        }
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        auto packed_q = to_coordinate_major(q, nq, batch);
        auto packed_v = to_coordinate_major(v, n, batch);
        auto packed_dq = to_coordinate_major(dq, n, batch);
        auto packed_dv = to_coordinate_major(dv, n, batch);
        auto packed_C = output_like(C, n * n * batch);
        auto packed_dC = output_like(dC, n * n * batch);
        auto packed_rate = output_like(rate, n * 6 * batch);
        auto packed_drate = output_like(drate, n * 6 * batch);
        dense_jvp_coordinate_major(model, workspace, packed_q.data(), packed_v.data(),
            packed_dq.data(), packed_dv.data(), data_or_null(packed_C), data_or_null(packed_dC),
            data_or_null(packed_rate), data_or_null(packed_drate));
        from_coordinate_major(packed_C, C, n * n, batch);
        from_coordinate_major(packed_dC, dC, n * n, batch);
        from_coordinate_major(packed_rate, rate, n * 6, batch);
        from_coordinate_major(packed_drate, drate, n * 6, batch);
    }

    template <class T, int Width>
    void dense_vjp_robot_major(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* C_bar, const T* map_bar, const T* rate_bar, T* q_bar, T* v_bar,
        const T* inertia_bar = nullptr)
    {
        if (!workspace.has_mimic()) {
            dense_pass<ArrayLayout::robot_major, T, Width>(model, workspace, q, v, nullptr, nullptr,
                q_bar, v_bar, [&](auto& context, const T* pack_v, const T*, const T*) {
                    articulus::detail::algorithm_core::dense_vjp(
                        context, pack_v, C_bar, map_bar, rate_bar, inertia_bar);
                });
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t n = static_cast<std::size_t>(model.nv());
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        auto packed_q = to_coordinate_major(q, nq, batch);
        auto packed_v = to_coordinate_major(v, n, batch);
        auto packed_C_bar = to_coordinate_major(C_bar, n * n, batch);
        auto packed_map_bar = to_coordinate_major(map_bar, n * 6, batch);
        auto packed_rate_bar = to_coordinate_major(rate_bar, n * 6, batch);
        auto packed_inertia_bar = to_coordinate_major(inertia_bar, std::size_t(36), batch);
        auto packed_q_bar = output_like(q_bar, n * batch);
        auto packed_v_bar = output_like(v_bar, n * batch);
        dense_vjp_coordinate_major(model, workspace, packed_q.data(), data_or_null(packed_v),
            data_or_null(packed_C_bar), data_or_null(packed_map_bar), data_or_null(packed_rate_bar),
            data_or_null(packed_q_bar), data_or_null(packed_v_bar),
            static_cast<const T*>(data_or_null(packed_inertia_bar)));
        from_coordinate_major(packed_q_bar, q_bar, n, batch);
        from_coordinate_major(packed_v_bar, v_bar, n, batch);
    }

} // namespace articulus::simd::detail
