#pragma once

#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus::simd::detail
{

    // The SIMD backend of core/dense_derivatives.hpp on a model without mimic joints:
    // `run(context, v, dq, dv)` per pack, the matrix and frame arrays read and written straight in
    // the caller's robot-major arrays, q_bar and v_bar (either null) through the pack's block.
    template <class T, int Width, class Run>
    void dense_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* dq, const T* dv, T* q_bar, T* v_bar, Run&& run)
    {
        workspace.invalidate_body_state();
        auto& storage = workspace.derivative_storage();
        const int nv = model.nv();
        for_each_block_pack<false>(model, workspace, q,
            [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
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
                context.frame_blocks = nv;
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

    // The JVP of C and dA_G; a mimic model runs on its tree layout and projects.
    template <class T, int Width>
    void dense_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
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
            dense_pass<T, Width>(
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
        dense_pass<T, Width>(workspace.tree_model(),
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

    // The VJP of C, A_G, dA_G and I_G; a mimic model lifts the cotangents onto its tree layout
    // (I_G's needs none) and projects the gradients.
    template <class T, int Width>
    void dense_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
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
            dense_pass<T, Width>(model, workspace, q, v, nullptr,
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
        dense_pass<T, Width>(workspace.tree_model(),
            workspace.tree_workspace(), tree.q.data(), v != nullptr ? tree.v.data() : nullptr,
            nullptr, nullptr, tree_q_bar, tree_v_bar, vjp(lifted[0], lifted[1], lifted[2]));
        if (q_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_q_bar, q_bar);
        }
        if (v_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_v_bar, v_bar);
        }
    }

} // namespace articulus::simd::detail
