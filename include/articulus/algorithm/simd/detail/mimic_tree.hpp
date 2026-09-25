#pragma once

#include <articulus/batch/simd/workspace.hpp>

// SIMD counterparts of algorithm/detail/mimic_tree.hpp: CRBA and the derivatives of a model with
// mimic joints run on the workspace's internal tree-layout workspace (Workspace::tree_workspace())
// and the dense result is projected onto the independent coordinates. All arrays are in the batch
// layout (`x[coordinate * batch_size + env]`, matrices `[(row * n + column) * batch_size + env]`).
namespace articulus::simd::detail
{

    // Tree-layout q: independent joints are copied, mimic joints get kappa q_s + beta.
    template <class T, int Width>
    void mimic_expand_positions(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* q, T* tree_q)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const ModelView<T>& view = workspace.mimic_view();
        for (int body = 0; body < model.num_bodies(); ++body) {
            const int source = model.mimic_source()[body];
            if (source >= 0) {
                const T* from = q + static_cast<std::size_t>(model.q_index()[source]) * batch;
                T* to = tree_q + static_cast<std::size_t>(view.tree_q_index[body]) * batch;
                const T k = model.mimic_multiplier()[body];
                const T b = model.mimic_offset()[body];
                for (std::size_t e = 0; e < batch; ++e) {
                    to[e] = k * from[e] + b;
                }
            } else if (model.q_index()[body] >= 0) {
                const std::size_t count
                    = static_cast<std::size_t>(model.joint_models()[body].nq()) * batch;
                std::copy_n(q + static_cast<std::size_t>(model.q_index()[body]) * batch, count,
                    tree_q + static_cast<std::size_t>(view.tree_q_index[body]) * batch);
            }
        }
    }

    // Tree-layout rate (velocity or acceleration): mimic joints get kappa x_s.
    template <class T, int Width>
    void mimic_expand_rates(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* x, T* tree_x)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const ModelView<T>& view = workspace.mimic_view();
        for (int body = 0; body < model.num_bodies(); ++body) {
            const int source = model.mimic_source()[body];
            if (source >= 0) {
                const T* from = x + static_cast<std::size_t>(model.v_index()[source]) * batch;
                T* to = tree_x + static_cast<std::size_t>(view.tree_v_index[body]) * batch;
                const T k = model.mimic_multiplier()[body];
                for (std::size_t e = 0; e < batch; ++e) {
                    to[e] = k * from[e];
                }
            } else if (model.v_index()[body] >= 0) {
                const std::size_t count
                    = static_cast<std::size_t>(model.joint_models()[body].nv()) * batch;
                std::copy_n(x + static_cast<std::size_t>(model.v_index()[body]) * batch, count,
                    tree_x + static_cast<std::size_t>(view.tree_v_index[body]) * batch);
            }
        }
    }

    // out (n x n per environment) = G^T dense (nt x nt) G.
    template <class T, int Width>
    void mimic_project_matrix(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* dense, T* out)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t n = static_cast<std::size_t>(model.nv());
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv());
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        std::fill_n(out, n * n * batch, T(0));
        for (std::size_t i = 0; i < nt; ++i) {
            for (std::size_t j = 0; j < nt; ++j) {
                T* target = out + (static_cast<std::size_t>(map[i]) * n + map[j]) * batch;
                const T* source = dense + (i * nt + j) * batch;
                const T scale = weight[i] * weight[j];
                for (std::size_t e = 0; e < batch; ++e) {
                    target[e] += scale * source[e];
                }
            }
        }
    }

} // namespace articulus::simd::detail
