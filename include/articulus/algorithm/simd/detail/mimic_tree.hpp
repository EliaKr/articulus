#pragma once

#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/batch/simd/workspace.hpp>

// SIMD counterparts of algorithm/detail/mimic_tree.hpp: CRBA and the derivatives of a model with
// mimic joints run on the workspace's internal tree-layout workspace (Workspace::tree_workspace())
// and the dense result is projected onto the independent coordinates. All arrays are in the batch
// layout (`x[coordinate * batch_size + env]`, matrices `[(row * n + column) * batch_size + env]`).
// The per-body/per-row arithmetic is the same as the scalar backend's
// (articulus::detail::mimic_expand_body_position/_rate/mimic_project_row); this file only adds
// the batch-wide host loop over environments.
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
            for (std::size_t env = 0; env < batch; ++env) {
                articulus::detail::mimic_expand_body_position(view, body, q, tree_q, batch, env);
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
            for (std::size_t env = 0; env < batch; ++env) {
                articulus::detail::mimic_expand_body_rate(view, body, x, tree_x, batch, env);
            }
        }
    }

    // out (n x n per environment) = G^T dense (nt x nt) G.
    template <class T, int Width>
    void mimic_project_matrix(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* dense, T* out)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const int n = model.nv();
        const int nt = model.tree_nv();
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        std::fill_n(out, static_cast<std::size_t>(n) * n * batch, T(0));
        for (int i = 0; i < nt; ++i) {
            for (std::size_t env = 0; env < batch; ++env) {
                articulus::detail::mimic_project_row(map.data(), weight.data(), i, nt,
                    dense + static_cast<std::size_t>(i) * nt * batch, out, n, batch, env);
            }
        }
    }

} // namespace articulus::simd::detail
