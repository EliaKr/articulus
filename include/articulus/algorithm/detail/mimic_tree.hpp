#pragma once

#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/workspace.hpp>

// CRBA and the derivatives of a model with mimic joints run the plain algorithm
// on the expanded ("tree") state and project the dense result onto the
// independent coordinates. With q_tree = G y + b (G constant, kappa in the mimic
// rows) M_r = G^T M G and d tau_r / d y = G^T (d tau / d q_tree) G, i.e.
// out[map(i)][map(j)] += w(i) w(j) dense[i][j] (Workspace::mimic_tree).
namespace articulus::detail
{

    // Tree-layout q from the public q: independent joints are copied, mimic
    // joints get kappa q_s + beta.
    template <class T> void mimic_expand_positions(const ModelView<T>& model, const T* q, T* tree_q)
    {
        for (int body = 0; body < model.njoints; ++body) {
            if (is_mimic(model, body)) {
                tree_q[model.tree_q_index[body]] = mimic_position(model, body, q);
            } else if (model.q_index[body] >= 0) {
                for (int c = 0; c < model.joint_nq[body]; ++c) {
                    tree_q[model.tree_q_index[body] + c] = q[model.q_index[body] + c];
                }
            }
        }
    }

    // Tree-layout rate (velocity or acceleration): mimic joints get kappa x_s.
    template <class T> void mimic_expand_rates(const ModelView<T>& model, const T* x, T* tree_x)
    {
        for (int body = 0; body < model.njoints; ++body) {
            if (is_mimic(model, body)) {
                tree_x[model.tree_v_index[body]] = mimic_rate(model, body, x);
            } else if (model.v_index[body] >= 0) {
                for (int c = 0; c < model.joint_nv[body]; ++c) {
                    tree_x[model.tree_v_index[body] + c] = x[model.v_index[body] + c];
                }
            }
        }
    }

    // out (n x n) = G^T dense (nt x nt) G.
    template <class T>
    void mimic_project_matrix(const Workspace<T>& workspace, int n, int nt, const T* dense, T* out)
    {
        const auto& map = workspace.mimic_tree.map;
        const auto& weight = workspace.mimic_tree.weight;
        for (int i = 0; i < n * n; ++i) {
            out[i] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            T* row = out + static_cast<std::size_t>(map[static_cast<std::size_t>(i)]) * n;
            const T wi = weight[static_cast<std::size_t>(i)];
            const T* source = dense + static_cast<std::size_t>(i) * nt;
            for (int j = 0; j < nt; ++j) {
                row[map[static_cast<std::size_t>(j)]]
                    += wi * weight[static_cast<std::size_t>(j)] * source[j];
            }
        }
    }

} // namespace articulus::detail
