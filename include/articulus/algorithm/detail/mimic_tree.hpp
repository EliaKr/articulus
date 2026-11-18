#pragma once

#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/workspace.hpp>
#include <articulus/config.hpp>

#include <cstddef>
#include <cstdint>

// CRBA and the derivatives of a model with mimic joints run the plain algorithm
// on the expanded ("tree") state and project the dense result onto the
// independent coordinates. With q_tree = G y + b (G constant, kappa in the mimic
// rows) M_r = G^T M G and d tau_r / d y = G^T (d tau / d q_tree) G, i.e.
// out[map(i)][map(j)] += w(i) w(j) dense[i][j] (Workspace::mimic_tree).
namespace articulus::detail
{

    // Shared, host/device-compatible core of the scalar (this file), SIMD
    // (algorithm/simd/detail/mimic_tree.hpp), and CUDA (src/cuda/detail/mimic_tree.hpp)
    // mimic-tree expansion and projection: the arithmetic for one body (or one tree-coordinate
    // pair) of one robot's contiguous arrays (each robot's block of a robot-major batch). Only
    // the loop that calls these per body/pair, and how that loop is scheduled (a serial host
    // loop, a batch-wide host loop over robots, or one thread per environment), differs per
    // backend.

    // Tree-layout q of one body: independent joints copy the public q, mimic joints get
    // kappa * q_source + beta.
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void mimic_expand_body_position(
        const ModelView<T>& model, int body, const T* q, T* tree_q)
    {
        if (is_mimic(model, body)) {
            tree_q[model.tree_q_index[body]]
                = model.mimic_multiplier[body] * q[model.q_index[model.mimic_source[body]]]
                + model.mimic_offset[body];
        } else if (model.q_index[body] >= 0) {
            for (int c = 0; c < model.joint_nq[body]; ++c) {
                tree_q[model.tree_q_index[body] + c] = q[model.q_index[body] + c];
            }
        }
    }

    // Tree-layout rate (velocity or acceleration) of one body: independent joints copy the
    // public rate, mimic joints get kappa * x_source.
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void mimic_expand_body_rate(
        const ModelView<T>& model, int body, const T* x, T* tree_x)
    {
        if (is_mimic(model, body)) {
            tree_x[model.tree_v_index[body]]
                = model.mimic_multiplier[body] * x[model.v_index[model.mimic_source[body]]];
        } else if (model.v_index[body] >= 0) {
            for (int c = 0; c < model.joint_nv[body]; ++c) {
                tree_x[model.tree_v_index[body] + c] = x[model.v_index[body] + c];
            }
        }
    }

    // One tree row i's contribution to out = G^T dense G: out[map(i)][map(j)] +=
    // weight(i) weight(j) dense[i][j] for every j. `dense_row` already points at row i (offset
    // by the caller, so the i-invariant weight(i) and the row base are computed once per i, not
    // once per (i, j), matching what a hand-written triple loop would hoist).
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void mimic_project_row(
        const std::int32_t* map, const T* weight, int i, int nt, const T* dense_row, T* out, int n)
    {
        const T wi = weight[i];
        const int target_row = map[i];
        for (int j = 0; j < nt; ++j) {
            out[static_cast<std::size_t>(target_row) * n + map[j]] += wi * weight[j] * dense_row[j];
        }
    }

    // The dense derivatives' way back and forth (detail/core/dense_derivatives.hpp), for one tree
    // row i, arrays laid out as `entries` values per coordinate: a cotangent on the public array
    // lifted to the tree, tree[i][e] = w(i) public[map(i)][e], or with `paired` (an n x n matrix,
    // entries = nt in the tree and n in public) tree[i][j] = w(i) w(j) public[map(i)][map(j)]; and
    // a tree result projected, public[map(i)][e] += w(i) tree[i][e].
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void mimic_lift_row(const std::int32_t* map, const T* weight,
        int i, int entries, int public_entries, bool paired, const T* public_array, T* tree_row)
    {
        const T wi = weight[i];
        const std::size_t base = static_cast<std::size_t>(map[i]) * public_entries;
        for (int e = 0; e < entries; ++e) {
            const std::size_t column = paired ? static_cast<std::size_t>(map[e]) : e;
            const T scale = paired ? wi * weight[e] : wi;
            tree_row[e] = scale * public_array[base + column];
        }
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void mimic_project_entries(const std::int32_t* map,
        const T* weight, int i, int entries, const T* tree_row, T* public_array)
    {
        const T wi = weight[i];
        const std::size_t base = static_cast<std::size_t>(map[i]) * entries;
        for (int e = 0; e < entries; ++e) {
            public_array[base + e] += wi * tree_row[e];
        }
    }

    // Tree-layout q from the public q, for one robot: independent joints are copied, mimic
    // joints get kappa q_s + beta.
    template <class T> void mimic_expand_positions(const ModelView<T>& model, const T* q, T* tree_q)
    {
        for (int body = 0; body < model.njoints; ++body) {
            mimic_expand_body_position(model, body, q, tree_q);
        }
    }

    // Tree-layout rate (velocity or acceleration), for one robot: mimic joints get kappa x_s.
    template <class T> void mimic_expand_rates(const ModelView<T>& model, const T* x, T* tree_x)
    {
        for (int body = 0; body < model.njoints; ++body) {
            mimic_expand_body_rate(model, body, x, tree_x);
        }
    }

    // tree (nt x entries, or nt x nt with `paired`) lifted from a public cotangent, for one robot.
    template <class T>
    void mimic_lift(const Workspace<T>& workspace, int n, int nt, int entries, bool paired,
        const T* public_array, T* tree)
    {
        const auto& map = workspace.mimic_tree.map;
        const auto& weight = workspace.mimic_tree.weight;
        const int tree_entries = paired ? nt : entries;
        for (int i = 0; i < nt; ++i) {
            mimic_lift_row(map.data(), weight.data(), i, tree_entries, paired ? n : entries, paired,
                public_array, tree + static_cast<std::size_t>(i) * tree_entries);
        }
    }

    // out (n x entries) = G^T tree (nt x entries), for one robot.
    template <class T>
    void mimic_project_entries(
        const Workspace<T>& workspace, int n, int nt, int entries, const T* tree, T* out)
    {
        const auto& map = workspace.mimic_tree.map;
        const auto& weight = workspace.mimic_tree.weight;
        for (int i = 0; i < n * entries; ++i) {
            out[i] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            mimic_project_entries(map.data(), weight.data(), i, entries,
                tree + static_cast<std::size_t>(i) * entries, out);
        }
    }

    // out (n x n) = G^T dense (nt x nt) G, for one robot.
    template <class T>
    void mimic_project_matrix(const Workspace<T>& workspace, int n, int nt, const T* dense, T* out)
    {
        const auto& map = workspace.mimic_tree.map;
        const auto& weight = workspace.mimic_tree.weight;
        for (int i = 0; i < n * n; ++i) {
            out[i] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            mimic_project_row(
                map.data(), weight.data(), i, nt, dense + static_cast<std::size_t>(i) * nt, out, n);
        }
    }

} // namespace articulus::detail
