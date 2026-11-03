#pragma once

#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/algorithm/simd/detail/packed_io.hpp>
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

    // The tree layout's model has no armature, damping or friction: they belong to the public
    // coordinates, so the mimic paths add them to the projected matrices.
    template <class T, int Width>
    void mimic_add_armature(const Model<T>& model, const Workspace<T, Width>& workspace, T* M)
    {
        if (!workspace.has_armature()) {
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
            T* diagonal = M + (coordinate * nv + coordinate) * batch;
            for (std::size_t robot = 0; robot < batch; ++robot) {
                diagonal[robot]
                    += workspace
                           .armature(static_cast<int>(coordinate), static_cast<int>(robot / Width))
                           .lane(static_cast<int>(robot % Width));
            }
        }
    }

    template <class T, int Width>
    void mimic_add_passive_slope(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* v, T* dtau_dv)
    {
        if (!workspace.has_passive_joint_torque()) {
            return;
        }
        const int batch = workspace.batch_size();
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            T* diagonal
                = dtau_dv + (static_cast<std::size_t>(coordinate) * nv + coordinate) * batch;
            for (int packed = 0; packed * Width < batch; ++packed) {
                const auto slope = workspace.passive_joint_slope(coordinate, packed,
                    load_coordinate<T, Width>(v, coordinate, batch, packed * Width));
                for (int lane = 0; lane < Width && packed * Width + lane < batch; ++lane) {
                    diagonal[packed * Width + lane] += slope.lane(lane);
                }
            }
        }
    }

    // tree (nt x entries, or nt x nt with `paired`, per environment) lifted from a public
    // cotangent (articulus::detail::mimic_lift_row).
    template <class T, int Width>
    void mimic_lift(const Model<T>& model, Workspace<T, Width>& workspace, int entries, bool paired,
        const T* public_array, T* tree)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const int n = model.nv();
        const int nt = model.tree_nv();
        const int tree_entries = paired ? nt : entries;
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        for (int i = 0; i < nt; ++i) {
            T* row = tree + static_cast<std::size_t>(i) * tree_entries * batch;
            for (std::size_t env = 0; env < batch; ++env) {
                articulus::detail::mimic_lift_row(map.data(), weight.data(), i, tree_entries,
                    paired ? n : entries, paired, public_array, row, batch, env);
            }
        }
    }

    // out (n x entries per environment) = G^T tree (nt x entries).
    template <class T, int Width>
    void mimic_project_entries(
        const Model<T>& model, Workspace<T, Width>& workspace, int entries, const T* tree, T* out)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const int nt = model.tree_nv();
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        std::fill_n(out, static_cast<std::size_t>(model.nv()) * entries * batch, T(0));
        for (int i = 0; i < nt; ++i) {
            const T* row = tree + static_cast<std::size_t>(i) * entries * batch;
            for (std::size_t env = 0; env < batch; ++env) {
                articulus::detail::mimic_project_entries(
                    map.data(), weight.data(), i, entries, row, out, batch, env);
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
