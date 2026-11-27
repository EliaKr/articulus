#pragma once

#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/workspace.hpp>

// SIMD counterparts of algorithm/detail/mimic_tree.hpp: CRBA and the derivatives of a model with
// mimic joints run on the workspace's internal tree-layout workspace (Workspace::tree_workspace())
// and the dense result is projected onto the independent coordinates. All arrays are robot-major,
// as the batch's own (`x[env * n + coordinate]`, matrices `[env * n * n + row * n + column]`), so
// every robot is the scalar backend's single-robot case on its own block; this file only
// adds the batch-wide host loop over environments.
namespace articulus::simd::detail
{

    // Tree-layout q: independent joints are copied, mimic joints get kappa q_s + beta.
    template <class T, int Width>
    void mimic_expand_positions(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* q, T* tree_q)
    {
        const int batch = workspace.batch_size();
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t tree_nq = static_cast<std::size_t>(model.tree_nq());
        const ModelView<T>& view = workspace.mimic_view();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed) {
            const int base = packed * Width;
            const int end = std::min(batch, base + Width);
            for (int env = base; env < end; ++env) {
                const std::size_t e = static_cast<std::size_t>(env);
                for (int body = 0; body < model.num_bodies(); ++body) {
                    articulus::detail::mimic_expand_body_position(
                        view, body, q + e * nq, tree_q + e * tree_nq);
                }
            }
        });
    }

    // Tree-layout rate (velocity or acceleration): mimic joints get kappa x_s.
    template <class T, int Width>
    void mimic_expand_rates(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* x, T* tree_x)
    {
        const int batch = workspace.batch_size();
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t tree_nv = static_cast<std::size_t>(model.tree_nv());
        const ModelView<T>& view = workspace.mimic_view();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed) {
            const int base = packed * Width;
            const int end = std::min(batch, base + Width);
            for (int env = base; env < end; ++env) {
                const std::size_t e = static_cast<std::size_t>(env);
                for (int body = 0; body < model.num_bodies(); ++body) {
                    articulus::detail::mimic_expand_body_rate(
                        view, body, x + e * nv, tree_x + e * tree_nv);
                }
            }
        });
    }

    // The tree layout's model has no armature, damping or friction: they belong to the public
    // coordinates, so the mimic paths add them to the projected matrices.
    template <class T, int Width>
    void mimic_add_armature(const Model<T>& model, const Workspace<T, Width>& workspace, T* M)
    {
        if (!workspace.has_armature()) {
            return;
        }
        const int batch = workspace.batch_size();
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed) {
            const int base = packed * Width;
            const int lanes = std::min(Width, batch - base);
            for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                const auto values = workspace.armature(static_cast<int>(coordinate), packed);
                for (int lane = 0; lane < lanes; ++lane) {
                    T* matrix = M + static_cast<std::size_t>(base + lane) * nv * nv;
                    matrix[coordinate * nv + coordinate] += values.lane(lane);
                }
            }
        });
    }

    template <class T, int Width>
    void mimic_add_passive_slope(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* v, T* dtau_dv)
    {
        if (!workspace.has_passive_joint_torque()) {
            return;
        }
        const int batch = workspace.batch_size();
        const int nv = model.nv();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed) {
            const int base = packed * Width;
            const int lanes = std::min(Width, batch - base);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                const auto slope = workspace.passive_joint_slope(
                    coordinate, packed, load_robot_major<T, Width>(v, coordinate, nv, batch, base));
                for (int lane = 0; lane < lanes; ++lane) {
                    dtau_dv[static_cast<std::size_t>(base + lane) * nv * nv
                        + static_cast<std::size_t>(coordinate) * nv + coordinate]
                        += slope.lane(lane);
                }
            }
        });
    }

    // tree (nt x entries, or nt x nt with `paired`, per environment) lifted from a public
    // cotangent (articulus::detail::mimic_lift_row).
    template <class T, int Width>
    void mimic_lift(const Model<T>& model, Workspace<T, Width>& workspace, int entries, bool paired,
        const T* public_array, T* tree)
    {
        const int n = model.nv();
        const int nt = model.tree_nv();
        const int tree_entries = paired ? nt : entries;
        const std::size_t public_size = static_cast<std::size_t>(n) * (paired ? n : entries);
        const std::size_t tree_size = static_cast<std::size_t>(nt) * tree_entries;
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        workspace.parallel_for(workspace.batch_size(), [&](int env_index) {
            const std::size_t env = static_cast<std::size_t>(env_index);
            for (int i = 0; i < nt; ++i) {
                articulus::detail::mimic_lift_row(map.data(), weight.data(), i, tree_entries,
                    paired ? n : entries, paired, public_array + env * public_size,
                    tree + env * tree_size + static_cast<std::size_t>(i) * tree_entries);
            }
        });
    }

    // out (n x entries per environment) = G^T tree (nt x entries).
    template <class T, int Width>
    void mimic_project_entries(
        const Model<T>& model, Workspace<T, Width>& workspace, int entries, const T* tree, T* out)
    {
        const int nt = model.tree_nv();
        const std::size_t out_size = static_cast<std::size_t>(model.nv()) * entries;
        const std::size_t tree_size = static_cast<std::size_t>(nt) * entries;
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        workspace.parallel_for(workspace.batch_size(), [&](int env_index) {
            const std::size_t env = static_cast<std::size_t>(env_index);
            T* out_env = out + env * out_size;
            std::fill_n(out_env, out_size, T(0));
            for (int i = 0; i < nt; ++i) {
                articulus::detail::mimic_project_entries(map.data(), weight.data(), i, entries,
                    tree + env * tree_size + static_cast<std::size_t>(i) * entries, out_env);
            }
        });
    }

    // out (n x n per environment) = G^T dense (nt x nt) G.
    template <class T, int Width>
    void mimic_project_matrix(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* dense, T* out)
    {
        const int n = model.nv();
        const int nt = model.tree_nv();
        const std::size_t square = static_cast<std::size_t>(n) * n;
        const std::size_t tree_square = static_cast<std::size_t>(nt) * nt;
        const auto& map = workspace.tree_state().map;
        const auto& weight = workspace.tree_state().weight;
        workspace.parallel_for(workspace.batch_size(), [&](int env_index) {
            const std::size_t env = static_cast<std::size_t>(env_index);
            T* out_env = out + env * square;
            std::fill_n(out_env, square, T(0));
            for (int i = 0; i < nt; ++i) {
                articulus::detail::mimic_project_row(map.data(), weight.data(), i, nt,
                    dense + env * tree_square + static_cast<std::size_t>(i) * nt, out_env, n);
            }
        });
    }

} // namespace articulus::simd::detail
