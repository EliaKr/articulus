#pragma once

#include <articulus/algorithm/detail/subtree_columns.hpp>
#include <articulus/model/model.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace articulus::detail
{

    // Inspector output for multi-regime CUDA execution:
    //   - level_nodes[level_offsets[L] .. level_offsets[L + 1]) are the bodies at
    //     topological depth L (L = 0 is the root(s)), enabling lock-free forward
    //     tree sweeps with one barrier per level.
    //   - Within each level L, bodies are partitioned into conflict-free backward
    //     scatter colors c in [bwd_level_color_offsets[L], bwd_level_color_offsets[L + 1]),
    //     with bodies bwd_color_nodes[bwd_color_offsets[c] .. bwd_color_offsets[c + 1]).
    //     No two bodies in the same color share a parent, so backward force / inertia
    //     accumulation into parents needs zero atomics and stays bit-deterministic.
    //   - Invariant: level_nodes is emitted in color order within every level L, so
    //     color 0 of level L is an exact prefix of level_nodes[level_offsets[L] ..)
    //     (bwd_color_offsets[bwd_level_color_offsets[L]] == level_offsets[L] and
    //     bwd_color_nodes == level_nodes). In dag_bwd_colored, each lane therefore
    //     runs level_fn and color-0 scatter_fn on the exact same bodies without needing
    //     an extra barrier between the two loops; later colors sit behind the barrier
    //     at the end of the preceding color.
    struct TreeSchedule
    {
        int num_levels { 0 };
        int max_level_width { 0 };
        std::vector<std::int32_t> level_offsets;
        std::vector<std::int32_t> level_nodes;
        // Ping-pong level slot per body for lock-free level-parallel forward sweeps
        // (e.g. minv_pass3): slot = (depth[body] & 1) * max_level_width + pos_in_level[body],
        // in [0, 2 * max_level_width). Level L reads level L-1's slots and writes its own.
        std::vector<std::int32_t> level_slot;
        std::vector<std::int32_t> bwd_level_color_offsets;
        std::vector<std::int32_t> bwd_color_offsets;
        std::vector<std::int32_t> bwd_color_nodes;

        // Flat (body, local_subtree_col) worklist per level for lock-free, fully
        // load-balanced minv_pass2 across ALL bodies and ALL descendant columns in a level.
        std::vector<std::int32_t> minv_pass2_level_offsets;
        std::vector<std::int32_t> minv_pass2_body;
        std::vector<std::int32_t> minv_pass2_local;

        // Flat (row, col) lower-triangular ancestor-descendant pairs for load-balanced
        // world-frame CRBA mass-matrix assembly.
        int crba_pair_count { 0 };
        std::vector<std::int32_t> crba_pair_row;
        std::vector<std::int32_t> crba_pair_col;
    };

    template <class T>
    TreeSchedule build_tree_schedule(const Model<T>& model, const SubtreeColumns& subtree)
    {
        TreeSchedule result;
        const int body_count = model.num_bodies();
        if (body_count <= 0) {
            result.level_offsets.push_back(0);
            result.bwd_level_color_offsets.push_back(0);
            result.bwd_color_offsets.push_back(0);
            result.minv_pass2_level_offsets.push_back(0);
            return result;
        }

        const auto& parent = model.parent();
        std::vector<int> depth(static_cast<std::size_t>(body_count), 0);
        int max_depth = 0;
        for (int body = 0; body < body_count; ++body) {
            const int p = parent[static_cast<std::size_t>(body)];
            const int d = (p < 0) ? 0 : (depth[static_cast<std::size_t>(p)] + 1);
            depth[static_cast<std::size_t>(body)] = d;
            if (d > max_depth) {
                max_depth = d;
            }
        }

        result.num_levels = max_depth + 1;
        std::vector<std::vector<std::int32_t>> levels(static_cast<std::size_t>(result.num_levels));
        for (int body = 0; body < body_count; ++body) {
            levels[static_cast<std::size_t>(depth[static_cast<std::size_t>(body)])].push_back(
                static_cast<std::int32_t>(body));
        }

        // Partition each level into conflict-free backward scatter colors (k-th child
        // of each parent -> color k), and emit level_nodes in color order so color 0
        // is an exact prefix of every level.
        result.level_offsets.reserve(static_cast<std::size_t>(result.num_levels) + 1);
        result.level_nodes.reserve(static_cast<std::size_t>(body_count));
        result.level_offsets.push_back(0);
        result.bwd_level_color_offsets.reserve(static_cast<std::size_t>(result.num_levels) + 1);
        result.bwd_level_color_offsets.push_back(0);
        result.bwd_color_offsets.push_back(0);
        result.bwd_color_nodes.reserve(static_cast<std::size_t>(body_count));

        std::vector<int> parent_color_count(static_cast<std::size_t>(body_count), 0);
        for (int level = 0; level < result.num_levels; ++level) {
            const auto& nodes = levels[static_cast<std::size_t>(level)];
            std::vector<std::vector<std::int32_t>> colors;
            for (const std::int32_t body : nodes) {
                const int p = parent[static_cast<std::size_t>(body)];
                const int color = (p < 0) ? 0 : parent_color_count[static_cast<std::size_t>(p)]++;
                if (color >= static_cast<int>(colors.size())) {
                    colors.resize(static_cast<std::size_t>(color) + 1);
                }
                colors[static_cast<std::size_t>(color)].push_back(body);
            }
            for (const std::int32_t body : nodes) {
                const int p = parent[static_cast<std::size_t>(body)];
                if (p >= 0) {
                    parent_color_count[static_cast<std::size_t>(p)] = 0;
                }
            }
            for (const auto& group : colors) {
                result.level_nodes.insert(result.level_nodes.end(), group.begin(), group.end());
                result.bwd_color_nodes.insert(
                    result.bwd_color_nodes.end(), group.begin(), group.end());
                result.bwd_color_offsets.push_back(
                    static_cast<std::int32_t>(result.bwd_color_nodes.size()));
            }
            result.level_offsets.push_back(static_cast<std::int32_t>(result.level_nodes.size()));
            result.bwd_level_color_offsets.push_back(
                static_cast<std::int32_t>(result.bwd_color_offsets.size()) - 1);
            result.max_level_width
                = std::max(result.max_level_width, static_cast<int>(nodes.size()));
            assert(result.bwd_color_offsets[static_cast<std::size_t>(
                       result.bwd_level_color_offsets[static_cast<std::size_t>(level)])]
                == result.level_offsets[static_cast<std::size_t>(level)]);
        }

        // Compute ping-pong level slots from the final level_nodes order.
        result.level_slot.assign(static_cast<std::size_t>(body_count), 0);
        for (int level = 0; level < result.num_levels; ++level) {
            const int begin = result.level_offsets[static_cast<std::size_t>(level)];
            const int end = result.level_offsets[static_cast<std::size_t>(level) + 1];
            const int base_slot = (level & 1) * result.max_level_width;
            for (int idx = begin; idx < end; ++idx) {
                result.level_slot[static_cast<std::size_t>(
                    result.level_nodes[static_cast<std::size_t>(idx)])]
                    = static_cast<std::int32_t>(base_slot + idx - begin);
            }
        }

        // Flat (body, local_col) worklist per level for minv_pass2.
        result.minv_pass2_level_offsets.reserve(static_cast<std::size_t>(result.num_levels) + 1);
        result.minv_pass2_level_offsets.push_back(0);
        for (int level = 0; level < result.num_levels; ++level) {
            for (const std::int32_t body : levels[static_cast<std::size_t>(level)]) {
                const int count = subtree.offset[static_cast<std::size_t>(body) + 1]
                    - subtree.offset[static_cast<std::size_t>(body)];
                for (int local = 0; local < count; ++local) {
                    result.minv_pass2_body.push_back(body);
                    result.minv_pass2_local.push_back(static_cast<std::int32_t>(local));
                }
            }
            result.minv_pass2_level_offsets.push_back(
                static_cast<std::int32_t>(result.minv_pass2_body.size()));
        }

        // Flat (row, col) lower-triangular pairs for world-frame CRBA.
        const ModelView<T> mv = model.view();
        for (int body = 0; body < body_count; ++body) {
            const int dim = mv.joint_nv[body];
            if (dim == 0) {
                continue;
            }
            const int vi = mv.v_index[body];
            const int col_begin = mv.ancestor_column_offset[body];
            const int col_end = mv.ancestor_column_offset[body + 1];
            for (int row = 0; row < dim; ++row) {
                const int rc = vi + row;
                const int row_end = col_end - dim + row + 1;
                for (int idx = col_begin; idx < row_end; ++idx) {
                    result.crba_pair_row.push_back(static_cast<std::int32_t>(rc));
                    result.crba_pair_col.push_back(mv.ancestor_columns[idx]);
                }
            }
        }
        result.crba_pair_count = static_cast<int>(result.crba_pair_row.size());

        return result;
    }

} // namespace articulus::detail
