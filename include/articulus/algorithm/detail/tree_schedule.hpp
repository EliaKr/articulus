#pragma once

#include <articulus/model/model.hpp>

#include <algorithm>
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
    };

    template <class T> TreeSchedule build_tree_schedule(const Model<T>& model)
    {
        TreeSchedule result;
        const int body_count = model.num_bodies();
        if (body_count <= 0) {
            result.level_offsets.push_back(0);
            result.bwd_level_color_offsets.push_back(0);
            result.bwd_color_offsets.push_back(0);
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

        result.level_offsets.reserve(static_cast<std::size_t>(result.num_levels) + 1);
        result.level_nodes.reserve(static_cast<std::size_t>(body_count));
        result.level_offsets.push_back(0);
        for (int level = 0; level < result.num_levels; ++level) {
            const auto& nodes = levels[static_cast<std::size_t>(level)];
            result.max_level_width
                = std::max(result.max_level_width, static_cast<int>(nodes.size()));
            result.level_nodes.insert(result.level_nodes.end(), nodes.begin(), nodes.end());
            result.level_offsets.push_back(static_cast<std::int32_t>(result.level_nodes.size()));
        }

        result.level_slot.assign(static_cast<std::size_t>(body_count), 0);
        for (int level = 0; level < result.num_levels; ++level) {
            const auto& nodes = levels[static_cast<std::size_t>(level)];
            const int base_slot = (level & 1) * result.max_level_width;
            for (int pos = 0; pos < static_cast<int>(nodes.size()); ++pos) {
                result.level_slot[static_cast<std::size_t>(nodes[static_cast<std::size_t>(pos)])]
                    = static_cast<std::int32_t>(base_slot + pos);
            }
        }

        // Partition each level into conflict-free backward scatter colors:
        // two bodies in the same level get distinct colors iff they share the same parent >= 0.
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
                result.bwd_color_nodes.insert(
                    result.bwd_color_nodes.end(), group.begin(), group.end());
                result.bwd_color_offsets.push_back(
                    static_cast<std::int32_t>(result.bwd_color_nodes.size()));
            }
            result.bwd_level_color_offsets.push_back(
                static_cast<std::int32_t>(result.bwd_color_offsets.size()) - 1);
        }

        return result;
    }

} // namespace articulus::detail
