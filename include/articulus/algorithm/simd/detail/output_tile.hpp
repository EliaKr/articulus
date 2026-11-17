#pragma once

#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace articulus::simd::detail
{

    // Large outputs (dense matrices, Jacobians) are computed a tile of packs at a time into a
    // worker's staging, each pack's outputs lane-wise and contiguous (rows Width apart), and then
    // scattered to the robots' rows of the caller's robot-major arrays, Width entries at a time
    // through a register transpose: every robot's output is written as one contiguous run.

    // How a staging tile starts: the algorithm writes every entry itself, from zero, or adds onto
    // the caller's values.
    enum class TileStart
    {
        overwrite,
        zero,
        accumulate
    };

    template <class T> struct TileOutput
    {
        T* destination;
        std::size_t entries;
        TileStart start;
    };

    // Where a pack of a tile writes its outputs: output(i) with rows `batch_size` (= Width) apart,
    // the pack's first lane at `base`.
    template <class T, std::size_t N> struct OutputTile
    {
        std::array<T*, N> outputs;
        int batch_size;
        int base;

        T* output(std::size_t index) const { return outputs[index]; }

        // Points a context's out_batch_size/out_base here.
        template <class Context> void attach(Context& context) const
        {
            context.out_batch_size = batch_size;
            context.out_base = base;
        }
    };

    // At most this many packs per tile.
    inline constexpr int max_tile_packs = 16;

    // Packs per tile: enough tiles for every worker (Workspace::output_tiles_per_worker), staging
    // within the budget (Workspace::output_tile_bytes), at least one.
    template <class T, int Width>
    int output_tile_packs(const Workspace<T, Width>& workspace, std::size_t entries)
    {
        const int packs = workspace.packed_batch_size();
        const int workers = std::max(workspace.thread_count(), 1);
        const std::size_t budget = Workspace<T, Width>::output_tile_bytes(workers);
        int tile = std::min(max_tile_packs,
            packs / (Workspace<T, Width>::output_tiles_per_worker(workers) * workers));
        const std::size_t per_pack = entries * static_cast<std::size_t>(Width) * sizeof(T);
        while (tile > 1 && static_cast<std::size_t>(tile) * per_pack > budget) {
            --tile;
        }
        return std::max(tile, 1);
    }

    // job(packed_robot, worker, tile) for every pack, the outputs written through `tile`, then
    // scattered to the caller's arrays a tile at a time.
    template <class T, int Width, std::size_t N, class Job>
    void for_each_output_tile(
        Workspace<T, Width>& workspace, const std::array<TileOutput<T>, N>& outputs, Job&& job)
    {
        const int packs = workspace.packed_batch_size();
        const int batch_size = workspace.batch_size();
        // Staging of one pack: every output, one after another, rows Width apart.
        std::array<std::size_t, N> offsets { };
        std::size_t entries = 0;
        for (std::size_t i = 0; i < N; ++i) {
            offsets[i] = entries * Width;
            entries += outputs[i].destination != nullptr ? outputs[i].entries : 0;
        }
        const int tile_packs = output_tile_packs(workspace, entries);
        const std::size_t pack_size = entries * Width;
        T* const staging = workspace.output_tiles(pack_size * tile_packs);
        const int tiles = (packs + tile_packs - 1) / tile_packs;
        workspace.parallel_for(tiles, [&](int tile, int worker) {
            const int first = tile * tile_packs;
            const int count = std::min(tile_packs, packs - first);
            T* const block = staging + static_cast<std::size_t>(worker) * pack_size * tile_packs;
            std::array<T*, N> staged { };
            for (std::size_t i = 0; i < N; ++i) {
                staged[i] = outputs[i].destination != nullptr ? block + offsets[i] : nullptr;
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination == nullptr || outputs[i].start == TileStart::overwrite) {
                    continue;
                }
                const int n = static_cast<int>(outputs[i].entries);
                for (int k = 0; k < count; ++k) {
                    T* const pack = staged[i] + k * pack_size;
                    const int robot = (first + k) * Width;
                    if (outputs[i].start == TileStart::zero) {
                        std::fill(pack, pack + static_cast<std::size_t>(n) * Width, T(0));
                    } else {
                        gather_robots<T, Width>(outputs[i].destination, n, robot,
                            std::min(Width, batch_size - robot), pack);
                    }
                }
            }
            for (int k = 0; k < count; ++k) {
                job(first + k, worker,
                    OutputTile<T, N> { staged, Width, static_cast<int>(k * pack_size) });
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination == nullptr) {
                    continue;
                }
                for (int k = 0; k < count; ++k) {
                    const int robot = (first + k) * Width;
                    scatter_robots<T, Width>(staged[i] + k * pack_size,
                        static_cast<int>(outputs[i].entries), robot,
                        std::min(Width, batch_size - robot), outputs[i].destination);
                }
            }
        });
    }

} // namespace articulus::simd::detail
