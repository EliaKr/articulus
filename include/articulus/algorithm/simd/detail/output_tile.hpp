#pragma once

#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace articulus::simd::detail
{

    // Large coordinate-major outputs (dense matrices, Jacobians) hold every entry as a row of
    // batch_size robots. Written pack by pack, one pack's entries are batch_size apart; at a
    // power-of-two batch size they share a few cache sets and evict each other before the next
    // pack fills the rest of their cache lines. So the packs of a tile write into a worker's
    // staging instead, each pack's outputs contiguous (rows Width apart), and each entry of the
    // tile then reaches the caller's array as one contiguous run of robots.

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

    // Where a pack of a tile writes its outputs: output(i) with rows `batch_size` apart, the pack's
    // first robot at `base`. Without tiling, the caller's arrays with the batch's own layout.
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
    // within the budget (Workspace::output_tile_bytes). 1 means no tiling.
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
    // copied out a tile at a time. With one pack per tile (small batches, or one pack's outputs
    // over the staging budget) the job writes the caller's arrays directly.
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
        if (tile_packs <= 1) {
            std::array<T*, N> direct { };
            for (std::size_t i = 0; i < N; ++i) {
                direct[i] = outputs[i].destination;
            }
            workspace.parallel_for(packs, [&](int packed_robot, int worker) {
                job(packed_robot, worker,
                    OutputTile<T, N> { direct, batch_size, packed_robot * Width });
            });
            return;
        }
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
            // Runs `copy(staged, caller, lanes)` for every pack and entry of output i.
            const auto each_row = [&](std::size_t i, auto&& copy) {
                for (std::size_t entry = 0; entry < outputs[i].entries; ++entry) {
                    for (int k = 0; k < count; ++k) {
                        const int robot = (first + k) * Width;
                        copy(staged[i] + k * pack_size + entry * Width,
                            outputs[i].destination + entry * batch_size + robot,
                            std::min(Width, batch_size - robot));
                    }
                }
            };
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination == nullptr || outputs[i].start == TileStart::overwrite) {
                    continue;
                }
                const bool zero = outputs[i].start == TileStart::zero;
                each_row(i, [&](T* row, const T* caller, int lanes) {
                    (zero ? Pack<T, Width> { } : load_lanes<T, Width>(caller, 0, lanes)).store(row);
                });
            }
            for (int k = 0; k < count; ++k) {
                job(first + k, worker,
                    OutputTile<T, N> { staged, Width, static_cast<int>(k * pack_size) });
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination == nullptr) {
                    continue;
                }
                each_row(i, [](const T* row, T* caller, int lanes) {
                    store_lanes<T, Width>(Pack<T, Width>::load(row), caller, 0, lanes);
                });
            }
        });
    }

} // namespace articulus::simd::detail
