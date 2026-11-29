#pragma once

#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace articulus::simd::detail
{

    // Large outputs (dense matrices, Jacobians) are computed one pack at a time into a worker's
    // staging, the pack's outputs lane-wise and contiguous (rows Width apart), and then scattered
    // to the robots' rows of the caller's robot-major arrays right away, Width entries at a time
    // through a register transpose: every robot's output is written as one contiguous run, while
    // the pack's staging is still in cache.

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

    // Where a pack writes its outputs: output(i) with rows `batch_size` (= Width) apart, the
    // pack's first lane at `base`.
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

    // job(packed_robot, worker, tile) for every pack, the outputs written through `tile` and
    // scattered to the caller's arrays as soon as the pack is done.
    template <class T, int Width, std::size_t N, class Job>
    void for_each_output_tile(
        Workspace<T, Width>& workspace, const std::array<TileOutput<T>, N>& outputs, Job&& job)
    {
        const int batch_size = workspace.batch_size();
        // Staging of one pack: every output, one after another, rows Width apart.
        std::array<std::size_t, N> offsets { };
        std::size_t entries = 0;
        for (std::size_t i = 0; i < N; ++i) {
            offsets[i] = entries * Width;
            entries += outputs[i].destination != nullptr ? outputs[i].entries : 0;
        }
        const std::size_t pack_size = entries * Width;
        // Keep adjacent workers' staging blocks at least two cache lines apart.
        constexpr std::size_t worker_alignment = 128 / sizeof(T);
        const std::size_t worker_stride
            = ((pack_size + worker_alignment - 1) / worker_alignment) * worker_alignment;
        T* const staging = workspace.output_tiles(worker_stride);
        const bool stream_outputs = static_cast<std::size_t>(batch_size) * entries * sizeof(T)
            >= scatter_stream_threshold_bytes();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            T* const block = staging + static_cast<std::size_t>(worker) * worker_stride;
            const int robot = packed_robot * Width;
            const int lanes = std::min(Width, batch_size - robot);
            std::array<T*, N> staged { };
            for (std::size_t i = 0; i < N; ++i) {
                staged[i] = outputs[i].destination != nullptr ? block + offsets[i] : nullptr;
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination == nullptr || outputs[i].start == TileStart::overwrite) {
                    continue;
                }
                const int n = static_cast<int>(outputs[i].entries);
                if (outputs[i].start == TileStart::zero) {
                    std::fill(staged[i], staged[i] + static_cast<std::size_t>(n) * Width, T(0));
                } else {
                    gather_robots<T, Width>(outputs[i].destination, n, robot, lanes, staged[i]);
                }
            }
            job(packed_robot, worker, OutputTile<T, N> { staged, Width, 0 });
            for (std::size_t i = 0; i < N; ++i) {
                if (outputs[i].destination != nullptr) {
                    scatter_robots<T, Width>(staged[i], static_cast<int>(outputs[i].entries), robot,
                        lanes, outputs[i].destination, stream_outputs);
                }
            }
        });
    }

} // namespace articulus::simd::detail
