#pragma once

#include "launch.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace articulus::cuda::detail
{

    // Dense per-robot matrices (the RNEA/ABA derivatives, Coriolis) are written and read entry by
    // entry while one thread walks its robot's tree. Straight into the caller's robot-major arrays,
    // neighbouring threads touch addresses nv * nv entries apart and no access of a warp
    // coalesces. The kernels instead work in coordinate-major staging (entry e of robot r at
    // e * batch + r, DynamicsContext's CoordinateMajorMatrices) and stage_to_robot_major then
    // transposes the result into the caller's array, coalesced on both sides.
    inline constexpr int stage_tile = 32;
    inline constexpr int stage_tile_rows = 8;

    template <class T>
    __global__ void stage_to_robot_major_kernel(
        T* dst, const T* src, std::size_t entries, int batch)
    {
        __shared__ T tile[stage_tile][stage_tile + 1];
        const int robot0 = static_cast<int>(blockIdx.x) * stage_tile;
        const int robot = robot0 + static_cast<int>(threadIdx.x);
        const std::size_t entry_stride = static_cast<std::size_t>(gridDim.y) * stage_tile;
        for (std::size_t entry0 = static_cast<std::size_t>(blockIdx.y) * stage_tile;
            entry0 < entries; entry0 += entry_stride) {
            for (int row = static_cast<int>(threadIdx.y); row < stage_tile;
                row += stage_tile_rows) {
                const std::size_t entry = entry0 + row;
                if (robot < batch && entry < entries) {
                    tile[row][threadIdx.x] = src[entry * batch + robot];
                }
            }
            __syncthreads();
            const std::size_t entry = entry0 + threadIdx.x;
            for (int row = static_cast<int>(threadIdx.y); row < stage_tile;
                row += stage_tile_rows) {
                const int out_robot = robot0 + row;
                if (out_robot < batch && entry < entries) {
                    dst[static_cast<std::size_t>(out_robot) * entries + entry]
                        = tile[threadIdx.x][row];
                }
            }
            if (entry0 + entry_stride < entries) {
                __syncthreads();
            }
        }
    }

    template <class T>
    void stage_to_robot_major(
        T* dst, const T* src, std::size_t entries, int batch, cudaStream_t stream)
    {
        if (entries == 0 || batch == 0) {
            return;
        }
        const std::size_t entry_blocks = (entries + stage_tile - 1) / stage_tile;
        const unsigned y_blocks
            = static_cast<unsigned>(entry_blocks < 65535 ? entry_blocks : std::size_t { 65535 });
        const dim3 blocks(static_cast<unsigned>((batch + stage_tile - 1) / stage_tile), y_blocks);
        stage_to_robot_major_kernel<T>
            <<<blocks, dim3(stage_tile, stage_tile_rows), 0, stream>>>(dst, src, entries, batch);
        check(cudaGetLastError(), "staged matrix transpose launch");
    }

    // Whether CRBA and the inverse mass matrix write through the stage
    // (LaunchConfig::matrix_staging): automatically from a warp of robots, below which the
    // transpose launch costs more than the uncoalesced writes (measured 2-8% slower at 1-16 robots,
    // faster from 32 on most robots).
    inline constexpr int automatic_stage_min_batch = 32;

    template <class T> bool stage_matrices(const Batch<T>& batch)
    {
        switch (batch.launch_config().matrix_staging) {
        case MatrixStaging::staged:
            return true;
        case MatrixStaging::direct:
            return false;
        case MatrixStaging::automatic:
            break;
        }
        return batch.batch_size() >= automatic_stage_min_batch;
    }

    // One nv x nv matrix per robot of `batch`.
    template <class T>
    void stage_to_robot_major(const Batch<T>& batch, T* dst, const T* src, cudaStream_t stream)
    {
        const std::size_t nv = static_cast<std::size_t>(batch.model_view().nv);
        stage_to_robot_major(dst, src, nv * nv, batch.batch_size(), stream);
    }

} // namespace articulus::cuda::detail
