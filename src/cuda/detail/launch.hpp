#pragma once

#include <cuda_runtime.h>

#include <algorithm>

namespace articulus::cuda::detail
{

    inline int blocks_for(int batch_size, int block_size)
    {
        return (batch_size + block_size - 1) / block_size;
    }

    inline constexpr int warp_size = 32;

    inline int round_up_to_warp(int value)
    {
        return ((value + warp_size - 1) / warp_size) * warp_size;
    }

    template <class Kernel> int automatic_threads_per_block(Kernel kernel, int batch_size)
    {
        int minimum_grid_size = 0;
        int occupancy_block_size = 0;
        check(cudaOccupancyMaxPotentialBlockSize(
                  &minimum_grid_size, &occupancy_block_size, kernel, 0, 0),
            "cudaOccupancyMaxPotentialBlockSize");
        if (occupancy_block_size <= 0) {
            throw std::runtime_error("CUDA occupancy returned an invalid block size");
        }
        if (batch_size <= 0 || minimum_grid_size <= 0) {
            return occupancy_block_size;
        }

        // The occupancy API assumes that the launch supplies at least
        // minGridSize blocks. With one thread per robot, a large occupancy
        // candidate can violate that assumption for a finite batch and leave
        // much of the device idle. Reduce the candidate until the current
        // batch can provide approximately the requested grid size, keeping
        // the result aligned to a full warp. Also avoid launching more than
        // one full warp per available small batch.
        const int grid_limited_block = std::max(
            warp_size, round_up_to_warp((batch_size + minimum_grid_size - 1) / minimum_grid_size));
        const int batch_limited_block = std::max(warp_size, round_up_to_warp(batch_size));
        return std::min(occupancy_block_size, std::min(grid_limited_block, batch_limited_block));
    }

} // namespace articulus::cuda::detail
