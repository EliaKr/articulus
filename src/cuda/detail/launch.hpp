#pragma once

#include <cuda_runtime.h>

namespace articulus::cuda::detail
{

    inline int blocks_for(int batch_size, int block_size)
    {
        return (batch_size + block_size - 1) / block_size;
    }

    template <class Kernel> int automatic_threads_per_block(Kernel kernel)
    {
        int minimum_grid_size = 0;
        int block_size = 0;
        check(cudaOccupancyMaxPotentialBlockSize(&minimum_grid_size, &block_size, kernel, 0, 0),
            "cudaOccupancyMaxPotentialBlockSize");
        if (block_size <= 0) {
            throw std::runtime_error("CUDA occupancy returned an invalid block size");
        }
        return block_size;
    }

} // namespace articulus::cuda::detail
