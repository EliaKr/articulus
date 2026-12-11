#pragma once

#include <articulus/batch/cuda/batch.hpp>

#include "batch_access.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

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

    // launch_kernel below for a kernel declared with
    // __launch_bounds__(max_block_size): a larger launch_config() block size is
    // clamped to it (0: no bound).
    template <class T, class Kernel, class... Args>
    void launch_bounded_kernel(const Batch<T>& batch, int max_block_size, Kernel kernel,
        int& automatic_threads_cache, cudaStream_t stream, const char* error_message,
        Args&&... args)
    {
        if (batch.batch_size() <= 0) {
            return; // a grid of zero blocks is an invalid configuration
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (automatic_threads_cache == 0) {
                automatic_threads_cache = automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = automatic_threads_cache;
        }
        if (max_block_size > 0) {
            block_size = std::min(block_size, max_block_size);
        }
        const int blocks = blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

    // Compute capability (major * 10 + minor) of the current device, cached per
    // Batch.
    inline int cached_compute_capability(int& cache)
    {
        if (cache < 0) {
            int device = 0;
            check(cudaGetDevice(&device), "cudaGetDevice");
            int major = 0;
            int minor = 0;
            check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                "cudaDeviceGetAttribute compute capability");
            check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                "cudaDeviceGetAttribute compute capability");
            cache = major * 10 + minor;
        }
        return cache;
    }

    // Block size (batch.launch_config(), falling back to
    // automatic_threads_per_block and automatic_threads_cache when set to
    // LaunchConfig::automatic), grid size (blocks_for), launch, and error check, in
    // one call. automatic_threads_cache is a caller-owned cache (normally one of
    // Batch<T>'s private automatic_*_threads_ fields, passed by the friend wrapper
    // function that has access to it) so the occupancy query runs at most once per
    // Batch instance.
    template <class T, class Kernel, class... Args>
    void launch_kernel(const Batch<T>& batch, Kernel kernel, int& automatic_threads_cache,
        cudaStream_t stream, const char* error_message, Args&&... args)
    {
        launch_bounded_kernel(batch, 0, kernel, automatic_threads_cache, stream, error_message,
            std::forward<Args>(args)...);
    }

    // Same launch/error-check combinator as above, for internal kernels launched
    // with a fixed block size instead of a Batch's launch_config()/occupancy policy
    // (e.g. the mimic-tree expand/project kernels, which have no Batch to read a
    // policy or cache from).
    template <class Kernel, class... Args>
    void launch_kernel(int batch_size, int block_size, Kernel kernel, cudaStream_t stream,
        const char* error_message, Args&&... args)
    {
        if (batch_size <= 0) {
            return; // a grid of zero blocks is an invalid configuration
        }
        kernel<<<blocks_for(batch_size, block_size), block_size, 0, stream>>>(
            std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

} // namespace articulus::cuda::detail
