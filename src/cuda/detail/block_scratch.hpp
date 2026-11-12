#pragma once

#include "launch.hpp"
#include "scratch_arrays.hpp"

#include <articulus/batch/batch.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace articulus::cuda::detail
{

    // Small-batch kernels keep each robot's per-body scratch in its block's shared memory instead
    // of the workspace: one robot per thread, robot r of the block at lane r of every array (the
    // contexts' ScratchArrays). One thread walking its tree through global memory waits on every
    // access; the batch is small, so shared memory only has to hold a few robots per block.
    //
    // The arrays are the transforms (Xup), the motions and forces (v, a, c, f), the
    // articulated-body quantities (inertia, bias, U, u, D factor, D^-1), and optionally the JVP
    // tangents and VJP cotangents. A kernel may use them only if no later kernel reads them from
    // the workspace: ABA and its JVP/VJP leave nothing behind (their wrappers invalidate the
    // computed state).
    template <class T> struct BlockScratch
    {
        bool tangents { false }; // jvp_tangent_velocity/acceleration/force
        bool cotangents { false }; // vjp_force/velocity/acceleration_cotangent

        __host__ __device__ static constexpr std::size_t aligned(std::size_t bytes)
        {
            return (bytes + 15) / 16 * 16;
        }

        // Shared memory per robot of the block, in bytes.
        __host__ __device__ std::size_t bytes_per_robot(int bodies) const
        {
            const std::size_t n = static_cast<std::size_t>(bodies);
            std::size_t total = aligned(n * sizeof(SpatialTransform<T>))
                + 3 * aligned(n * sizeof(SpatialMotion<T>)) + aligned(n * sizeof(SpatialForce<T>))
                + aligned(n * sizeof(SpatialMatrix6<T>)) + aligned(n * sizeof(SpatialForce<T>))
                + aligned(6 * n * sizeof(SpatialForce<T>)) + aligned(6 * n * sizeof(T))
                + aligned(36 * n * sizeof(T)) + aligned(n * sizeof(T));
            if (tangents) {
                total += 2 * aligned(n * sizeof(SpatialMotion<T>))
                    + aligned(n * sizeof(SpatialForce<T>));
            }
            if (cotangents) {
                total += aligned(n * sizeof(SpatialMotion<T>))
                    + 2 * aligned(n * sizeof(SpatialForce<T>));
            }
            return total;
        }

        // The block's arrays, carved from `base` (bytes_per_robot(bodies) for every thread of the
        // block), this thread at lane threadIdx.x; the other arrays stay the workspace's.
        __device__ ScratchArrays<T> carve(
            const BatchWorkspaceView<T>& workspace, unsigned char* base, int bodies) const
        {
            ScratchArrays<T> scratch = ScratchArrays<T>::of(workspace, 0);
            scratch.stride = static_cast<int>(blockDim.x);
            scratch.lane = static_cast<int>(threadIdx.x);
            const std::size_t entries = static_cast<std::size_t>(bodies) * blockDim.x;
            const auto take = [&](auto*& array, std::size_t count) {
                using Element = std::remove_reference_t<decltype(*array)>;
                array = reinterpret_cast<Element*>(base);
                base += aligned(count * entries * sizeof(Element));
            };
            take(scratch.Xup, 1);
            take(scratch.v, 1);
            take(scratch.a, 1);
            take(scratch.c, 1);
            take(scratch.f, 1);
            take(scratch.articulated_inertia, 1);
            take(scratch.articulated_bias, 1);
            take(scratch.articulated_U, 6);
            take(scratch.articulated_u, 6);
            take(scratch.articulated_D_factor, 36);
            take(scratch.articulated_D_inverse_scalar, 1);
            if (tangents) {
                take(scratch.jvp_tangent_velocity, 1);
                take(scratch.jvp_tangent_acceleration, 1);
                take(scratch.jvp_tangent_force, 1);
            }
            if (cotangents) {
                take(scratch.vjp_force_cotangent, 1);
                take(scratch.vjp_velocity_cotangent, 1);
                take(scratch.vjp_acceleration_cotangent, 1);
            }
            return scratch;
        }
    };

    // Robots per block for `kernel`'s block-scratch launch, or 0 for the workspace kernel. The
    // batch is spread one block per SM (robots per block: the next power of two of batch / SMs, so
    // robots share warps once there are more of them than SMs), as large as the device's opt-in
    // shared memory per block allows. Shared memory only pays while the whole batch is resident at
    // once: a second wave of blocks costs a whole second pass, where the workspace kernel keeps
    // many more robots in flight. Raises the kernel's dynamic shared memory limit to the device's
    // (once per Batch).
    template <class Kernel>
    int block_scratch_robots(Kernel kernel, int batch_size, std::size_t bytes_per_robot)
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        int multiprocessors = 0;
        check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute multiprocessors");
        int block_limit = 0;
        check(cudaDeviceGetAttribute(&block_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
            "cudaDeviceGetAttribute shared memory per block");
        int robots = 1;
        while (robots < 32 && robots * multiprocessors < batch_size) {
            robots *= 2;
        }
        while (robots > 1 && robots * bytes_per_robot > static_cast<std::size_t>(block_limit)) {
            robots /= 2;
        }
        robots = std::min(robots, batch_size);
        const std::size_t bytes = robots * bytes_per_robot;
        if (bytes > static_cast<std::size_t>(block_limit)) {
            return 0;
        }
        // The device's whole limit, not this block's bytes: the attribute belongs to the kernel,
        // and other batches (other models) launch it with other sizes.
        check(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, block_limit),
            "cudaFuncSetAttribute dynamic shared memory");
        int blocks_per_multiprocessor = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &blocks_per_multiprocessor, kernel, robots, bytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        return static_cast<long long>(blocks_per_multiprocessor) * multiprocessors * robots
                >= batch_size
            ? robots
            : 0;
    }

    // Launches kernel<<<blocks, robots, robots * bytes_per_robot>>>, one robot per thread.
    template <class Kernel, class... Args>
    void launch_block_scratch_kernel(int batch_size, int robots, std::size_t bytes_per_robot,
        Kernel kernel, cudaStream_t stream, const char* error_message, Args&&... args)
    {
        kernel<<<blocks_for(batch_size, robots), robots, robots * bytes_per_robot, stream>>>(
            std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

} // namespace articulus::cuda::detail
