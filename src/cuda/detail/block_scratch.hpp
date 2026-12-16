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

    // Per-block shared-memory scratch for ABA, ABA-JVP, and ABA-VJP kernels: one robot per thread,
    // robot r of the block at lane r of every array (the contexts' ScratchArrays). Compactly
    // indexes articulated_U and articulated_u by velocity coordinate (nv instead of 6 * njoints)
    // and articulated_D_factor only across multi-DoF joints (0 for 1-DoF-only models), omits arrays
    // a kernel never touches, aliases `a` onto `v` when their lifetimes do not overlap (ABA), and
    // overlays post-primal tangent/cotangent arrays onto the spent primal articulated_inertia and
    // articulated_bias region.
    //
    // A kernel may use BlockScratch only if no later kernel reads these arrays from the workspace:
    // ABA and its JVP/VJP leave nothing behind (their wrappers invalidate the computed state).
    template <class T> struct BlockScratch
    {
        bool tangents { false }; // aba_jvp: f + jvp_tangent_velocity/acceleration/force
        bool cotangents { false }; // aba_vjp: f + jvp_tangent_{a,f} + vjp_*_cotangent
        bool kept_factors { false }; // U, D_factor, D_inverse_scalar live in kept[], not here
        bool forward_only_factors { false }; // skips backward_aba: no articulated_inertia/bias

        __host__ __device__ static constexpr std::size_t aligned(std::size_t bytes)
        {
            return (bytes + 15) / 16 * 16;
        }

        // Exact dynamic shared memory for a block of `robots` threads, in bytes.
        __host__ __device__ std::size_t bytes_for_block(const ModelView<T>& model, int robots) const
        {
            const std::size_t n = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t d_size = static_cast<std::size_t>(model.multi_dof_d_factor_size);
            const std::size_t r = static_cast<std::size_t>(robots);
            const bool post_phase = tangents || cotangents;

            std::size_t total = aligned(n * r * sizeof(SpatialTransform<T>)) // Xup
                + (post_phase ? 2 * aligned(n * r * sizeof(SpatialMotion<T>)) : 0) // v, a
                + aligned(n * r * sizeof(SpatialMotion<T>)) // c
                + aligned(nv * r * sizeof(T)); // articulated_u
            if (!kept_factors) {
                total += aligned(nv * r * sizeof(SpatialForce<T>)) // articulated_U
                    + (d_size > 0 ? aligned(d_size * r * sizeof(T)) : 0) // articulated_D_factor
                    + aligned(n * r * sizeof(T)); // articulated_D_inverse_scalar
            }

            // Disjoint-lifetime overlay:
            // - Plain ABA (!post_phase): articulated_bias sits first, followed by
            //   articulated_inertia_sym (21 scalars/body). v (dead once initialize_aba finishes
            //   writing articulated_bias) and a (written only after backward_aba finishes) both
            //   overlay the start of articulated_inertia_sym (6 <= 21 scalars/body).
            // - JVP/VJP (post_phase): v and a stay live past backward_aba; post-primal f and
            //   tangent/cotangent arrays overlay the spent primal articulated_bias +
            //   articulated_inertia_sym region.
            std::size_t phase_a = 0;
            if (!forward_only_factors) {
                phase_a = aligned(n * r * sizeof(SpatialForce<T>)) // articulated_bias
                    + aligned(n * r * sizeof(SymmetricMatrix6<T>)); // articulated_inertia_sym
            }
            std::size_t phase_b = 0;
            if (post_phase) {
                phase_b += aligned(n * r * sizeof(SpatialForce<T>)); // f
                if (tangents && !cotangents) {
                    phase_b += 2 * aligned(n * r * sizeof(SpatialMotion<T>))
                        + aligned(n * r * sizeof(SpatialForce<T>));
                }
                if (cotangents) {
                    phase_b += 2 * aligned(n * r * sizeof(SpatialMotion<T>))
                        + 3 * aligned(n * r * sizeof(SpatialForce<T>));
                }
            }
            total += phase_a >= phase_b ? phase_a : phase_b;
            return total;
        }

        // The block's arrays, carved from `base` (bytes_for_block(model, robots) bytes) at
        // `lane` out of `robots`; untouched arrays stay pointed at the workspace.
        __device__ ScratchArrays<T> carve_for(const BatchWorkspaceView<T>& workspace,
            unsigned char* base, const ModelView<T>& model, int robots, int lane) const
        {
            ScratchArrays<T> scratch = ScratchArrays<T>::of(workspace, 0);
            scratch.stride = robots;
            scratch.lane = lane;
            scratch.world_transform = nullptr;
            scratch.world_subspace = nullptr;
            const std::size_t r = static_cast<std::size_t>(robots);
            const std::size_t n = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t d_size = static_cast<std::size_t>(model.multi_dof_d_factor_size);
            const bool post_phase = tangents || cotangents;

            const auto take = [](unsigned char*& cursor, auto*& array, std::size_t count) {
                using Element = std::remove_reference_t<decltype(*array)>;
                array = reinterpret_cast<Element*>(cursor);
                cursor += aligned(count * sizeof(Element));
            };
            take(base, scratch.Xup, n * r);
            if (post_phase) {
                take(base, scratch.v, n * r);
                take(base, scratch.a, n * r);
            }
            take(base, scratch.c, n * r);
            take(base, scratch.articulated_u, nv * r);
            if (!kept_factors) {
                take(base, scratch.articulated_U, nv * r);
                if (d_size > 0) {
                    take(base, scratch.articulated_D_factor, d_size * r);
                }
                take(base, scratch.articulated_D_inverse_scalar, n * r);
            }

            // Disjoint-lifetime overlay (see bytes_for_block).
            unsigned char* overlay = base;
            if (!forward_only_factors) {
                unsigned char* cursor = overlay;
                take(cursor, scratch.articulated_bias, n * r);
                if (!post_phase) {
                    scratch.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
                    scratch.a = scratch.v;
                }
                SymmetricMatrix6<T>* sym = nullptr;
                take(cursor, sym, n * r);
                scratch.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(sym);
            }
            if (post_phase) {
                unsigned char* cursor = overlay;
                take(cursor, scratch.f, n * r);
                if (tangents && !cotangents) {
                    take(cursor, scratch.jvp_tangent_velocity, n * r);
                    take(cursor, scratch.jvp_tangent_acceleration, n * r);
                    take(cursor, scratch.jvp_tangent_force, n * r);
                }
                if (cotangents) {
                    take(cursor, scratch.jvp_tangent_acceleration, n * r);
                    take(cursor, scratch.jvp_tangent_force, n * r);
                    take(cursor, scratch.vjp_force_cotangent, n * r);
                    take(cursor, scratch.vjp_velocity_cotangent, n * r);
                    take(cursor, scratch.vjp_acceleration_cotangent, n * r);
                }
            }
            return scratch;
        }

        // The block's arrays, carved from `base` (bytes_for_block(model, blockDim.x) bytes), this
        // thread at lane threadIdx.x; untouched arrays stay pointed at the workspace.
        __device__ ScratchArrays<T> carve(const BatchWorkspaceView<T>& workspace,
            unsigned char* base, const ModelView<T>& model) const
        {
            return carve_for(
                workspace, base, model, static_cast<int>(blockDim.x), static_cast<int>(threadIdx.x));
        }
    };

    // Robots per block for `kernel`'s block-scratch launch, or 0 for the workspace kernel.
    // Small batches fit in a single wave across the SMs; larger batches stay in shared memory
    // across multiple waves whenever each SM can keep enough robots resident (>= 16) that
    // avoiding global workspace L2/DRAM traffic outweighs lower occupancy than the workspace
    // kernel. Raises the kernel's dynamic shared memory limit to the device's (once per Batch).
    template <class T, class Kernel>
    int block_scratch_robots(
        Kernel kernel, int batch_size, const BlockScratch<T>& layout, const ModelView<T>& model)
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        int multiprocessors = 0;
        check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute multiprocessors");
        int block_limit = 0;
        check(cudaDeviceGetAttribute(&block_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
            "cudaDeviceGetAttribute shared memory per block");
        cudaFuncAttributes attrs { };
        check(cudaFuncGetAttributes(&attrs, kernel), "cudaFuncGetAttributes block scratch");
        const std::size_t static_shared = attrs.sharedSizeBytes;
        const std::size_t optin_bytes = static_cast<std::size_t>(block_limit);
        const std::size_t limit = optin_bytes > static_shared ? optin_bytes - static_shared : 0;
        if (layout.bytes_for_block(model, 1) > limit) {
            return 0;
        }
        int max_fit = std::min(32, batch_size);
        while (max_fit > 1 && layout.bytes_for_block(model, max_fit) > limit) {
            --max_fit;
        }
        int robots = 1;
        while (robots < max_fit && robots * multiprocessors < batch_size) {
            robots *= 2;
        }
        robots = std::min(robots, max_fit);
        const std::size_t bytes = layout.bytes_for_block(model, robots);
        // The device's whole dynamic limit, not this block's bytes: the attribute belongs to the
        // kernel, and other batches (other models) launch it with other sizes.
        check(cudaFuncSetAttribute(
                  kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(limit)),
            "cudaFuncSetAttribute dynamic shared memory");
        int blocks_per_multiprocessor = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &blocks_per_multiprocessor, kernel, robots, bytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        const int active_per_sm = blocks_per_multiprocessor * robots;
        // FP32 ABA/JVP/VJP is memory-traffic-bound at large batches (workspace scratch spills
        // L2), so multi-wave shared-memory execution pays whenever enough robots fit per SM
        // (>= 10 for ABA; >= 16 for the heavier JVP/VJP kernels). FP64 is compute-bound on
        // consumer GPUs and needs full-warp occupancy unless the whole batch fits in one wave.
        const int min_multi_wave
            = std::is_same_v<T, float> ? ((layout.tangents || layout.cotangents) ? 16 : 10) : 32;
        if (static_cast<long long>(active_per_sm) * multiprocessors >= batch_size
            || active_per_sm >= min_multi_wave) {
            return robots;
        }
        return 0;
    }

    // Launches kernel<<<blocks, robots, layout.bytes_for_block(model, robots)>>>, one robot per
    // thread.
    template <class T, class Kernel, class... Args>
    void launch_block_scratch_kernel(int batch_size, int robots, const BlockScratch<T>& layout,
        const ModelView<T>& model, Kernel kernel, cudaStream_t stream, const char* error_message,
        Args&&... args)
    {
        const std::size_t bytes = layout.bytes_for_block(model, robots);
        kernel<<<blocks_for(batch_size, robots), robots, bytes, stream>>>(
            std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

} // namespace articulus::cuda::detail
