#pragma once

#include "launch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace articulus::cuda::detail
{

    enum class LaunchRegime
    {
        ThreadPerItem,
        WarpPerItem,
        BlockPerItem,
    };

    // Cached device attributes used by the runtime regime selector.
    struct DeviceExecInfo
    {
        int sm_count { 0 };
        std::size_t default_smem_per_block { 48 * 1024 };
        std::size_t max_smem_per_block { 48 * 1024 };
    };

    inline const DeviceExecInfo& device_exec_info()
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        static DeviceExecInfo cache[16] { };
        static bool initialized[16] { };
        const int slot = (device >= 0 && device < 16) ? device : 0;
        if (!initialized[slot]) {
            DeviceExecInfo info;
            int sm_count = 0;
            int default_smem = 0;
            int optin_smem = 0;
            check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device),
                "cudaDeviceGetAttribute SM count");
            check(cudaDeviceGetAttribute(&default_smem, cudaDevAttrMaxSharedMemoryPerBlock, device),
                "cudaDeviceGetAttribute default shared memory");
            if (cudaDeviceGetAttribute(
                    &optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)
                != cudaSuccess) {
                cudaGetLastError();
                optin_smem = default_smem;
            }
            info.sm_count = std::max(1, sm_count);
            info.default_smem_per_block = static_cast<std::size_t>(std::max(0, default_smem));
            info.max_smem_per_block
                = static_cast<std::size_t>(std::max(default_smem, optin_smem));
            cache[slot] = info;
            initialized[slot] = true;
        }
        return cache[slot];
    }

    // Optional runtime override via ARTICULUS_CUDA_REGIME={auto,thread,warp,block}
    // (queried once; zero overhead in steady state).
    inline int regime_override_mode()
    {
        static const int mode = []() -> int {
            const char* env = std::getenv("ARTICULUS_CUDA_REGIME");
            if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0) {
                return 0; // auto
            }
            if (std::strcmp(env, "thread") == 0) {
                return 1; // ThreadPerItem
            }
            if (std::strcmp(env, "warp") == 0) {
                return 2; // WarpPerItem
            }
            if (std::strcmp(env, "block") == 0) {
                return 3; // BlockPerItem
            }
            return 0;
        }();
        return mode;
    }

    // Select execution regime in O(1) (~5 ns).
    // `thread_regime_batch_multiplier`: switch to ThreadPerItem once batch_size >= sm_count * mult.
    inline LaunchRegime select_regime(int batch_size, int num_bodies, int max_level_width,
        std::size_t smem_per_robot, int thread_regime_batch_multiplier = 16)
    {
        (void)max_level_width;
        const auto& info = device_exec_info();
        const bool smem_fits = smem_per_robot <= info.max_smem_per_block;
        const int ov = regime_override_mode();
        if (ov == 1) {
            return LaunchRegime::ThreadPerItem;
        }
        if (ov == 2) {
            return smem_fits ? LaunchRegime::WarpPerItem : LaunchRegime::ThreadPerItem;
        }
        if (ov == 3) {
            return smem_fits ? LaunchRegime::BlockPerItem : LaunchRegime::ThreadPerItem;
        }

        if (batch_size <= 0 || num_bodies < 4 || !smem_fits) {
            return LaunchRegime::ThreadPerItem;
        }
        if (batch_size >= info.sm_count * thread_regime_batch_multiplier) {
            return LaunchRegime::ThreadPerItem;
        }
        if (num_bodies <= 24) {
            return LaunchRegime::WarpPerItem;
        }
        return LaunchRegime::BlockPerItem;
    }

    template <class Kernel>
    inline void ensure_dynamic_smem_limit(Kernel kernel, std::size_t smem_bytes)
    {
        const auto& info = device_exec_info();
        if (smem_bytes > info.default_smem_per_block) {
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(smem_bytes)),
                "cudaFuncSetAttribute max dynamic shared memory");
        }
    }

    // Launch helper for WarpPerItem kernels: packs 1..4 warps (robots) per block
    // depending on batch size, SM count, and per-robot shared memory.
    template <class Kernel, class... Args>
    inline void launch_warp_per_item(int batch_size, std::size_t smem_per_robot, Kernel kernel,
        cudaStream_t stream, const char* error_message, Args&&... args)
    {
        if (batch_size <= 0) {
            return;
        }
        const auto& info = device_exec_info();
        const int smem_cap = smem_per_robot > 0
            ? std::max(1, static_cast<int>(info.max_smem_per_block / smem_per_robot))
            : 4;
        int warps_per_block = 1;
        if (batch_size > info.sm_count * 2) {
            warps_per_block = std::min(4, smem_cap);
        } else if (batch_size > info.sm_count) {
            warps_per_block = std::min(2, smem_cap);
        }
        warps_per_block = std::min(warps_per_block, batch_size);
        const int blocks = (batch_size + warps_per_block - 1) / warps_per_block;
        const int threads = warps_per_block * warp_size;
        const std::size_t smem = static_cast<std::size_t>(warps_per_block) * smem_per_robot;
        ensure_dynamic_smem_limit(kernel, smem);
        kernel<<<blocks, threads, smem, stream>>>(std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

    // Launch helper for BlockPerItem kernels: 1 block (64 or 128 threads) per robot.
    template <class Kernel, class... Args>
    inline void launch_block_per_item(int batch_size, int threads_per_block,
        std::size_t smem_per_robot, Kernel kernel, cudaStream_t stream, const char* error_message,
        Args&&... args)
    {
        if (batch_size <= 0) {
            return;
        }
        ensure_dynamic_smem_limit(kernel, smem_per_robot);
        kernel<<<batch_size, threads_per_block, smem_per_robot, stream>>>(
            std::forward<Args>(args)...);
        check(cudaGetLastError(), error_message);
    }

    // -------------------------------------------------------------------------
    // Device-side execution policies (WarpExec & BlockExec)
    // -------------------------------------------------------------------------

    struct WarpExec
    {
        static constexpr bool is_serial = false;
        static constexpr int team_size = 32;
        int lane;

        __device__ __forceinline__ WarpExec()
            : lane(static_cast<int>(threadIdx.x & 31u))
        {
        }

        __device__ __forceinline__ int stride() const { return 32; }
        __device__ __forceinline__ bool is_leader() const { return lane == 0; }
        __device__ __forceinline__ void sync() const { __syncwarp(); }
        __device__ __forceinline__ bool any_true(bool predicate) const
        {
            return __any_sync(0xffffffffu, predicate ? 1 : 0) != 0;
        }

        __device__ __forceinline__ int robot_in_block() const
        {
            return static_cast<int>(threadIdx.x >> 5);
        }

        __device__ __forceinline__ int robots_per_block() const
        {
            return static_cast<int>(blockDim.x >> 5);
        }

        __device__ __forceinline__ int env_index() const
        {
            return static_cast<int>(blockIdx.x) * robots_per_block() + robot_in_block();
        }

        template <class Fn> __device__ __forceinline__ void par_for(int count, Fn&& fn) const
        {
            for (int i = lane; i < count; i += 32) {
                fn(i);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_fwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 0; level < levels; ++level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += 32) {
                    fn(nodes[idx]);
                }
                __syncwarp();
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_fwd_from_level1(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 1; level < levels; ++level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += 32) {
                    fn(nodes[idx]);
                }
                __syncwarp();
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void for_each_level_fwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 0; level < levels; ++level) {
                fn(offsets[level], offsets[level + 1], nodes);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void for_each_level_bwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                fn(offsets[level], offsets[level + 1], nodes);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_bwd_levels(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += 32) {
                    fn(nodes[idx]);
                }
                __syncwarp();
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        __device__ __forceinline__ void dag_bwd_colored(
            const Context& ctx, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            const std::int32_t* const level_color_offsets = sched->bwd_level_color_offsets;
            const std::int32_t* const color_offsets = sched->bwd_color_offsets;
            const std::int32_t* const color_nodes = sched->bwd_color_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += 32) {
                    level_fn(nodes[idx]);
                }
                const int c_begin = level_color_offsets[level];
                const int c_end = level_color_offsets[level + 1];
                for (int c = c_begin; c < c_end; ++c) {
                    const int n_begin = color_offsets[c];
                    const int n_end = color_offsets[c + 1];
                    for (int idx = n_begin + lane; idx < n_end; idx += 32) {
                        scatter_fn(color_nodes[idx]);
                    }
                    __syncwarp();
                }
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        __device__ __forceinline__ bool dag_bwd_checked(
            const Context& ctx, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            const std::int32_t* const level_color_offsets = sched->bwd_level_color_offsets;
            const std::int32_t* const color_offsets = sched->bwd_color_offsets;
            const std::int32_t* const color_nodes = sched->bwd_color_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                bool failed = false;
                for (int idx = begin + lane; idx < end; idx += 32) {
                    if (!level_fn(nodes[idx])) {
                        failed = true;
                    }
                }
                if (any_true(failed)) {
                    return false;
                }
                __syncwarp();
                const int c_begin = level_color_offsets[level];
                const int c_end = level_color_offsets[level + 1];
                for (int c = c_begin; c < c_end; ++c) {
                    const int n_begin = color_offsets[c];
                    const int n_end = color_offsets[c + 1];
                    for (int idx = n_begin + lane; idx < n_end; idx += 32) {
                        scatter_fn(color_nodes[idx]);
                    }
                    __syncwarp();
                }
            }
            return true;
        }
    };

    struct BlockExec
    {
        static constexpr bool is_serial = false;
        int lane;
        int team_stride;

        __device__ __forceinline__ BlockExec()
            : lane(static_cast<int>(threadIdx.x))
            , team_stride(static_cast<int>(blockDim.x))
        {
        }

        __device__ __forceinline__ int stride() const { return team_stride; }
        __device__ __forceinline__ bool is_leader() const { return lane == 0; }
        __device__ __forceinline__ void sync() const { __syncthreads(); }
        __device__ __forceinline__ bool any_true(bool predicate) const
        {
            return __syncthreads_or(predicate ? 1 : 0) != 0;
        }

        __device__ __forceinline__ int robot_in_block() const { return 0; }
        __device__ __forceinline__ int robots_per_block() const { return 1; }
        __device__ __forceinline__ int env_index() const { return static_cast<int>(blockIdx.x); }

        template <class Fn> __device__ __forceinline__ void par_for(int count, Fn&& fn) const
        {
            for (int i = lane; i < count; i += team_stride) {
                fn(i);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_fwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 0; level < levels; ++level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += team_stride) {
                    fn(nodes[idx]);
                }
                __syncthreads();
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_fwd_from_level1(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 1; level < levels; ++level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += team_stride) {
                    fn(nodes[idx]);
                }
                __syncthreads();
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void for_each_level_fwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = 0; level < levels; ++level) {
                fn(offsets[level], offsets[level + 1], nodes);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void for_each_level_bwd(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                fn(offsets[level], offsets[level + 1], nodes);
            }
        }

        template <class Context, class Fn>
        __device__ __forceinline__ void dag_bwd_levels(const Context& ctx, Fn&& fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += team_stride) {
                    fn(nodes[idx]);
                }
                __syncthreads();
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        __device__ __forceinline__ void dag_bwd_colored(
            const Context& ctx, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            const std::int32_t* const level_color_offsets = sched->bwd_level_color_offsets;
            const std::int32_t* const color_offsets = sched->bwd_color_offsets;
            const std::int32_t* const color_nodes = sched->bwd_color_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                for (int idx = begin + lane; idx < end; idx += team_stride) {
                    level_fn(nodes[idx]);
                }
                const int c_begin = level_color_offsets[level];
                const int c_end = level_color_offsets[level + 1];
                for (int c = c_begin; c < c_end; ++c) {
                    const int n_begin = color_offsets[c];
                    const int n_end = color_offsets[c + 1];
                    for (int idx = n_begin + lane; idx < n_end; idx += team_stride) {
                        scatter_fn(color_nodes[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        __device__ __forceinline__ bool dag_bwd_checked(
            const Context& ctx, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            const auto* const sched = ctx.workspace.tree_schedule;
            const int levels = sched->num_levels;
            const std::int32_t* const offsets = sched->level_offsets;
            const std::int32_t* const nodes = sched->level_nodes;
            const std::int32_t* const level_color_offsets = sched->bwd_level_color_offsets;
            const std::int32_t* const color_offsets = sched->bwd_color_offsets;
            const std::int32_t* const color_nodes = sched->bwd_color_nodes;
            for (int level = levels - 1; level >= 0; --level) {
                const int begin = offsets[level];
                const int end = offsets[level + 1];
                bool failed = false;
                for (int idx = begin + lane; idx < end; idx += team_stride) {
                    if (!level_fn(nodes[idx])) {
                        failed = true;
                    }
                }
                if (any_true(failed)) {
                    return false;
                }
                const int c_begin = level_color_offsets[level];
                const int c_end = level_color_offsets[level + 1];
                for (int c = c_begin; c < c_end; ++c) {
                    const int n_begin = color_offsets[c];
                    const int n_end = color_offsets[c + 1];
                    for (int idx = n_begin + lane; idx < n_end; idx += team_stride) {
                        scatter_fn(color_nodes[idx]);
                    }
                    __syncthreads();
                }
            }
            return true;
        }
    };

    __host__ __device__ constexpr std::size_t align16(std::size_t bytes)
    {
        return (bytes + 15u) & ~static_cast<std::size_t>(15u);
    }

} // namespace articulus::cuda::detail
