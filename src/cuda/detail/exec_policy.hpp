#pragma once

#include "launch.hpp"

#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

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

    inline DeviceExecInfo query_device_exec_info(int device)
    {
        DeviceExecInfo info;
        int sm_count = 0;
        int default_smem = 0;
        int optin_smem = 0;
        check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute SM count");
        check(cudaDeviceGetAttribute(&default_smem, cudaDevAttrMaxSharedMemoryPerBlock, device),
            "cudaDeviceGetAttribute default shared memory");
        if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)
            != cudaSuccess) {
            cudaGetLastError();
            optin_smem = default_smem;
        }
        info.sm_count = std::max(1, sm_count);
        info.default_smem_per_block = static_cast<std::size_t>(std::max(0, default_smem));
        info.max_smem_per_block = static_cast<std::size_t>(std::max(default_smem, optin_smem));
        return info;
    }

    inline DeviceExecInfo device_exec_info()
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        static constexpr int max_cached_devices = 16;
        if (device < 0 || device >= max_cached_devices) {
            return query_device_exec_info(device);
        }
        static DeviceExecInfo cache[max_cached_devices] { };
        static std::once_flag flags[max_cached_devices];
        std::call_once(
            flags[device], [device]() { cache[device] = query_device_exec_info(device); });
        return cache[device];
    }

    // Per-(device, kernel) shared-memory attribute cache: avoids calling
    // cudaFuncSetAttribute on every B=1 launch and accounts for static __shared__.
    struct KernelSmemCacheEntry
    {
        bool has_static_smem { false };
        std::size_t static_smem { 0 };
        std::size_t max_dynamic_set { 0 };
    };

    struct KernelCacheKey
    {
        int device;
        const void* kernel;

        bool operator==(const KernelCacheKey& other) const
        {
            return device == other.device && kernel == other.kernel;
        }
    };

    struct KernelCacheKeyHash
    {
        std::size_t operator()(const KernelCacheKey& k) const noexcept
        {
            const std::size_t h1 = std::hash<int> { }(k.device);
            const std::size_t h2 = std::hash<const void*> { }(k.kernel);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    inline std::mutex& kernel_smem_cache_mutex()
    {
        static std::mutex m;
        return m;
    }

    inline std::unordered_map<KernelCacheKey, KernelSmemCacheEntry, KernelCacheKeyHash>&
    kernel_smem_cache()
    {
        static std::unordered_map<KernelCacheKey, KernelSmemCacheEntry, KernelCacheKeyHash> map;
        return map;
    }

    template <class Kernel> inline std::size_t kernel_static_smem(Kernel kernel)
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        const KernelCacheKey key { device, reinterpret_cast<const void*>(kernel) };
        std::lock_guard<std::mutex> lock(kernel_smem_cache_mutex());
        auto& entry = kernel_smem_cache()[key];
        if (!entry.has_static_smem) {
            cudaFuncAttributes attrs { };
            check(cudaFuncGetAttributes(&attrs, kernel), "cudaFuncGetAttributes");
            entry.static_smem = attrs.sharedSizeBytes;
            entry.has_static_smem = true;
        }
        return entry.static_smem;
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

    // Centralized cooperative-regime tuning table:
    //   mult:          switch to ThreadPerItem once batch_size >= sm_count * mult
    //   block_threads: threads per block when BlockPerItem is selected
    enum class RegimeOp
    {
        rnea,
        aba,
        crba,
        minv,
        rnea_derivatives,
        aba_derivatives,
        rnea_jvp,
        aba_jvp,
        rnea_vjp,
        aba_vjp,
        rnea_state,
        aba_factors,
        mass_matvec,
        inverse_mass_matvec,
        mass_matvec_vjp,
        inverse_mass_matvec_vjp,
        coriolis_matrix,
        nonlinear_effects,
        centroidal_map,
        kinematics,
        jacobians,
        frame_kinematics,
        center_of_mass,
        jacobian_time_derivative,
        constrained_recursive,
        parameter_regressor,
        step,
    };

    struct RegimeTuning
    {
        int mult { 16 };
        int block_threads { 64 };
    };

    inline RegimeTuning regime_tuning(
        RegimeOp op, bool is_double, int count, bool has_contacts = false)
    {
        int mult = 16;
        int block_threads = count > 64 ? 128 : 64;
        switch (op) {
        case RegimeOp::rnea:
            mult = is_double ? (count <= 16 ? 6 : 12) : (count <= 12 ? 24 : 80);
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeOp::aba:
            mult = is_double ? (count <= 16 ? 1 : 8) : (count <= 32 ? 10 : 80);
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeOp::crba:
            mult = is_double ? (count <= 16 ? 6 : 20) : (count <= 12 ? 24 : 80);
            block_threads = count > 32 ? 128 : 64;
            break;
        case RegimeOp::minv:
            mult = is_double ? (count <= 16 ? 8 : 12) : (count <= 32 ? 128 : 48);
            block_threads = count > 32 ? 128 : 64;
            break;
        case RegimeOp::rnea_derivatives:
            mult = is_double ? (count <= 16 ? 10 : 14) : 128;
            block_threads = count > 32 ? 128 : 64;
            break;
        case RegimeOp::aba_derivatives:
            mult = is_double ? (count <= 16 ? 10 : 24) : 128;
            block_threads = count > 32 ? 128 : 64;
            break;
        case RegimeOp::rnea_jvp:
        case RegimeOp::rnea_vjp:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 16 : 44);
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeOp::aba_jvp:
        case RegimeOp::aba_vjp:
            mult = is_double
                ? (count <= 12 ? 2 : (count <= 24 ? 6 : 8))
                : (count <= 12 ? 4 : (count <= 24 ? 7 : (count <= 36 ? 6 : 44)));
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeOp::rnea_state:
        case RegimeOp::mass_matvec_vjp:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 16 : 24);
            break;
        case RegimeOp::aba_factors:
            mult = is_double ? (count <= 12 ? 2 : 8)
                             : (count <= 12 ? 4 : (count <= 36 ? 12 : 24));
            break;
        case RegimeOp::mass_matvec:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 12 : 48);
            break;
        case RegimeOp::inverse_mass_matvec:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 8 : 24);
            break;
        case RegimeOp::constrained_recursive:
            mult = is_double ? (count <= 12 ? 4 : 6) : (count <= 12 ? 8 : 12);
            break;
        case RegimeOp::inverse_mass_matvec_vjp:
            mult = is_double
                ? (count <= 12 ? 2 : (count <= 24 ? 6 : 8))
                : (count <= 12 ? 4 : (count <= 24 ? 7 : (count <= 36 ? 6 : 44)));
            break;
        case RegimeOp::coriolis_matrix:
            mult = is_double ? (count <= 16 ? 8 : 16) : (count <= 12 ? 16 : 48);
            break;
        case RegimeOp::nonlinear_effects:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 16 : 48);
            break;
        case RegimeOp::centroidal_map:
            mult = is_double ? (count <= 12 ? 4 : 12) : (count <= 12 ? 16 : 48);
            break;
        case RegimeOp::kinematics:
        case RegimeOp::jacobians:
        case RegimeOp::frame_kinematics:
        case RegimeOp::center_of_mass:
        case RegimeOp::jacobian_time_derivative:
            mult = is_double ? (count <= 12 ? 4 : 12) : (count <= 12 ? 8 : 16);
            break;
        case RegimeOp::parameter_regressor:
            mult = is_double ? (count <= 12 ? 4 : 8) : (count <= 12 ? 12 : 24);
            break;
        case RegimeOp::step:
            mult = is_double ? 8 : 24;
            break;
        }
        return { mult, block_threads };
    }

    // Select execution regime in O(1).
    // Honors explicit `config.regime` first, then `ARTICULUS_CUDA_REGIME` when
    // `config.regime == automatic` (and treats `block_scratch == false` under
    // `automatic` as opting out of shared-memory cooperative regimes).
    inline LaunchRegime select_regime(const LaunchConfig& config, int batch_size, int num_bodies,
        std::size_t smem_per_robot, int thread_regime_batch_multiplier = 16,
        std::size_t static_smem = 0)
    {
        const auto info = device_exec_info();
        const bool smem_fits = (smem_per_robot + static_smem) <= info.max_smem_per_block;

        if (config.regime == LaunchConfig::Regime::thread) {
            return LaunchRegime::ThreadPerItem;
        }
        if (config.regime == LaunchConfig::Regime::warp) {
            return smem_fits ? LaunchRegime::WarpPerItem : LaunchRegime::ThreadPerItem;
        }
        if (config.regime == LaunchConfig::Regime::block) {
            return smem_fits ? LaunchRegime::BlockPerItem : LaunchRegime::ThreadPerItem;
        }

        if (!config.block_scratch) {
            return LaunchRegime::ThreadPerItem;
        }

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
        const auto info = device_exec_info();
        if (smem_bytes <= info.default_smem_per_block) {
            return;
        }
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        const KernelCacheKey key { device, reinterpret_cast<const void*>(kernel) };
        std::lock_guard<std::mutex> lock(kernel_smem_cache_mutex());
        auto& entry = kernel_smem_cache()[key];
        if (smem_bytes > entry.max_dynamic_set) {
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(smem_bytes)),
                "cudaFuncSetAttribute max dynamic shared memory");
            entry.max_dynamic_set = smem_bytes;
        }
    }

    // Launch helper for WarpPerItem kernels: packs 1..4 warps (robots) per block
    // depending on batch size, SM count, and per-robot shared memory (including static smem).
    template <class Kernel, class... Args>
    inline void launch_warp_per_item(int batch_size, std::size_t smem_per_robot, Kernel kernel,
        cudaStream_t stream, const char* error_message, Args&&... args)
    {
        if (batch_size <= 0) {
            return;
        }
        const auto info = device_exec_info();
        const std::size_t static_smem = kernel_static_smem(kernel);
        const std::size_t avail_smem = info.max_smem_per_block > static_smem
            ? (info.max_smem_per_block - static_smem)
            : 0;
        const int smem_cap = smem_per_robot > 0
            ? std::max(1, static_cast<int>(avail_smem / smem_per_robot))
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
                // Color 0 is an exact prefix of level_nodes[begin..) (see TreeSchedule),
                // so each lane scatters the exact color-0 bodies it just computed in level_fn
                // without an extra barrier; colors c >= 1 sit behind color c - 1's __syncwarp().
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
                // Color 0 is an exact prefix of level_nodes[begin..) (see TreeSchedule),
                // so each lane scatters the exact color-0 bodies it just computed in level_fn
                // without an extra barrier; colors c >= 1 sit behind color c - 1's __syncthreads().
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
