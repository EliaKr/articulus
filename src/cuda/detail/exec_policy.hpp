#pragma once

#include "launch.hpp"

#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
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
        int fp32_to_fp64_ratio { 32 };
        int max_blocks_per_sm { 16 };
        std::size_t default_smem_per_block { 48 * 1024 };
        std::size_t max_smem_per_block { 48 * 1024 };
        std::size_t max_smem_per_sm { 96 * 1024 };
    };

    inline DeviceExecInfo query_device_exec_info(int device)
    {
        DeviceExecInfo info;
        int sm_count = 0;
        int default_smem = 0;
        int optin_smem = 0;
        int smem_per_sm = 0;
        int max_blocks = 16;
        int fp_ratio = 32;
        check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute SM count");
        check(cudaDeviceGetAttribute(&default_smem, cudaDevAttrMaxSharedMemoryPerBlock, device),
            "cudaDeviceGetAttribute default shared memory");
        if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)
            != cudaSuccess) {
            cudaGetLastError();
            optin_smem = default_smem;
        }
        if (cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device)
            != cudaSuccess) {
            cudaGetLastError();
            smem_per_sm = std::max(default_smem, optin_smem);
        }
        if (cudaDeviceGetAttribute(&max_blocks, cudaDevAttrMaxBlocksPerMultiprocessor, device)
            != cudaSuccess) {
            cudaGetLastError();
            max_blocks = 16;
        }
        if (cudaDeviceGetAttribute(&fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device)
            != cudaSuccess) {
            cudaGetLastError();
            fp_ratio = 32;
        }
        info.sm_count = std::max(1, sm_count);
        info.fp32_to_fp64_ratio = std::max(1, fp_ratio);
        info.max_blocks_per_sm = std::max(1, max_blocks);
        info.default_smem_per_block = static_cast<std::size_t>(std::max(0, default_smem));
        info.max_smem_per_block = static_cast<std::size_t>(std::max(default_smem, optin_smem));
        info.max_smem_per_sm = static_cast<std::size_t>(
            std::max(std::max(default_smem, optin_smem), smem_per_sm));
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

    struct KernelExecAttrs
    {
        std::size_t static_smem { 0 };
        std::size_t local_bytes { 0 };
        int num_regs { 0 };
        int active_warps_per_sm { 24 };
    };

    // Per-(device, kernel) attribute & occupancy cache: avoids repeated CUDA runtime
    // queries and accounts for static __shared__, local stack spills, and register occupancy.
    struct KernelSmemCacheEntry
    {
        bool has_attrs { false };
        KernelExecAttrs attrs { };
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

    template <class Kernel> inline KernelExecAttrs kernel_exec_attrs(Kernel kernel)
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        const KernelCacheKey key { device, reinterpret_cast<const void*>(kernel) };
        std::lock_guard<std::mutex> lock(kernel_smem_cache_mutex());
        auto& entry = kernel_smem_cache()[key];
        if (!entry.has_attrs) {
            cudaFuncAttributes attrs { };
            check(cudaFuncGetAttributes(&attrs, kernel), "cudaFuncGetAttributes");
            entry.attrs.static_smem = attrs.sharedSizeBytes;
            entry.attrs.local_bytes = attrs.localSizeBytes;
            entry.attrs.num_regs = attrs.numRegs;
            // Query register-limited occupancy at 128 threads/block (4 warps) so we never
            // hit the per-SM max-blocks cap on Ampere/Blackwell/Hopper.
            int active_blocks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel, 128, 0)
                    == cudaSuccess
                && active_blocks > 0) {
                entry.attrs.active_warps_per_sm = active_blocks * 4;
            } else {
                cudaGetLastError();
                entry.attrs.active_warps_per_sm = 24;
            }
            entry.has_attrs = true;
        }
        return entry.attrs;
    }

    template <class Kernel> inline std::size_t kernel_static_smem(Kernel kernel)
    {
        return kernel_exec_attrs(kernel).static_smem;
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

    // Algorithmic parallelism work class for hardware-derived regime selection:
    //   tree_sweep:     O(n) sequential tree sweeps (ABA, ABA-jvp/vjp/factors, Constrained-ABA)
    //   parallel_sweep: O(n) parallel/shallow sweeps (RNEA*, M/Minv-matvec*, kinematics, CMM, ...)
    //   dense_matrix:   O(n^2) matrix/derivative ops (CRBA, Minv, Coriolis, RNEA/ABA derivatives)
    enum class WorkClass
    {
        tree_sweep,
        parallel_sweep,
        dense_matrix,
    };

    inline int sanitize_cooperative_block_threads(int n) noexcept
    {
        if (n <= 0) {
            return 0;
        }
        const int rounded = ((n + warp_size - 1) / warp_size) * warp_size;
        return std::min(1024, std::max(warp_size, rounded));
    }

    inline constexpr int default_block_threads(WorkClass work_class, int count) noexcept
    {
        return (work_class == WorkClass::dense_matrix) ? (count > 32 ? 128 : 64)
                                                       : (count > 64 ? 128 : 64);
    }

    inline int effective_block_threads(const LaunchConfig& config, int default_threads) noexcept
    {
        if (config.cooperative_block_threads > 0) {
            return sanitize_cooperative_block_threads(config.cooperative_block_threads);
        }
        const int global_threads = default_regime_config().cooperative_block_threads;
        if (global_threads > 0) {
            return sanitize_cooperative_block_threads(global_threads);
        }
        return sanitize_cooperative_block_threads(default_threads);
    }

    inline int effective_block_threads(
        const LaunchConfig& config, WorkClass work_class, int count) noexcept
    {
        return effective_block_threads(config, default_block_threads(work_class, count));
    }

    // Choose between WarpPerItem (1 warp/robot, __syncwarp) and BlockPerItem
    // (block_threads/robot, __syncthreads) purely from measured hardware occupancy,
    // shared-memory capacity, work class, and kinematic tree dimensions.
    inline bool prefer_warp_cooperative(const LaunchConfig& config, WorkClass work_class,
        int num_bodies, int tree_num_levels, int batch_size, std::size_t smem_per_robot,
        const KernelExecAttrs& warp_attrs, const KernelExecAttrs& block_attrs)
    {
        const auto info = device_exec_info();
        const int block_threads = effective_block_threads(config, work_class, num_bodies);
        const int warps_per_block_regime = std::max(1, block_threads / warp_size);

        // Single-robot speedup estimate of BlockPerItem over WarpPerItem.
        const double flat_ratio
            = static_cast<double>((num_bodies + warp_size - 1) / warp_size)
            / static_cast<double>((num_bodies + block_threads - 1) / block_threads);
        const double tree_width
            = std::max(1.0, static_cast<double>(num_bodies) / std::max(1, tree_num_levels));
        const int tw_int = static_cast<int>(std::ceil(tree_width));
        const double tree_ratio
            = static_cast<double>((tw_int + warp_size - 1) / warp_size)
            / static_cast<double>((tw_int + block_threads - 1) / block_threads);

        double speedup_1r = 1.0;
        if (work_class == WorkClass::dense_matrix) {
            const double mat_ratio = static_cast<double>(num_bodies) * static_cast<double>(num_bodies)
                / static_cast<double>(warp_size * 16);
            speedup_1r = std::max(1.0, std::min(static_cast<double>(warps_per_block_regime), mat_ratio));
        } else if (work_class == WorkClass::parallel_sweep) {
            speedup_1r = 0.65 * flat_ratio + 0.35 * tree_ratio;
        } else {
            speedup_1r = 0.25 * flat_ratio + 0.75 * tree_ratio;
        }

        // Latency-bound batches (<= 2 robots per SM): optimize single-robot time.
        if (batch_size <= info.sm_count * 2) {
            return speedup_1r <= 1.05;
        }

        // Effective concurrent robots per SM for each cooperative regime.
        const std::size_t w_avail_blk = info.max_smem_per_block > warp_attrs.static_smem
            ? (info.max_smem_per_block - warp_attrs.static_smem)
            : 0;
        const int w_pack_cap = smem_per_robot > 0
            ? std::max(1, static_cast<int>(w_avail_blk / smem_per_robot))
            : 4;
        const int w_pack = std::min(4, w_pack_cap);
        const std::size_t w_smem_robot = smem_per_robot + warp_attrs.static_smem;
        const double w_smem_robots = (w_smem_robot > 0)
            ? std::max(1.0, static_cast<double>(info.max_smem_per_sm / w_smem_robot))
            : 64.0;
        const double warp_robots_per_sm = std::min(
            { static_cast<double>(std::max(1, warp_attrs.active_warps_per_sm)), w_smem_robots,
                static_cast<double>(info.max_blocks_per_sm * w_pack) });

        const std::size_t b_smem_robot = smem_per_robot + block_attrs.static_smem;
        const double b_smem_robots = (b_smem_robot > 0)
            ? std::max(1.0, static_cast<double>(info.max_smem_per_sm / b_smem_robot))
            : 64.0;
        const double block_robots_per_sm = std::min(
            { static_cast<double>(std::max(1, block_attrs.active_warps_per_sm))
                    / static_cast<double>(warps_per_block_regime),
                b_smem_robots, static_cast<double>(info.max_blocks_per_sm) });

        // Throughput-bound batches: compare robots/SM * single-robot speed.
        return warp_robots_per_sm >= block_robots_per_sm * speedup_1r;
    }

    // Select execution regime in O(1) given a cooperative-to-thread batch multiplier.
    // Precedence:
    //   1. Explicit per-Batch `config.regime` (thread/warp/block)
    //   2. Process-wide `default_regime_config().regime`
    //   3. `ARTICULUS_CUDA_REGIME` environment variable
    //   4. `block_scratch == false` -> ThreadPerItem
    //   5. Cooperative crossover: `config.cooperative_batch_limit` ->
    //      `default_regime_config().cooperative_batch_limit` -> `sm_count * mult`
    inline LaunchRegime select_regime_with_multiplier(const LaunchConfig& config, int batch_size,
        int num_bodies, std::size_t smem_per_robot, int thread_regime_batch_multiplier = 16,
        std::size_t static_smem = 0, bool use_warp = true)
    {
        const auto info = device_exec_info();
        const bool smem_fits = (smem_per_robot + static_smem) <= info.max_smem_per_block;

        const auto resolve_explicit = [&](LaunchConfig::Regime r) -> int {
            if (r == LaunchConfig::Regime::thread) {
                return 1;
            }
            if (r == LaunchConfig::Regime::warp) {
                return 2;
            }
            if (r == LaunchConfig::Regime::block) {
                return 3;
            }
            return 0;
        };

        const DefaultRegimeConfig global_cfg = default_regime_config();
        int forced = resolve_explicit(config.regime);
        if (forced == 0) {
            forced = resolve_explicit(global_cfg.regime);
        }
        if (forced == 0 && !config.block_scratch) {
            return LaunchRegime::ThreadPerItem;
        }
        if (forced == 0) {
            forced = regime_override_mode();
        }
        if (forced == 1) {
            return LaunchRegime::ThreadPerItem;
        }
        if (forced == 2) {
            return smem_fits ? LaunchRegime::WarpPerItem : LaunchRegime::ThreadPerItem;
        }
        if (forced == 3) {
            return smem_fits ? LaunchRegime::BlockPerItem : LaunchRegime::ThreadPerItem;
        }

        if (batch_size <= 0 || num_bodies < 4 || !smem_fits) {
            return LaunchRegime::ThreadPerItem;
        }
        const int batch_limit = config.cooperative_batch_limit > 0
            ? config.cooperative_batch_limit
            : (global_cfg.cooperative_batch_limit > 0
                      ? global_cfg.cooperative_batch_limit
                      : info.sm_count * thread_regime_batch_multiplier);
        if (batch_size >= batch_limit) {
            return LaunchRegime::ThreadPerItem;
        }
        return use_warp ? LaunchRegime::WarpPerItem : LaunchRegime::BlockPerItem;
    }

    // Hardware-derived cooperative crossover multiplier using cached kernel attributes
    // (register + shared-memory occupancy and local-memory stack spills), kinematic tree width
    // (n / tree_num_levels), and device FP64 ratio:
    //   mult = base[work_class] * occ * par(n, tree_width) * spill(c_loc, t_loc) * fp64
    inline int adaptive_regime_multiplier(WorkClass work_class, bool is_double, int count,
        int tree_num_levels, const KernelExecAttrs& coop_attrs,
        const KernelExecAttrs& thread_attrs, bool use_warp, bool is_constrained = false,
        bool has_contacts = false, std::size_t smem_per_robot = 0, int block_threads = warp_size)
    {
        const auto info = device_exec_info();
        const double elem_bytes = is_double ? 8.0 : 4.0;
        const double c_words = static_cast<double>(coop_attrs.local_bytes) / elem_bytes;
        const double t_words = static_cast<double>(thread_attrs.local_bytes) / elem_bytes;

        const double c_warps = static_cast<double>(std::max(1, coop_attrs.active_warps_per_sm));
        const double t_warps = static_cast<double>(std::max(4, thread_attrs.active_warps_per_sm));
        const int warps_per_robot = use_warp ? 1 : std::max(1, block_threads / warp_size);
        const std::size_t c_smem_robot = smem_per_robot + coop_attrs.static_smem;
        const double smem_warps = (c_smem_robot > 0)
            ? std::max(1.0, static_cast<double>(info.max_smem_per_sm / c_smem_robot))
                * static_cast<double>(warps_per_robot)
            : 64.0;
        const double eff_c_warps = std::min(c_warps, smem_warps);
        // Dense-matrix kernels (Minv, CRBA, ABA/RNEA derivatives) allocate large per-robot
        // shared-memory tiles, so shared-memory occupancy below 12 active warps/SM limits
        // throughput at large batches. Kernels that still fit >= 12 active warps/SM (e.g.
        // small-n RNEA/ABA derivatives) already hide latency and take no smem penalty.
        constexpr double smem_sat_warps = 12.0;
        const double smem_occ
            = (work_class == WorkClass::dense_matrix && eff_c_warps < smem_sat_warps)
            ? std::pow(eff_c_warps / c_warps, 0.55)
            : 1.0;
        const double occ = (c_warps / 24.0) * smem_occ * std::pow(24.0 / t_warps, 0.35);

        const double levels = static_cast<double>(std::max(1, tree_num_levels));
        const double tree_width = std::max(1.0, static_cast<double>(count) / levels);
        double par_factor = 1.0;
        if (work_class == WorkClass::dense_matrix) {
            // Dense nv x nv operators (Minv, CRBA, RNEA/ABA derivatives) expose O(n^2)
            // parallelism and eliminate global staging transposes even on serial chains,
            // so floor tree_width at 2.1 rather than penalizing serial chains down to 1.0.
            par_factor = std::pow(static_cast<double>(count) / 16.0, 0.72)
                * std::pow(std::max(tree_width, 2.1) / 2.5, 0.45);
        } else if (work_class == WorkClass::tree_sweep) {
            const double block_eff = use_warp ? 1.0 : 0.85;
            par_factor = block_eff * std::pow(tree_width / 2.5, 1.15)
                * std::pow(static_cast<double>(count) / 16.0, 0.55);
        } else {
            const double block_eff = use_warp ? 1.0 : 0.62;
            par_factor = block_eff * std::pow(tree_width / 2.5, 1.15)
                * std::pow(static_cast<double>(count) / 16.0, 0.38);
        }

        const double spill_denom = (work_class == WorkClass::tree_sweep) ? 45.0 : 65.0;
        const double spill = std::pow(1.0 + t_words / 140.0, 0.40)
            / std::pow(1.0 + c_words / spill_denom, 0.80);

        double base = 48.0;
        switch (work_class) {
        case WorkClass::tree_sweep:
            base = 29.0;
            break;
        case WorkClass::parallel_sweep:
            base = 48.0;
            break;
        case WorkClass::dense_matrix:
            base = 175.0;
            break;
        }

        const double fp64 = is_double
            ? std::pow(std::max(1.0, static_cast<double>(info.fp32_to_fp64_ratio) / 2.0), -0.40)
            : 1.0;

        int mult = static_cast<int>(std::lround(base * occ * par_factor * spill * fp64));
        if (is_constrained) {
            mult = std::min(mult, c_words < 64.0 ? 24 : 12);
            if (!is_double && tree_width >= 2.0) {
                mult = std::max(mult, 12);
            }
        }
        if (is_double && info.fp32_to_fp64_ratio > 4) {
            const int fp64_cap = (tree_width < 1.5)
                ? (work_class == WorkClass::dense_matrix ? 6 : 2)
                : (work_class == WorkClass::dense_matrix ? 16 : 12);
            mult = std::min(mult, fp64_cap);
        }
        if (has_contacts && mult > 24) {
            mult = 24;
        }
        const int floor_mult
            = (tree_width >= 2.0 && is_double) ? 5 : (tree_width >= 2.0 ? 3 : 2);
        return std::max(floor_mult, mult);
    }

    template <class WarpKernel, class BlockKernel, class ThreadKernel,
        std::enable_if_t<!std::is_same_v<std::decay_t<ThreadKernel>, bool>, int> = 0>
    inline LaunchRegime select_regime(const LaunchConfig& config, int batch_size,
        int num_bodies, int tree_num_levels, std::size_t smem_per_robot, WorkClass work_class,
        bool is_double, WarpKernel warp_kernel, BlockKernel block_kernel,
        ThreadKernel thread_kernel, bool has_contacts = false, bool is_constrained = false)
    {
        const KernelExecAttrs warp_attrs = kernel_exec_attrs(warp_kernel);
        const KernelExecAttrs block_attrs = kernel_exec_attrs(block_kernel);
        const bool use_warp = prefer_warp_cooperative(config, work_class, num_bodies,
            tree_num_levels, batch_size, smem_per_robot, warp_attrs, block_attrs);
        const KernelExecAttrs& coop_attrs = use_warp ? warp_attrs : block_attrs;
        const KernelExecAttrs thread_attrs = kernel_exec_attrs(thread_kernel);
        const int block_threads = effective_block_threads(config, work_class, num_bodies);
        const int mult = adaptive_regime_multiplier(work_class, is_double, num_bodies,
            tree_num_levels, coop_attrs, thread_attrs, use_warp, is_constrained, has_contacts,
            smem_per_robot, block_threads);
        return select_regime_with_multiplier(config, batch_size, num_bodies, smem_per_robot, mult,
            coop_attrs.static_smem, use_warp);
    }

    template <class WarpKernel, class BlockKernel>
    inline LaunchRegime select_regime(const LaunchConfig& config, int batch_size,
        int num_bodies, int tree_num_levels, std::size_t smem_per_robot, WorkClass work_class,
        bool is_double, WarpKernel warp_kernel, BlockKernel block_kernel,
        bool has_contacts = false, bool is_constrained = false)
    {
        const KernelExecAttrs warp_attrs = kernel_exec_attrs(warp_kernel);
        const KernelExecAttrs block_attrs = kernel_exec_attrs(block_kernel);
        const bool use_warp = prefer_warp_cooperative(config, work_class, num_bodies,
            tree_num_levels, batch_size, smem_per_robot, warp_attrs, block_attrs);
        const KernelExecAttrs& coop_attrs = use_warp ? warp_attrs : block_attrs;
        const KernelExecAttrs default_thread_attrs { };
        const int block_threads = effective_block_threads(config, work_class, num_bodies);
        const int mult = adaptive_regime_multiplier(work_class, is_double, num_bodies,
            tree_num_levels, coop_attrs, default_thread_attrs, use_warp, is_constrained,
            has_contacts, smem_per_robot, block_threads);
        return select_regime_with_multiplier(config, batch_size, num_bodies, smem_per_robot, mult,
            coop_attrs.static_smem, use_warp);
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
        threads_per_block = sanitize_cooperative_block_threads(threads_per_block);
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
