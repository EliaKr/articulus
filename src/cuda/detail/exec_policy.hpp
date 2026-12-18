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
        std::size_t default_smem_per_block { 48 * 1024 };
        std::size_t max_smem_per_block { 48 * 1024 };
    };

    inline DeviceExecInfo query_device_exec_info(int device)
    {
        DeviceExecInfo info;
        int sm_count = 0;
        int default_smem = 0;
        int optin_smem = 0;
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
        if (cudaDeviceGetAttribute(&fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device)
            != cudaSuccess) {
            cudaGetLastError();
            fp_ratio = 32;
        }
        info.sm_count = std::max(1, sm_count);
        info.fp32_to_fp64_ratio = std::max(1, fp_ratio);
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

    enum class RegimeTier
    {
        dense_matrix,
        primal,
        kinematics_and_light_ad,
        aba_and_heavy_ad,
        constrained,
    };

    inline constexpr RegimeTier classify_regime_op(RegimeOp op) noexcept
    {
        switch (op) {
        case RegimeOp::crba:
        case RegimeOp::minv:
        case RegimeOp::coriolis_matrix:
        case RegimeOp::rnea_derivatives:
        case RegimeOp::aba_derivatives:
            return RegimeTier::dense_matrix;
        case RegimeOp::rnea:
        case RegimeOp::nonlinear_effects:
        case RegimeOp::centroidal_map:
        case RegimeOp::mass_matvec:
            return RegimeTier::primal;
        case RegimeOp::rnea_jvp:
        case RegimeOp::rnea_vjp:
        case RegimeOp::rnea_state:
        case RegimeOp::mass_matvec_vjp:
        case RegimeOp::inverse_mass_matvec:
        case RegimeOp::inverse_mass_matvec_vjp:
        case RegimeOp::kinematics:
        case RegimeOp::jacobians:
        case RegimeOp::frame_kinematics:
        case RegimeOp::center_of_mass:
        case RegimeOp::jacobian_time_derivative:
        case RegimeOp::parameter_regressor:
        case RegimeOp::step:
            return RegimeTier::kinematics_and_light_ad;
        case RegimeOp::aba:
        case RegimeOp::aba_jvp:
        case RegimeOp::aba_vjp:
        case RegimeOp::aba_factors:
            return RegimeTier::aba_and_heavy_ad;
        case RegimeOp::constrained_recursive:
            return RegimeTier::constrained;
        }
        return RegimeTier::kinematics_and_light_ad;
    }

    inline int sanitize_cooperative_block_threads(int n) noexcept
    {
        if (n <= 0) {
            return 0;
        }
        const int rounded = ((n + warp_size - 1) / warp_size) * warp_size;
        return std::min(1024, std::max(warp_size, rounded));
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

    struct RegimeTuning
    {
        int mult { 16 };
        int block_threads { 64 };
    };

    inline RegimeTuning regime_tuning(RegimeOp op, bool is_double, int count,
        bool has_contacts = false, bool has_multi_dof = false)
    {
        // Consumer GPUs have 1:32..1:64 FP64:FP32 throughput so FP64 saturates
        // ThreadPerItem at much smaller batches; datacenter GPUs (ratio <= 4,
        // e.g. A100/H100) keep the wider FP32 cooperative range in FP64 too.
        // Multi-DoF (floating-base) models instantiate heavier 6x6 root kernels
        // whose cooperative crossover happens earlier than fixed-base models.
        const bool slow_fp64 = is_double && (device_exec_info().fp32_to_fp64_ratio > 4);
        const RegimeTier tier = classify_regime_op(op);

        int mult = 16;
        int block_threads = count > 64 ? 128 : 64;
        switch (tier) {
        case RegimeTier::dense_matrix:
            if (slow_fp64) {
                mult = count <= 16 ? 10 : 16;
            } else if (op == RegimeOp::crba && count <= 12) {
                mult = 24;
            } else if (op == RegimeOp::minv && count > 32) {
                mult = 48;
            } else {
                mult = (has_multi_dof && count <= 24 && op != RegimeOp::rnea_derivatives) ? 64
                                                                                          : 128;
            }
            block_threads = count > 32 ? 128 : 64;
            break;
        case RegimeTier::primal:
            mult = slow_fp64 ? (count <= 16 ? 6 : 14)
                             : (count <= 12 ? 20 : (count <= 36 ? 48 : 80));
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeTier::kinematics_and_light_ad:
            mult = slow_fp64
                ? (count <= 12 ? 4 : 8)
                : (count <= 12 ? 12 : (!has_multi_dof && count > 36 ? 44 : 24));
            if (!slow_fp64 && (op == RegimeOp::rnea_jvp || op == RegimeOp::rnea_vjp)
                && count > 12) {
                mult = has_contacts ? 24 : 44;
            } else if (!slow_fp64 && op == RegimeOp::inverse_mass_matvec_vjp
                && has_multi_dof && count > 12 && count <= 24) {
                mult = 16;
            }
            break;
        case RegimeTier::aba_and_heavy_ad:
            if (slow_fp64) {
                mult = count <= 12 ? 2 : (count <= 24 ? 6 : 8);
            } else if (has_multi_dof) {
                mult = count <= 12
                    ? 4
                    : (count <= 24 ? 7 : (count <= 36 ? 6 : (op == RegimeOp::aba ? 80 : 28)));
            } else {
                mult = count <= 12
                    ? 4
                    : (count <= 36 ? (op == RegimeOp::aba ? 12 : 24)
                                   : (op == RegimeOp::aba ? 80 : 44));
            }
            if (has_contacts && mult > 24) {
                mult = 24;
            }
            break;
        case RegimeTier::constrained:
            mult = slow_fp64
                ? (count <= 12 ? 4 : (has_multi_dof ? 6 : 8))
                : (count <= 12 ? 8 : (has_multi_dof ? 12 : 24));
            break;
        }
        return { mult, block_threads };
    }

    // Select execution regime in O(1).
    // Precedence:
    //   1. Explicit per-Batch `config.regime` (thread/warp/block)
    //   2. Process-wide `default_regime_config().regime`
    //   3. `ARTICULUS_CUDA_REGIME` environment variable
    //   4. `block_scratch == false` -> ThreadPerItem
    //   5. Cooperative crossover: `config.cooperative_batch_limit` ->
    //      `default_regime_config().cooperative_batch_limit` -> `sm_count * mult`
    inline LaunchRegime select_regime(const LaunchConfig& config, int batch_size, int num_bodies,
        std::size_t smem_per_robot, int thread_regime_batch_multiplier = 16,
        std::size_t static_smem = 0)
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
        if (num_bodies <= 24) {
            return LaunchRegime::WarpPerItem;
        }
        return LaunchRegime::BlockPerItem;
    }

    // Algorithmic parallelism work class for hardware-derived adaptive regime selection:
    //   tree_sweep:     O(n) sequential tree sweeps (ABA, ABA-jvp/vjp/factors, Constrained-ABA)
    //   parallel_sweep: O(n) parallel/shallow sweeps (RNEA*, M/Minv-matvec*, kinematics, CMM, ...)
    //   dense_matrix:   O(n^2) matrix/derivative ops (CRBA, Minv, Coriolis, RNEA/ABA derivatives)
    enum class WorkClass
    {
        tree_sweep,
        parallel_sweep,
        dense_matrix,
    };

    inline constexpr WorkClass classify_work_class(RegimeOp op) noexcept
    {
        switch (classify_regime_op(op)) {
        case RegimeTier::dense_matrix:
            return WorkClass::dense_matrix;
        case RegimeTier::primal:
        case RegimeTier::kinematics_and_light_ad:
            return WorkClass::parallel_sweep;
        case RegimeTier::aba_and_heavy_ad:
        case RegimeTier::constrained:
            return WorkClass::tree_sweep;
        }
        return WorkClass::parallel_sweep;
    }

    // Optional toggle via ARTICULUS_CUDA_REGIME_MODEL={table,adaptive} (default: table).
    inline bool use_adaptive_regime_model()
    {
        static const bool adaptive = []() -> bool {
            const char* env = std::getenv("ARTICULUS_CUDA_REGIME_MODEL");
            return env != nullptr && std::strcmp(env, "adaptive") == 0;
        }();
        return adaptive;
    }

    // Hardware-derived cooperative crossover multiplier using cached kernel attributes
    // (active cooperative robots/SM + relative local-memory stack spills) and device FP64 ratio:
    //   mult = robots_per_sm * base[work_class] * s_intra(count) * spill(c_loc, t_loc) * fp64
    inline int adaptive_regime_multiplier(WorkClass work_class, bool is_double, int count,
        const KernelExecAttrs& coop_attrs, std::size_t thread_local_bytes, int block_threads,
        bool has_contacts = false)
    {
        const auto info = device_exec_info();
        const double elem_bytes = is_double ? 8.0 : 4.0;
        const double c_words = static_cast<double>(coop_attrs.local_bytes) / elem_bytes;
        const double t_words = static_cast<double>(thread_local_bytes) / elem_bytes;

        const int warps_per_robot = (count <= 24) ? 1 : std::max(1, block_threads / warp_size);
        const double robots_per_sm
            = std::max(1.0, static_cast<double>(coop_attrs.active_warps_per_sm)
                                / static_cast<double>(warps_per_robot));

        const double max_s = (work_class == WorkClass::dense_matrix) ? 3.6 : 2.2;
        const double s_intra = std::min(
            max_s, std::pow(std::max(1.0, static_cast<double>(count) - 6.0) / 11.0, 0.78));

        const double spill = std::pow(1.0 + t_words / 160.0, 0.35) / (1.0 + c_words / 70.0);

        double base = 2.50;
        switch (work_class) {
        case WorkClass::tree_sweep:
            base = 1.40;
            break;
        case WorkClass::parallel_sweep:
            base = 2.50;
            break;
        case WorkClass::dense_matrix:
            base = 8.20;
            break;
        }

        const double fp64 = is_double
            ? std::pow(std::max(1.0, static_cast<double>(info.fp32_to_fp64_ratio) / 2.0), -0.45)
            : 1.0;

        int mult = static_cast<int>(std::lround(robots_per_sm * base * s_intra * spill * fp64));
        if (is_double && info.fp32_to_fp64_ratio > 4) {
            const int fp64_cap = (work_class == WorkClass::dense_matrix) ? 16 : 12;
            mult = std::min(mult, fp64_cap);
        }
        if (has_contacts && mult > 24) {
            mult = 24;
        }
        const int floor_mult = (count > 12) ? 3 : 2;
        return std::max(floor_mult, mult);
    }

    template <class WarpKernel, class BlockKernel, class ThreadKernel>
    inline LaunchRegime select_regime_adaptive(const LaunchConfig& config, int batch_size,
        int num_bodies, std::size_t smem_per_robot, RegimeOp op, bool is_double,
        WarpKernel warp_kernel, BlockKernel block_kernel, ThreadKernel thread_kernel,
        bool has_contacts = false, int table_mult = 16, int default_block_threads = 64)
    {
        const KernelExecAttrs coop_attrs = (num_bodies <= 24) ? kernel_exec_attrs(warp_kernel)
                                                              : kernel_exec_attrs(block_kernel);
        const std::size_t thread_local_bytes = kernel_exec_attrs(thread_kernel).local_bytes;
        const int block_threads = effective_block_threads(config, default_block_threads);
        const int mult = use_adaptive_regime_model()
            ? adaptive_regime_multiplier(classify_work_class(op), is_double, num_bodies,
                  coop_attrs, thread_local_bytes, block_threads, has_contacts)
            : table_mult;
        return select_regime(config, batch_size, num_bodies, smem_per_robot, mult,
            coop_attrs.static_smem);
    }

    template <class WarpKernel, class BlockKernel>
    inline LaunchRegime select_regime_adaptive(const LaunchConfig& config, int batch_size,
        int num_bodies, std::size_t smem_per_robot, RegimeOp op, bool is_double,
        WarpKernel warp_kernel, BlockKernel block_kernel, bool has_contacts = false,
        int table_mult = 16, int default_block_threads = 64)
    {
        const KernelExecAttrs coop_attrs = (num_bodies <= 24) ? kernel_exec_attrs(warp_kernel)
                                                              : kernel_exec_attrs(block_kernel);
        const int block_threads = effective_block_threads(config, default_block_threads);
        const int mult = use_adaptive_regime_model()
            ? adaptive_regime_multiplier(classify_work_class(op), is_double, num_bodies,
                  coop_attrs, 0, block_threads, has_contacts)
            : table_mult;
        return select_regime(config, batch_size, num_bodies, smem_per_robot, mult,
            coop_attrs.static_smem);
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
