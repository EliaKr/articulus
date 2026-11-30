// Pure C++/CUDA single-operation benchmark for GRiD (zero Python/PyTorch overhead).
//
// Compiled once per (model variant, precision) against GRiD's generated `grid.cuh`:
//   nvcc -std=c++20 -O3 -ftz=true -prec-div=false -prec-sqrt=false --expt-relaxed-constexpr
//        -arch=native -DGRID_GPUERRCHK_NO_EXIT [-DGRID_BENCH_DOUBLE]
//        -I<grid_cache_dir> -I<GLASS> -I<GLASS>/src grid_single_op.cu -o grid_single_op
//
// Times device-resident `compute` with CUDA graphs + cudaEventRecord (matching
// benchmarks/cuda/common.cuh) and host-to-host `end-to-end` with pinned H2D/D2H + steady_clock.

#include "grid.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef GRID_BENCH_DOUBLE
using Scalar = double;
#else
using Scalar = float;
#endif

namespace
{

    constexpr int kNj = grid::NUM_JOINTS;
    constexpr int kNv = grid::NUM_VEL;
    constexpr int kNb = grid::NUM_BODIES;
    constexpr int kStride = 3 * kNj;

    void check_cuda(cudaError_t err, const char* what)
    {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
            std::exit(1);
        }
    }

    template <class T>
    __global__ void dense_sym_matvec_kernel(
        T* out, const T* mat, const T* vec, int batch, int nv, bool tri_only)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= batch) {
            return;
        }
        const T* M = mat + static_cast<std::size_t>(r) * nv * nv;
        const T* x = vec + static_cast<std::size_t>(r) * nv;
        T* y = out + static_cast<std::size_t>(r) * nv;
        for (int row = static_cast<int>(threadIdx.x); row < nv;
            row += static_cast<int>(blockDim.x)) {
            T acc = T(0);
            if (!tri_only) {
                const T* row_ptr = M + row * nv;
                for (int col = 0; col < nv; ++col) {
                    acc += row_ptr[col] * x[col];
                }
            } else {
                for (int col = 0; col < nv; ++col) {
                    const T entry = (row == col) ? M[row * nv + row]
                                                 : (M[row * nv + col] + M[col * nv + row]);
                    acc += entry * x[col];
                }
            }
            y[row] = acc;
        }
    }

    // GRiD stores [d/dq | d/dv] as two column-major (nv x nv) halves per robot:
    // J_q(row, col) = half0[col * nv + row], J_v(row, col) = half1[col * nv + row].
    // Therefore (J_q^T * bar)[col] = sum_row half0[col * nv + row] * bar[row].
    template <class T>
    __global__ void grad_vjp_kernel(
        T* q_bar, T* v_bar, const T* grad, const T* bar, int batch, int nv)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= batch) {
            return;
        }
        const std::size_t mat = static_cast<std::size_t>(nv) * nv;
        const T* half0 = grad + static_cast<std::size_t>(r) * 2 * mat;
        const T* half1 = half0 + mat;
        const T* b = bar + static_cast<std::size_t>(r) * nv;
        T* qb = q_bar + static_cast<std::size_t>(r) * nv;
        T* vb = v_bar + static_cast<std::size_t>(r) * nv;
        for (int col = static_cast<int>(threadIdx.x); col < nv;
            col += static_cast<int>(blockDim.x)) {
            const T* c0 = half0 + col * nv;
            const T* c1 = half1 + col * nv;
            T sq = T(0);
            T sv = T(0);
            for (int row = 0; row < nv; ++row) {
                const T br = b[row];
                sq += c0[row] * br;
                sv += c1[row] * br;
            }
            qb[col] = sq;
            vb[col] = sv;
        }
    }

    // Pack (q, v, u) into GRiD's interleaved d_q_qd_u buffer (stride = 3 * NUM_JOINTS).
    template <class T>
    __global__ void pack_state_kernel(
        T* q_qd_u, const T* q, const T* v, const T* u, int batch, int nj, int nv)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= batch) {
            return;
        }
        T* dst = q_qd_u + static_cast<std::size_t>(r) * 3 * nj;
        const int tid = static_cast<int>(threadIdx.x);
        const int nth = static_cast<int>(blockDim.x);
        if (q) {
            const T* src = q + static_cast<std::size_t>(r) * nj;
            for (int i = tid; i < nj; i += nth) {
                dst[i] = src[i];
            }
        }
        if (v) {
            const T* src = v + static_cast<std::size_t>(r) * nv;
            for (int i = tid; i < nv; i += nth) {
                dst[nj + i] = src[i];
            }
        }
        if (u) {
            const T* src = u + static_cast<std::size_t>(r) * nv;
            for (int i = tid; i < nv; i += nth) {
                dst[2 * nj + i] = src[i];
            }
        }
    }

    // Pack (nv)-wide acceleration rows into GRiD's (NUM_JOINTS)-pitched d_qdd buffer.
    template <class T>
    __global__ void pack_qdd_kernel(T* dst, const T* a, int batch, int nj, int nv)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= batch) {
            return;
        }
        T* out = dst + static_cast<std::size_t>(r) * nj;
        const T* src = a + static_cast<std::size_t>(r) * nv;
        for (int i = static_cast<int>(threadIdx.x); i < nv; i += static_cast<int>(blockDim.x)) {
            out[i] = src[i];
        }
    }

    struct BenchConfig
    {
        std::string inputs_path;
        std::string dump_dir;
        int robots = 1;
        int samples = 5;
        double sample_ms = 2.0;
        double warmup_ms = 10.0;
        double clock_ramp_ms = 200.0;
        std::vector<std::string> rows;
    };

    BenchConfig parse_args(int argc, char** argv)
    {
        BenchConfig cfg;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "missing value for %s\n", arg.c_str());
                    std::exit(2);
                }
                return argv[++i];
            };
            if (arg == "--inputs") {
                cfg.inputs_path = next();
            } else if (arg == "--dump-dir") {
                cfg.dump_dir = next();
            } else if (arg == "--robots") {
                cfg.robots = std::stoi(next());
            } else if (arg == "--samples") {
                cfg.samples = std::stoi(next());
            } else if (arg == "--sample-ms") {
                cfg.sample_ms = std::stod(next());
            } else if (arg == "--warmup-ms") {
                cfg.warmup_ms = std::stod(next());
            } else if (arg == "--clock-ramp-ms") {
                cfg.clock_ramp_ms = std::stod(next());
            } else if (arg == "--rows") {
                std::string list = next();
                std::size_t pos = 0;
                while (pos < list.size()) {
                    std::size_t comma = list.find(',', pos);
                    if (comma == std::string::npos) {
                        cfg.rows.push_back(list.substr(pos));
                        break;
                    }
                    cfg.rows.push_back(list.substr(pos, comma - pos));
                    pos = comma + 1;
                }
            } else {
                std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
                std::exit(2);
            }
        }
        if (cfg.rows.empty()) {
            cfg.rows = { "RNEA", "ABA", "CRBA", "Minv", "RNEA-deriv", "ABA-deriv", "AG", "CMM",
                "M-matvec", "Minv-matvec", "RNEA-vjp", "ABA-vjp" };
        }
        return cfg;
    }

    double median(std::vector<double>& values)
    {
        std::sort(values.begin(), values.end());
        const std::size_t n = values.size();
        if (n % 2 == 1) {
            return values[n / 2];
        }
        return 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    template <class LaunchFn>
    double time_device_compute(LaunchFn&& launch, cudaStream_t stream, const BenchConfig& cfg)
    {
        // Capture the launch sequence into a CUDA graph (matching GRiD's torch surface and
        // removing host launch latency for multi-kernel rows like M-matvec / VJPs).
        launch();
        check_cuda(cudaStreamSynchronize(stream), "warmup before capture");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool use_graph = false;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            launch();
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess) {
                if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                    use_graph = true;
                }
            }
            if (!use_graph) {
                cudaGetLastError();
                if (graph) {
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                }
            }
        } else {
            cudaGetLastError();
        }

        auto run_once = [&]() {
            if (use_graph) {
                check_cuda(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
            } else {
                launch();
            }
        };

        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        check_cuda(cudaEventCreate(&start), "event create");
        check_cuda(cudaEventCreate(&stop), "event create");

        auto measure_ns = [&](int calls) -> double {
            check_cuda(cudaEventRecord(start, stream), "event record start");
            for (int i = 0; i < calls; ++i) {
                run_once();
            }
            check_cuda(cudaEventRecord(stop, stream), "event record stop");
            check_cuda(cudaEventSynchronize(stop), "event sync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
            return static_cast<double>(ms) * 1e6;
        };

        // Clock-ramp + duration warmup.
        const double warm_ns = std::max(cfg.warmup_ms, cfg.clock_ramp_ms) * 1e6;
        double per_call = measure_ns(1);
        double elapsed = per_call;
        while (elapsed < warm_ns) {
            const double rem = warm_ns - elapsed;
            int step = std::max(1, static_cast<int>(std::llround(rem / std::max(per_call, 1.0))));
            step = std::min(step, std::max(1, static_cast<int>(5e7 / std::max(per_call, 1.0))));
            const double dt = measure_ns(step);
            elapsed += dt;
            per_call = dt / static_cast<double>(step);
        }

        const int calls = std::max(
            1, static_cast<int>(std::llround((cfg.sample_ms * 1e6) / std::max(per_call, 1.0))));
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(cfg.samples));
        for (int s = 0; s < cfg.samples; ++s) {
            samples.push_back(measure_ns(calls) / static_cast<double>(calls));
        }

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        if (exec) {
            cudaGraphExecDestroy(exec);
        }
        if (graph) {
            cudaGraphDestroy(graph);
        }
        return median(samples);
    }

    template <class Fn> double time_host_e2e(Fn&& fn, const BenchConfig& cfg)
    {
        using Clock = std::chrono::steady_clock;
        auto measure_ns = [&](int calls) -> double {
            const auto t0 = Clock::now();
            for (int i = 0; i < calls; ++i) {
                fn();
            }
            const auto t1 = Clock::now();
            return std::chrono::duration<double, std::nano>(t1 - t0).count();
        };

        fn();
        double per_call = measure_ns(1);
        const double warm_ns = cfg.warmup_ms * 1e6;
        double elapsed = per_call;
        while (elapsed < warm_ns) {
            const double rem = warm_ns - elapsed;
            int step = std::max(1, static_cast<int>(std::llround(rem / std::max(per_call, 1.0))));
            step = std::min(step, std::max(1, static_cast<int>(5e7 / std::max(per_call, 1.0))));
            const double dt = measure_ns(step);
            elapsed += dt;
            per_call = dt / static_cast<double>(step);
        }
        const int calls = std::max(
            1, static_cast<int>(std::llround((cfg.sample_ms * 1e6) / std::max(per_call, 1.0))));
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(cfg.samples));
        for (int s = 0; s < cfg.samples; ++s) {
            samples.push_back(measure_ns(calls) / static_cast<double>(calls));
        }
        return median(samples);
    }

    void dump_array(
        const std::string& dir, const std::string& name, const Scalar* host_ptr, std::size_t count)
    {
        if (dir.empty()) {
            return;
        }
        const std::string path = dir + "/" + name + ".bin";
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(host_ptr),
            static_cast<std::streamsize>(count * sizeof(Scalar)));
    }

} // namespace

int main(int argc, char** argv)
{
    const BenchConfig cfg = parse_args(argc, argv);
    const int batch = cfg.robots;
    const Scalar gravity = static_cast<Scalar>(-9.81);

    // Initialize GRiD kernel attributes for dynamic shared memory > 48 KB.
    const char* failed_op = nullptr;
    auto init_attr = [&](cudaError_t e, const char* name) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "GRiD init_attr failed (%s / %s): %s\n", name,
                failed_op ? failed_op : "?", cudaGetErrorString(e));
            std::exit(1);
        }
    };
    init_attr(grid::init_grid_kernel_attr_inverse_dynamics_checked<Scalar>(&failed_op), "id");
    init_attr(grid::init_grid_kernel_attr_aba_checked<Scalar>(&failed_op), "aba");
    init_attr(grid::init_grid_kernel_attr_crba_checked<Scalar>(&failed_op), "crba");
    init_attr(grid::init_grid_kernel_attr_minv_checked<Scalar>(&failed_op), "minv");
    init_attr(
        grid::init_grid_kernel_attr_inverse_dynamics_gradient_checked<Scalar>(&failed_op), "idg");
    init_attr(
        grid::init_grid_kernel_attr_forward_dynamics_gradient_checked<Scalar>(&failed_op), "fdg");
    init_attr(grid::init_grid_kernel_attr_ccrba_checked<Scalar>(&failed_op), "ccrba");

    grid::robotModel<Scalar>* d_robot = grid::init_robotModel<Scalar>();
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "stream create");

    // Workspace: size slots to fit comfortably in VRAM (matching grid::init_gridData).
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    const std::size_t ws_per_slot = grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<Scalar>();
    int ws_slots = batch;
    if (ws_per_slot > 0) {
        // Reserve ~50% of free memory for workspace slots (leaving ample room for outputs).
        const std::size_t max_slots = std::max<std::size_t>(1, (free_bytes / 2) / ws_per_slot);
        ws_slots
            = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(batch), max_slots));
    }
    unsigned char* d_workspace = nullptr;
    if (ws_per_slot > 0) {
        check_cuda(cudaMalloc(&d_workspace, static_cast<std::size_t>(ws_slots) * ws_per_slot),
            "alloc workspace");
    }

    auto grid_dim = [&]() -> dim3 {
        const int blocks = std::max(1, std::min(batch, ws_slots));
        return dim3(static_cast<unsigned>(blocks), 1, 1);
    };

    // Host pinned inputs & device inputs.
    const std::size_t sz_q = static_cast<std::size_t>(batch) * kNj;
    const std::size_t sz_v = static_cast<std::size_t>(batch) * kNv;
    const std::size_t sz_q_qd_u = static_cast<std::size_t>(batch) * kStride;
    const std::size_t sz_mat = static_cast<std::size_t>(batch) * kNv * kNv;
    const std::size_t sz_grad = 2 * sz_mat;
    const std::size_t sz_ccrba = static_cast<std::size_t>(batch) * (6 * kNv + 6);
    const std::size_t sz_fext = static_cast<std::size_t>(batch) * 6 * kNb;

    Scalar *h_q = nullptr, *h_v = nullptr, *h_a = nullptr, *h_tau = nullptr, *h_d = nullptr;
    check_cuda(cudaMallocHost(&h_q, sz_q * sizeof(Scalar)), "h_q");
    check_cuda(cudaMallocHost(&h_v, sz_v * sizeof(Scalar)), "h_v");
    check_cuda(cudaMallocHost(&h_a, sz_v * sizeof(Scalar)), "h_a");
    check_cuda(cudaMallocHost(&h_tau, sz_v * sizeof(Scalar)), "h_tau");
    check_cuda(cudaMallocHost(&h_d, sz_v * sizeof(Scalar)), "h_d");

    if (!cfg.inputs_path.empty()) {
        std::ifstream in(cfg.inputs_path, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "failed to open inputs: %s\n", cfg.inputs_path.c_str());
            return 1;
        }
        in.read(reinterpret_cast<char*>(h_q), static_cast<std::streamsize>(sz_q * sizeof(Scalar)));
        in.read(reinterpret_cast<char*>(h_v), static_cast<std::streamsize>(sz_v * sizeof(Scalar)));
        in.read(reinterpret_cast<char*>(h_a), static_cast<std::streamsize>(sz_v * sizeof(Scalar)));
        in.read(
            reinterpret_cast<char*>(h_tau), static_cast<std::streamsize>(sz_v * sizeof(Scalar)));
        in.read(reinterpret_cast<char*>(h_d), static_cast<std::streamsize>(sz_v * sizeof(Scalar)));
    } else {
        std::memset(h_q, 0, sz_q * sizeof(Scalar));
        std::memset(h_v, 0, sz_v * sizeof(Scalar));
        std::memset(h_a, 0, sz_v * sizeof(Scalar));
        std::memset(h_tau, 0, sz_v * sizeof(Scalar));
        std::memset(h_d, 0, sz_v * sizeof(Scalar));
    }

    Scalar *d_q = nullptr, *d_v = nullptr, *d_a = nullptr, *d_tau = nullptr, *d_d = nullptr;
    Scalar *d_q_qd_u = nullptr, *d_qdd_pitched = nullptr, *d_fext = nullptr;
    Scalar *d_vec = nullptr, *d_vec2 = nullptr, *d_vec3 = nullptr;
    Scalar *d_mat = nullptr, *d_grad = nullptr, *d_ccrba = nullptr;
    check_cuda(cudaMalloc(&d_q, sz_q * sizeof(Scalar)), "d_q");
    check_cuda(cudaMalloc(&d_v, sz_v * sizeof(Scalar)), "d_v");
    check_cuda(cudaMalloc(&d_a, sz_v * sizeof(Scalar)), "d_a");
    check_cuda(cudaMalloc(&d_tau, sz_v * sizeof(Scalar)), "d_tau");
    check_cuda(cudaMalloc(&d_d, sz_v * sizeof(Scalar)), "d_d");
    check_cuda(cudaMalloc(&d_q_qd_u, sz_q_qd_u * sizeof(Scalar)), "d_q_qd_u");
    check_cuda(cudaMalloc(&d_qdd_pitched, sz_q * sizeof(Scalar)), "d_qdd_pitched");
    check_cuda(cudaMalloc(&d_fext, sz_fext * sizeof(Scalar)), "d_fext");
    check_cuda(cudaMalloc(&d_vec, sz_q * sizeof(Scalar)), "d_vec");
    check_cuda(cudaMalloc(&d_vec2, sz_v * sizeof(Scalar)), "d_vec2");
    check_cuda(cudaMalloc(&d_vec3, sz_v * sizeof(Scalar)), "d_vec3");
    check_cuda(cudaMalloc(&d_mat, sz_mat * sizeof(Scalar)), "d_mat");
    check_cuda(cudaMalloc(&d_grad, sz_grad * sizeof(Scalar)), "d_grad");
    check_cuda(cudaMalloc(&d_ccrba, sz_ccrba * sizeof(Scalar)), "d_ccrba");

    Scalar* h_out = nullptr;
    const std::size_t max_out = std::max({ sz_grad, sz_ccrba, 3 * sz_v });
    check_cuda(cudaMallocHost(&h_out, max_out * sizeof(Scalar)), "h_out");

    check_cuda(cudaMemset(d_fext, 0, sz_fext * sizeof(Scalar)), "zero fext");
    check_cuda(cudaMemset(d_q_qd_u, 0, sz_q_qd_u * sizeof(Scalar)), "zero q_qd_u");
    check_cuda(cudaMemset(d_qdd_pitched, 0, sz_q * sizeof(Scalar)), "zero qdd");

    check_cuda(cudaMemcpy(d_q, h_q, sz_q * sizeof(Scalar), cudaMemcpyHostToDevice), "copy q");
    check_cuda(cudaMemcpy(d_v, h_v, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice), "copy v");
    check_cuda(cudaMemcpy(d_a, h_a, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice), "copy a");
    check_cuda(cudaMemcpy(d_tau, h_tau, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice), "copy tau");
    check_cuda(cudaMemcpy(d_d, h_d, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice), "copy d");

    const dim3 pack_grid(static_cast<unsigned>(batch), 1, 1);
    const dim3 pack_threads(64, 1, 1);
    pack_state_kernel<<<pack_grid, pack_threads, 0, stream>>>(
        d_q_qd_u, d_q, d_v, d_tau, batch, kNj, kNv);
    pack_qdd_kernel<<<pack_grid, pack_threads, 0, stream>>>(d_qdd_pitched, d_a, batch, kNj, kNv);
    check_cuda(cudaStreamSynchronize(stream), "initial pack");

    // Precompute clamped launch thread counts for each kernel.
    constexpr int kTierId = grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS>::TIER;
    constexpr int kTierAba = grid::launch_cfg<grid::GRID_ALGO_ABA>::TIER;
    constexpr int kTierCrba = grid::launch_cfg<grid::GRID_ALGO_CRBA>::TIER;
    constexpr int kTierMinv = grid::launch_cfg<grid::GRID_ALGO_MINV>::TIER;
    constexpr int kTierIdg = grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS_GRADIENT>::TIER;
    constexpr int kTierFdg = grid::launch_cfg<grid::GRID_ALGO_FORWARD_DYNAMICS_GRADIENT>::TIER;
    constexpr int kTierCcrba = grid::launch_cfg<grid::GRID_ALGO_CCRBA>::TIER;

    using IdFn = void (*)(Scalar*, const Scalar*, int, const Scalar*, Scalar*,
        const grid::robotModel<Scalar>*, Scalar, int);
    using IdgFn = void (*)(Scalar*, unsigned char*, const Scalar*, int, const Scalar*, Scalar*,
        const grid::robotModel<Scalar>*, Scalar, int);
    using FdgFn = void (*)(Scalar*, unsigned char*, const Scalar*, int, Scalar*,
        const grid::robotModel<Scalar>*, Scalar, int);

    const dim3 th_id = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(
            static_cast<IdFn>(grid::inverse_dynamics_kernel<Scalar, kTierId>)),
        dim3(grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS>::THREADS, 1, 1));
    const dim3 th_aba = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(grid::aba_kernel<Scalar, kTierAba>),
        dim3(grid::launch_cfg<grid::GRID_ALGO_ABA>::THREADS, 1, 1));
    const dim3 th_crba = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(grid::crba_kernel<Scalar, kTierCrba>),
        dim3(grid::launch_cfg<grid::GRID_ALGO_CRBA>::THREADS, 1, 1));
    const dim3 th_minv = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(grid::minv_kernel<Scalar, kTierMinv>),
        dim3(grid::launch_cfg<grid::GRID_ALGO_MINV>::THREADS, 1, 1));
    const dim3 th_idg = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(
            static_cast<IdgFn>(grid::inverse_dynamics_gradient_kernel<Scalar, kTierIdg>)),
        dim3(grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS_GRADIENT>::THREADS, 1, 1));
    const dim3 th_fdg = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(
            static_cast<FdgFn>(grid::forward_dynamics_gradient_kernel<Scalar, kTierFdg>)),
        dim3(grid::launch_cfg<grid::GRID_ALGO_FORWARD_DYNAMICS_GRADIENT>::THREADS, 1, 1));
    const dim3 th_ccrba = grid::grid_host_clamp_threads(
        reinterpret_cast<const void*>(grid::ccrba_kernel<Scalar, kTierCcrba>),
        dim3(grid::launch_cfg<grid::GRID_ALGO_CCRBA>::THREADS, 1, 1));

    const std::size_t smem_id = grid::INVERSE_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<Scalar>();
    const std::size_t smem_aba = grid::ABA_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierAba>();
    const std::size_t smem_crba = grid::CRBA_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierCrba>();
    const std::size_t smem_minv = grid::MINV_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierMinv>();
    const std::size_t smem_idg
        = grid::INVERSE_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierIdg>();
    const std::size_t smem_fdg
        = grid::FORWARD_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierFdg>();
    const std::size_t smem_ccrba = grid::CCRBA_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierCcrba>();

    const dim3 gdim = grid_dim();
    const dim3 vec_grid(static_cast<unsigned>(batch), 1, 1);
    const dim3 vec_threads(static_cast<unsigned>(std::min(256, ((kNv + 31) / 32) * 32)), 1, 1);

    auto launch_rnea = [&]() {
        grid::inverse_dynamics_kernel<Scalar, kTierId><<<gdim, th_id, smem_id, stream>>>(
            d_vec, d_q_qd_u, kStride, d_qdd_pitched, d_fext, d_robot, gravity, batch);
    };
    auto launch_aba = [&]() {
        grid::aba_kernel<Scalar, kTierAba><<<gdim, th_aba, smem_aba, stream>>>(
            d_vec, d_workspace, d_q_qd_u, kStride, d_fext, d_robot, gravity, batch);
    };
    auto launch_crba = [&]() {
        grid::crba_kernel<Scalar, kTierCrba><<<gdim, th_crba, smem_crba, stream>>>(
            d_mat, d_workspace, d_q_qd_u, kStride, d_robot, gravity, batch);
    };
    auto launch_minv = [&]() {
        grid::minv_kernel<Scalar, kTierMinv><<<gdim, th_minv, smem_minv, stream>>>(
            d_mat, d_workspace, d_q_qd_u, kStride, d_robot, batch);
    };
    auto launch_rnea_deriv = [&]() {
        grid::inverse_dynamics_gradient_kernel<Scalar, kTierIdg>
            <<<gdim, th_idg, smem_idg, stream>>>(d_grad, d_workspace, d_q_qd_u, kStride,
                d_qdd_pitched, d_fext, d_robot, gravity, batch);
    };
    auto launch_aba_deriv = [&]() {
        grid::forward_dynamics_gradient_kernel<Scalar, kTierFdg>
            <<<gdim, th_fdg, smem_fdg, stream>>>(
                d_grad, d_workspace, d_q_qd_u, kStride, d_fext, d_robot, gravity, batch);
    };
    auto launch_ccrba = [&]() {
        grid::ccrba_kernel<Scalar, kTierCcrba><<<gdim, th_ccrba, smem_ccrba, stream>>>(
            d_ccrba, d_workspace, d_q_qd_u, kStride, d_robot, batch);
    };
    auto launch_m_matvec = [&]() {
        launch_crba();
        dense_sym_matvec_kernel<<<vec_grid, vec_threads, 0, stream>>>(
            d_vec, d_mat, d_d, batch, kNv, false);
    };
    auto launch_minv_matvec = [&]() {
        launch_minv();
        dense_sym_matvec_kernel<<<vec_grid, vec_threads, 0, stream>>>(
            d_vec, d_mat, d_d, batch, kNv, true);
    };
    auto launch_rnea_vjp = [&]() {
        launch_rnea_deriv();
        grad_vjp_kernel<<<vec_grid, vec_threads, 0, stream>>>(
            d_vec, d_vec2, d_grad, d_d, batch, kNv);
    };
    auto launch_aba_vjp = [&]() {
        launch_aba_deriv();
        grad_vjp_kernel<<<vec_grid, vec_threads, 0, stream>>>(
            d_vec, d_vec2, d_grad, d_d, batch, kNv);
        launch_minv();
        dense_sym_matvec_kernel<<<vec_grid, vec_threads, 0, stream>>>(
            d_vec3, d_mat, d_d, batch, kNv, true);
    };

    auto run_row = [&](const std::string& row, auto&& launch, auto&& e2e_fn, const Scalar* d_check,
                       std::size_t check_count) {
        // Compute (device-resident, CUDA graph + cudaEventRecord).
        const double comp_ns = time_device_compute(launch, stream, cfg);
        std::printf("ROW %s compute %.6f\n", row.c_str(), comp_ns);
        std::fflush(stdout);

        if (!cfg.dump_dir.empty()) {
            launch();
            check_cuda(cudaMemcpyAsync(h_out, d_check, check_count * sizeof(Scalar),
                           cudaMemcpyDeviceToHost, stream),
                "dump memcpy");
            check_cuda(cudaStreamSynchronize(stream), "dump sync");
            dump_array(cfg.dump_dir, row, h_out, check_count);
        }

        // End-to-end (pinned H2D -> kernel -> pinned D2H -> sync).
        const double e2e_ns = time_host_e2e(e2e_fn, cfg);
        std::printf("ROW %s end-to-end %.6f\n", row.c_str(), e2e_ns);
        std::fflush(stdout);
    };

    const Scalar* kNull = nullptr;
    auto upload_qva = [&]() {
        check_cuda(cudaMemcpyAsync(d_q, h_q, sz_q * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d q");
        check_cuda(cudaMemcpyAsync(d_v, h_v, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d v");
        check_cuda(cudaMemcpyAsync(d_a, h_a, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d a");
        pack_state_kernel<Scalar>
            <<<pack_grid, pack_threads, 0, stream>>>(d_q_qd_u, d_q, d_v, kNull, batch, kNj, kNv);
        pack_qdd_kernel<Scalar>
            <<<pack_grid, pack_threads, 0, stream>>>(d_qdd_pitched, d_a, batch, kNj, kNv);
    };
    auto upload_qvt = [&]() {
        check_cuda(cudaMemcpyAsync(d_q, h_q, sz_q * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d q");
        check_cuda(cudaMemcpyAsync(d_v, h_v, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d v");
        check_cuda(
            cudaMemcpyAsync(d_tau, h_tau, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d tau");
        pack_state_kernel<Scalar>
            <<<pack_grid, pack_threads, 0, stream>>>(d_q_qd_u, d_q, d_v, d_tau, batch, kNj, kNv);
    };
    auto upload_q = [&]() {
        check_cuda(cudaMemcpyAsync(d_q, h_q, sz_q * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d q");
        pack_state_kernel<Scalar>
            <<<pack_grid, pack_threads, 0, stream>>>(d_q_qd_u, d_q, kNull, kNull, batch, kNj, kNv);
    };
    auto upload_qv = [&]() {
        check_cuda(cudaMemcpyAsync(d_q, h_q, sz_q * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d q");
        check_cuda(cudaMemcpyAsync(d_v, h_v, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d v");
        pack_state_kernel<Scalar>
            <<<pack_grid, pack_threads, 0, stream>>>(d_q_qd_u, d_q, d_v, kNull, batch, kNj, kNv);
    };
    auto upload_d = [&]() {
        check_cuda(cudaMemcpyAsync(d_d, h_d, sz_v * sizeof(Scalar), cudaMemcpyHostToDevice, stream),
            "h2d d");
    };
    auto download_sync = [&](const Scalar* src, std::size_t count) {
        check_cuda(
            cudaMemcpyAsync(h_out, src, count * sizeof(Scalar), cudaMemcpyDeviceToHost, stream),
            "d2h");
        check_cuda(cudaStreamSynchronize(stream), "e2e sync");
    };

    for (const std::string& row : cfg.rows) {
        if (row == "RNEA") {
            run_row(
                row, launch_rnea,
                [&]() {
                    upload_qva();
                    launch_rnea();
                    download_sync(d_vec, sz_q);
                },
                d_vec, sz_q);
        } else if (row == "ABA") {
            run_row(
                row, launch_aba,
                [&]() {
                    upload_qvt();
                    launch_aba();
                    download_sync(d_vec, sz_q);
                },
                d_vec, sz_q);
        } else if (row == "CRBA") {
            run_row(
                row, launch_crba,
                [&]() {
                    upload_q();
                    launch_crba();
                    download_sync(d_mat, sz_mat);
                },
                d_mat, sz_mat);
        } else if (row == "Minv") {
            run_row(
                row, launch_minv,
                [&]() {
                    upload_q();
                    launch_minv();
                    download_sync(d_mat, sz_mat);
                },
                d_mat, sz_mat);
        } else if (row == "RNEA-deriv") {
            run_row(
                row, launch_rnea_deriv,
                [&]() {
                    upload_qva();
                    launch_rnea_deriv();
                    download_sync(d_grad, sz_grad);
                },
                d_grad, sz_grad);
        } else if (row == "ABA-deriv") {
            run_row(
                row, launch_aba_deriv,
                [&]() {
                    upload_qvt();
                    launch_aba_deriv();
                    download_sync(d_grad, sz_grad);
                },
                d_grad, sz_grad);
        } else if (row == "AG" || row == "CMM") {
            run_row(
                row, launch_ccrba,
                [&]() {
                    upload_qv();
                    launch_ccrba();
                    download_sync(d_ccrba, sz_ccrba);
                },
                d_ccrba, sz_ccrba);
        } else if (row == "M-matvec") {
            run_row(
                row, launch_m_matvec,
                [&]() {
                    upload_q();
                    upload_d();
                    launch_m_matvec();
                    download_sync(d_vec, sz_v);
                },
                d_vec, sz_v);
        } else if (row == "Minv-matvec") {
            run_row(
                row, launch_minv_matvec,
                [&]() {
                    upload_q();
                    upload_d();
                    launch_minv_matvec();
                    download_sync(d_vec, sz_v);
                },
                d_vec, sz_v);
        } else if (row == "RNEA-vjp") {
            run_row(
                row, launch_rnea_vjp,
                [&]() {
                    upload_qva();
                    upload_d();
                    launch_rnea_vjp();
                    check_cuda(cudaMemcpyAsync(h_out, d_vec, sz_v * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream),
                        "d2h qb");
                    check_cuda(cudaMemcpyAsync(h_out + sz_v, d_vec2, sz_v * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream),
                        "d2h vb");
                    check_cuda(cudaStreamSynchronize(stream), "e2e sync");
                },
                d_vec, sz_v);
        } else if (row == "ABA-vjp") {
            run_row(
                row, launch_aba_vjp,
                [&]() {
                    upload_qvt();
                    upload_d();
                    launch_aba_vjp();
                    check_cuda(cudaMemcpyAsync(h_out, d_vec, sz_v * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream),
                        "d2h qb");
                    check_cuda(cudaMemcpyAsync(h_out + sz_v, d_vec2, sz_v * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream),
                        "d2h vb");
                    check_cuda(cudaMemcpyAsync(h_out + 2 * sz_v, d_vec3, sz_v * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream),
                        "d2h tb");
                    check_cuda(cudaStreamSynchronize(stream), "e2e sync");
                },
                d_vec, sz_v);
        } else {
            std::fprintf(stderr, "unsupported row for GRiD C++: %s\n", row.c_str());
            return 2;
        }
    }

    cudaFreeHost(h_out);
    cudaFreeHost(h_q);
    cudaFreeHost(h_v);
    cudaFreeHost(h_a);
    cudaFreeHost(h_tau);
    cudaFreeHost(h_d);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_a);
    cudaFree(d_tau);
    cudaFree(d_d);
    cudaFree(d_q_qd_u);
    cudaFree(d_qdd_pitched);
    cudaFree(d_fext);
    cudaFree(d_vec);
    cudaFree(d_vec2);
    cudaFree(d_vec3);
    cudaFree(d_mat);
    cudaFree(d_grad);
    cudaFree(d_ccrba);
    if (d_workspace) {
        cudaFree(d_workspace);
    }
    cudaFree(d_robot);
    cudaStreamDestroy(stream);
    return 0;
}
