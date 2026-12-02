// Pure C++/CUDA whole-problem benchmark for Articulus (zero Python/PyTorch overhead).
//
// Solves all seven whole-problem workloads of scripts/benchmarks/problems/spec.py:
//   sim, sim_dr, sim_contacts, trajopt_fd, trajopt_id, bptt, ik
// Reads canonical inputs from a binary file written by scripts/benchmarks/run_cpp_problems.py,
// times BOTH "compute" (device-resident, CUDA graph + cudaEventRecord) and "end-to-end"
// (pinned host H2D -> graph/kernels -> pinned host D2H + steady_clock), and optionally dumps
// canonical outputs for problem_benchmark.py --check.

#include "problem_io.hpp"

#include <articulus/cuda.hpp>
#include <articulus/io/urdf.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    using namespace articulus::problem_bench;

    inline void cuda_check(cudaError_t status, const char* what)
    {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
        }
    }

    template <class T> struct DevBuf
    {
        T* ptr = nullptr;
        std::size_t count = 0;

        DevBuf() = default;

        explicit DevBuf(std::size_t n) : count(n)
        {
            if (n > 0) {
                cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
            }
        }

        ~DevBuf()
        {
            if (ptr) {
                cudaFree(ptr);
            }
        }

        DevBuf(const DevBuf&) = delete;
        DevBuf& operator=(const DevBuf&) = delete;

        DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }

        DevBuf& operator=(DevBuf&& o) noexcept
        {
            if (this != &o) {
                if (ptr) {
                    cudaFree(ptr);
                }
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
            }
            return *this;
        }

        void upload(const T* host, std::size_t n)
        {
            if (n > 0) {
                cuda_check(
                    cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
            }
        }

        void upload(const std::vector<T>& host) { upload(host.data(), host.size()); }

        void download(T* host, std::size_t n) const
        {
            if (n > 0) {
                cuda_check(
                    cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
            }
        }

        std::vector<double> download_double() const
        {
            std::vector<T> tmp(count);
            download(tmp.data(), count);
            std::vector<double> out(count);
            for (std::size_t i = 0; i < count; ++i) {
                out[i] = static_cast<double>(tmp[i]);
            }
            return out;
        }
    };

    template <class T> struct PinnedBuf
    {
        T* ptr = nullptr;
        std::size_t count = 0;

        PinnedBuf() = default;

        explicit PinnedBuf(std::size_t n) : count(n)
        {
            if (n > 0) {
                cuda_check(cudaMallocHost(&ptr, n * sizeof(T)), "cudaMallocHost");
            }
        }

        explicit PinnedBuf(const std::vector<T>& src) : PinnedBuf(src.size())
        {
            if (count > 0) {
                std::memcpy(ptr, src.data(), count * sizeof(T));
            }
        }

        ~PinnedBuf()
        {
            if (ptr) {
                cudaFreeHost(ptr);
            }
        }

        PinnedBuf(const PinnedBuf&) = delete;
        PinnedBuf& operator=(const PinnedBuf&) = delete;
    };

    struct Options
    {
        std::string problem;
        std::string urdf;
        bool floating = false;
        int robots = 1;
        std::string precision = "double";
        std::string inputs_path;
        std::string outputs_path;
        std::string sites_path;
        std::string contact_kind;
        int samples = 5;
        double sample_ms = 5.0;
        double warmup_ms = 10.0;
        double max_call_s = 10.0;
    };

    Options parse_args(int argc, char** argv)
    {
        Options opt;
        auto need = [&](int& i) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + argv[i]);
            }
            return argv[++i];
        };
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--problem") {
                opt.problem = need(i);
            } else if (a == "--urdf") {
                opt.urdf = need(i);
            } else if (a == "--floating") {
                opt.floating = std::stoi(need(i)) != 0;
            } else if (a == "--robots") {
                opt.robots = std::stoi(need(i));
            } else if (a == "--precision") {
                opt.precision = need(i);
            } else if (a == "--inputs") {
                opt.inputs_path = need(i);
            } else if (a == "--outputs") {
                opt.outputs_path = need(i);
            } else if (a == "--sites") {
                opt.sites_path = need(i);
            } else if (a == "--contact-kind") {
                opt.contact_kind = need(i);
            } else if (a == "--samples") {
                opt.samples = std::stoi(need(i));
            } else if (a == "--sample-ms") {
                opt.sample_ms = std::stod(need(i));
            } else if (a == "--warmup-ms") {
                opt.warmup_ms = std::stod(need(i));
            } else if (a == "--max-call-s") {
                opt.max_call_s = std::stod(need(i));
            } else {
                throw std::runtime_error("unknown flag: " + a);
            }
        }
        return opt;
    }

    template <class T> std::vector<T> cast_vec(const std::vector<double>& v)
    {
        std::vector<T> out(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
            out[i] = static_cast<T>(v[i]);
        }
        return out;
    }

    template <class T> articulus::SE3<T> make_se3_from_row_major_4x4(const double m[16])
    {
        articulus::Mat3<T> R;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R.v[r * 3 + c] = static_cast<T>(m[r * 4 + c]);
            }
        }
        articulus::Vec3<T> p { static_cast<T>(m[3]), static_cast<T>(m[7]), static_cast<T>(m[11]) };
        return articulus::SE3<T> { articulus::SO3<T>(R), p };
    }

    template <class T>
    articulus::Model<T> load_articulus_model(
        const Options& opt, const std::vector<SiteSpec>& sites, std::vector<int>& frame_ids)
    {
        articulus::urdf::UrdfOptions load_opt;
        load_opt.free_floating_base = opt.floating;
        articulus::Model<double> m = articulus::urdf::load_file(opt.urdf, load_opt);
        frame_ids.clear();
        for (const SiteSpec& s : sites) {
            const int body = m.body_index(s.body);
            frame_ids.push_back(
                m.add_frame(s.name, body, make_se3_from_row_major_4x4<double>(s.placement)));
        }
        return m.template cast<T>();
    }

    // ---- Graph capture + GPU event timing ----

    struct GraphOrStream
    {
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool has_graph = false;

        explicit GraphOrStream(cudaStream_t s) : stream(s) { }

        ~GraphOrStream()
        {
            if (exec) {
                cudaGraphExecDestroy(exec);
            }
            if (graph) {
                cudaGraphDestroy(graph);
            }
        }

        template <class Enqueue> void capture(Enqueue&& enqueue)
        {
            // Warm up once before capture so all lazy Batch buffers and frame lists are allocated.
            enqueue(stream);
            cuda_check(cudaStreamSynchronize(stream), "warmup sync");

            cudaError_t st = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
            if (st == cudaSuccess) {
                enqueue(stream);
                st = cudaStreamEndCapture(stream, &graph);
                if (st == cudaSuccess && graph != nullptr) {
                    st = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    if (st == cudaSuccess) {
                        has_graph = true;
                        return;
                    }
                }
            }
            // Clear any capture error and fall back to direct stream enqueue.
            cudaGetLastError();
            if (exec) {
                cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
            if (graph) {
                cudaGraphDestroy(graph);
                graph = nullptr;
            }
            has_graph = false;
        }

        template <class Enqueue> void launch(Enqueue&& enqueue) const
        {
            if (has_graph) {
                cuda_check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
            } else {
                enqueue(stream);
            }
        }
    };

    template <class LaunchFn>
    double time_gpu_compute_ms(cudaStream_t stream, LaunchFn&& launch_once, int samples,
        double sample_ms, double warmup_ms, double max_call_s)
    {
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        cuda_check(cudaEventCreate(&ev_start), "cudaEventCreate");
        cuda_check(cudaEventCreate(&ev_stop), "cudaEventCreate");

        auto run_n = [&](int n) -> double {
            cuda_check(cudaEventRecord(ev_start, stream), "cudaEventRecord start");
            for (int i = 0; i < n; ++i) {
                launch_once();
            }
            cuda_check(cudaEventRecord(ev_stop, stream), "cudaEventRecord stop");
            cuda_check(cudaEventSynchronize(ev_stop), "cudaEventSynchronize");
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, ev_start, ev_stop), "cudaEventElapsedTime");
            return static_cast<double>(ms) * 1e-3;
        };

        // Minimum 200 ms GPU clock-ramp warmup to exit idle P-states.
        const double warm_s = std::max(warmup_ms * 1e-3, 0.2);
        double per_call = run_n(1);
        double elapsed = per_call;
        if (per_call <= max_call_s) {
            while (elapsed < warm_s) {
                int step = std::max(1, static_cast<int>(0.02 / std::max(per_call, 1e-9)));
                step = std::min(
                    step, std::max(1, static_cast<int>(0.05 / std::max(per_call, 1e-9))));
                const double dt = run_n(step);
                elapsed += dt;
                per_call = dt / step;
            }
        }
        const int calls
            = std::max(1, static_cast<int>(sample_ms * 1e-3 / std::max(per_call, 1e-9) + 0.5));
        std::vector<double> vals;
        vals.reserve(static_cast<std::size_t>(samples));
        for (int s = 0; s < samples; ++s) {
            vals.push_back(run_n(calls) / calls * 1e3);
        }
        std::sort(vals.begin(), vals.end());
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
        const std::size_t m = vals.size();
        return (m % 2 == 1) ? vals[m / 2] : 0.5 * (vals[m / 2 - 1] + vals[m / 2]);
    }

    template <class E2EFn>
    double time_gpu_e2e_ms(
        E2EFn&& run_once, int samples, double sample_ms, double warmup_ms, double max_call_s)
    {
        auto run_n = [&](int n) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                run_once();
            }
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const double warm_s = warmup_ms * 1e-3;
        double per_call = run_n(1);
        double elapsed = per_call;
        if (per_call <= max_call_s) {
            while (elapsed < warm_s) {
                int step = std::max(1, static_cast<int>(0.02 / std::max(per_call, 1e-9)));
                step = std::min(
                    step, std::max(1, static_cast<int>(0.05 / std::max(per_call, 1e-9))));
                const double dt = run_n(step);
                elapsed += dt;
                per_call = dt / step;
            }
        }
        const int calls
            = std::max(1, static_cast<int>(sample_ms * 1e-3 / std::max(per_call, 1e-9) + 0.5));
        std::vector<double> vals;
        vals.reserve(static_cast<std::size_t>(samples));
        for (int s = 0; s < samples; ++s) {
            vals.push_back(run_n(calls) / calls * 1e3);
        }
        std::sort(vals.begin(), vals.end());
        const std::size_t m = vals.size();
        return (m % 2 == 1) ? vals[m / 2] : 0.5 * (vals[m / 2 - 1] + vals[m / 2]);
    }

    // ---- Custom CUDA kernels for problem controllers, BPTT loss/grad, and batched IK ----

    constexpr int kBlock = 128;

    inline int grid_for(std::size_t count, int block = kBlock)
    {
        return static_cast<int>(
            (count + static_cast<std::size_t>(block) - 1) / static_cast<std::size_t>(block));
    }

    template <class T>
    __global__ void pd_control_kernel(int robots, int nq, int nv, int jq, int jv, int nj,
        const T* q, const T* v, const T* target, const T* kp, const T* kd, T* tau)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * nv) {
            return;
        }
        const int r = idx / nv;
        const int d = idx - r * nv;
        if (d < jv) {
            tau[idx] = T(0);
        } else {
            const int j = d - jv;
            tau[idx] = kp[j] * (target[r * nj + j] - q[r * nq + jq + j]) - kd[j] * v[idx];
        }
    }

    template <class T>
    __global__ void bptt_tau_kernel(
        int robots, int nv, int jv, int nj, const T* u_step, const T* control_scale, T* tau)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * nv) {
            return;
        }
        const int r = idx / nv;
        const int d = idx - r * nv;
        if (d < jv) {
            tau[idx] = T(0);
        } else {
            const int j = d - jv;
            tau[idx] = control_scale[j] * u_step[r * nj + j];
        }
    }

    template <class T>
    __global__ void bptt_step_loss_kernel(
        int robots, int nq, int jq, int nj, const T* q_next, const T* target, double* loss_acc)
    {
        __shared__ double sh[kBlock];
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        double val = 0.0;
        if (idx < robots * nj) {
            const int r = idx / nj;
            const int j = idx - r * nj;
            const double diff
                = static_cast<double>(q_next[r * nq + jq + j]) - static_cast<double>(target[idx]);
            val = diff * diff;
        }
        sh[threadIdx.x] = val;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                sh[threadIdx.x] += sh[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && sh[0] != 0.0) {
            atomicAdd(loss_acc, sh[0]);
        }
    }

    template <class T>
    __global__ void bptt_init_ubar_and_effort_kernel(
        int total_u, T effort_w, const T* u, T* u_bar, double* effort_acc)
    {
        __shared__ double sh[kBlock];
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        double val = 0.0;
        if (idx < total_u) {
            const T ui = u[idx];
            u_bar[idx] = T(2) * effort_w * ui;
            const double ud = static_cast<double>(ui);
            val = ud * ud;
        }
        sh[threadIdx.x] = val;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                sh[threadIdx.x] += sh[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && sh[0] != 0.0) {
            atomicAdd(effort_acc, sh[0]);
        }
    }

    __global__ void bptt_store_loss_kernel(int iter, double inv_steps, double effort_w,
        const double* state_acc, const double* effort_acc, double* loss_out)
    {
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            loss_out[iter] = (*state_acc) * inv_steps + effort_w * (*effort_acc);
        }
    }

    template <class T>
    __global__ void bptt_qbar_add_kernel(int robots, int nq, int nv, int jq, int jv, int nj,
        T scale, const T* q_next, const T* target, T* q_bar)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * nj) {
            return;
        }
        const int r = idx / nj;
        const int j = idx - r * nj;
        q_bar[r * nv + jv + j] += scale * (q_next[r * nq + jq + j] - target[idx]);
    }

    template <class T>
    __global__ void bptt_ubar_add_kernel(
        int robots, int nv, int jv, int nj, const T* control_scale, const T* tau_bar, T* u_bar_step)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * nj) {
            return;
        }
        const int r = idx / nj;
        const int j = idx - r * nj;
        u_bar_step[idx] += control_scale[j] * tau_bar[r * nv + jv + j];
    }

    template <class T> __global__ void bptt_u_update_kernel(int total_u, T lr, const T* u_bar, T* u)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx < total_u) {
            u[idx] -= lr * u_bar[idx];
        }
    }

    template <class T> __global__ void vec_add_kernel(int n, const T* src, T* dst)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx < n) {
            dst[idx] += src[idx];
        }
    }

    // ---- Batched IK device helpers & kernels (1 block per robot in shared memory) ----

    template <int kBlockThreads> __device__ inline void ik_sync()
    {
        if constexpr (kBlockThreads == 32) {
            __syncwarp();
        } else {
            __syncthreads();
        }
    }

    __device__ inline void tri_index(int p, int& i, int& j)
    {
        int row = static_cast<int>((sqrtf(8.0f * static_cast<float>(p) + 1.0f) - 1.0f) * 0.5f);
        while ((row + 1) * (row + 2) / 2 <= p) {
            ++row;
        }
        while (row * (row + 1) / 2 > p) {
            --row;
        }
        i = row;
        j = p - row * (row + 1) / 2;
    }

    template <class T, int kBlockThreads>
    __device__ inline void block_cholesky_solve(
        int rows, int rows_pad, const T* s_L, const T* s_b, T* s_x)
    {
        const int tid = static_cast<int>(threadIdx.x);
        if (rows <= 32) {
            if (tid < 32) {
                T x_lane = (tid < rows) ? s_b[tid] : T(0);
                for (int k = 0; k < rows; ++k) {
                    if (tid == k) {
                        x_lane /= s_L[k * rows_pad + k];
                    }
                    const T xk = __shfl_sync(0xffffffffu, x_lane, k);
                    if (tid > k && tid < rows) {
                        x_lane -= s_L[tid * rows_pad + k] * xk;
                    }
                }
                for (int k = rows - 1; k >= 0; --k) {
                    if (tid == k) {
                        x_lane /= s_L[k * rows_pad + k];
                    }
                    const T xk = __shfl_sync(0xffffffffu, x_lane, k);
                    if (tid < k) {
                        x_lane -= s_L[k * rows_pad + tid] * xk;
                    }
                }
                if (tid < rows) {
                    s_x[tid] = x_lane;
                }
            }
            ik_sync<kBlockThreads>();
            return;
        }
        for (int i = tid; i < rows; i += kBlockThreads) {
            s_x[i] = s_b[i];
        }
        ik_sync<kBlockThreads>();
        for (int k = 0; k < rows; ++k) {
            if (tid == 0) {
                s_x[k] /= s_L[k * rows_pad + k];
            }
            ik_sync<kBlockThreads>();
            const T xk = s_x[k];
            for (int i = k + 1 + tid; i < rows; i += kBlockThreads) {
                s_x[i] -= s_L[i * rows_pad + k] * xk;
            }
            ik_sync<kBlockThreads>();
        }
        for (int k = rows - 1; k >= 0; --k) {
            if (tid == 0) {
                s_x[k] /= s_L[k * rows_pad + k];
            }
            ik_sync<kBlockThreads>();
            const T xk = s_x[k];
            for (int i = tid; i < k; i += kBlockThreads) {
                s_x[i] -= s_L[k * rows_pad + i] * xk;
            }
            ik_sync<kBlockThreads>();
        }
    }

    inline std::size_t ik_forward_smem_elems(int n_sites, int nv)
    {
        const int rows = 6 * n_sites;
        const int nv_pad = nv | 1;
        const int rows_pad = rows | 1;
        const int l_or_tmp = std::max(rows * rows_pad, nv * 6);
        return static_cast<std::size_t>(rows * nv_pad + l_or_tmp + n_sites * 9 + 2 * rows);
    }

    template <class T, int kBlockThreads>
    __global__ void ik_forward_step_kernel(int robots, int n_sites, int nv, T damping,
        const T* pose, const T* local_all, const T* target_p, const T* target_r, T* L_out,
        T* step_out, T* dq_out)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= robots) {
            return;
        }
        const int tid = static_cast<int>(threadIdx.x);
        const int rows = 6 * n_sites;
        const int nv_pad = nv | 1;
        const int rows_pad = rows | 1;
        const int l_or_tmp = (rows * rows_pad > nv * 6) ? (rows * rows_pad) : (nv * 6);
        const int n_tri = rows * (rows + 1) / 2;

        extern __shared__ unsigned char smem_raw[];
        T* smem = reinterpret_cast<T*>(smem_raw);
        T* s_jac = smem;
        T* s_L = s_jac + rows * nv_pad; // Also reused as s_tmp during local_all loads
        T* s_R = s_L + l_or_tmp;
        T* s_err = s_R + n_sites * 9;
        T* s_step = s_err + rows;

        // 1. Load site poses and compute task-space errors.
        for (int f = tid; f < n_sites; f += kBlockThreads) {
            const T* pf = pose + (static_cast<std::size_t>(r) * n_sites + f) * 12;
            const T* R = pf;
            const T* p = pf + 9;
            const T* tp = target_p + (static_cast<std::size_t>(r) * n_sites + f) * 3;
            const T* tr = target_r + (static_cast<std::size_t>(r) * n_sites + f) * 9;
            T* sR = s_R + f * 9;
            for (int k = 0; k < 9; ++k) {
                sR[k] = R[k];
            }

            s_err[f * 6 + 0] = tp[0] - p[0];
            s_err[f * 6 + 1] = tp[1] - p[1];
            s_err[f * 6 + 2] = tp[2] - p[2];

            // rel = tr * R^T; err_ang = 0.5 * vee(rel - rel^T)
            const T rel21 = tr[6] * R[3] + tr[7] * R[4] + tr[8] * R[5];
            const T rel12 = tr[3] * R[6] + tr[4] * R[7] + tr[5] * R[8];
            const T rel02 = tr[0] * R[6] + tr[1] * R[7] + tr[2] * R[8];
            const T rel20 = tr[6] * R[0] + tr[7] * R[1] + tr[8] * R[2];
            const T rel10 = tr[3] * R[0] + tr[4] * R[1] + tr[5] * R[2];
            const T rel01 = tr[0] * R[3] + tr[1] * R[4] + tr[2] * R[5];
            s_err[f * 6 + 3] = T(0.5) * (rel21 - rel12);
            s_err[f * 6 + 4] = T(0.5) * (rel02 - rel20);
            s_err[f * 6 + 5] = T(0.5) * (rel10 - rel01);
        }
        ik_sync<kBlockThreads>();

        // 2. Coalesced load of local frame Jacobians and rotate into world-aligned s_jac.
        for (int f = 0; f < n_sites; ++f) {
            const T* loc = local_all
                + (static_cast<std::size_t>(f) * robots + r) * static_cast<std::size_t>(nv) * 6;
            for (int idx = tid; idx < nv * 6; idx += kBlockThreads) {
                s_L[idx] = loc[idx];
            }
            ik_sync<kBlockThreads>();
            const T* R = s_R + f * 9;
            for (int c = tid; c < nv; c += kBlockThreads) {
                const T* lc = s_L + c * 6;
                const T a0 = lc[0], a1 = lc[1], a2 = lc[2];
                const T l0 = lc[3], l1 = lc[4], l2 = lc[5];
                s_jac[(f * 6 + 0) * nv_pad + c] = R[0] * l0 + R[1] * l1 + R[2] * l2;
                s_jac[(f * 6 + 1) * nv_pad + c] = R[3] * l0 + R[4] * l1 + R[5] * l2;
                s_jac[(f * 6 + 2) * nv_pad + c] = R[6] * l0 + R[7] * l1 + R[8] * l2;
                s_jac[(f * 6 + 3) * nv_pad + c] = R[0] * a0 + R[1] * a1 + R[2] * a2;
                s_jac[(f * 6 + 4) * nv_pad + c] = R[3] * a0 + R[4] * a1 + R[5] * a2;
                s_jac[(f * 6 + 5) * nv_pad + c] = R[6] * a0 + R[7] * a1 + R[8] * a2;
            }
            ik_sync<kBlockThreads>();
        }

        // 3. Lower triangle of A = J * J^T + damping * I into s_L.
        for (int p = tid; p < n_tri; p += kBlockThreads) {
            int i, j;
            tri_index(p, i, j);
            const T* ji = s_jac + i * nv_pad;
            const T* jj = s_jac + j * nv_pad;
            T s = T(0);
            for (int c = 0; c < nv; ++c) {
                s += ji[c] * jj[c];
            }
            if (i == j) {
                s += damping;
            }
            s_L[i * rows_pad + j] = s;
        }
        ik_sync<kBlockThreads>();

        // 4. Parallel right-looking Cholesky factorization in shared memory.
        for (int k = 0; k < rows; ++k) {
            if (tid == 0) {
                const T d = s_L[k * rows_pad + k];
                s_L[k * rows_pad + k] = (d > T(0)) ? sqrt(d) : T(0);
            }
            ik_sync<kBlockThreads>();
            const T diag = s_L[k * rows_pad + k];
            const T inv_diag = (diag > T(0)) ? (T(1) / diag) : T(0);
            for (int i = k + 1 + tid; i < rows; i += kBlockThreads) {
                s_L[i * rows_pad + k] *= inv_diag;
            }
            ik_sync<kBlockThreads>();
            const int rem = rows - 1 - k;
            const int rem_tri = rem * (rem + 1) / 2;
            for (int p = tid; p < rem_tri; p += kBlockThreads) {
                int ri, rj;
                tri_index(p, ri, rj);
                const int i = k + 1 + ri;
                const int j = k + 1 + rj;
                s_L[i * rows_pad + j] -= s_L[i * rows_pad + k] * s_L[j * rows_pad + k];
            }
            ik_sync<kBlockThreads>();
        }

        // 5. Coalesced store of packed lower-triangular L and solve L L^T step = err.
        T* L_dst = L_out + static_cast<std::size_t>(r) * n_tri;
        for (int p = tid; p < n_tri; p += kBlockThreads) {
            int i, j;
            tri_index(p, i, j);
            L_dst[p] = s_L[i * rows_pad + j];
        }
        block_cholesky_solve<T, kBlockThreads>(rows, rows_pad, s_L, s_err, s_step);

        // 6. Coalesced write of step and dq = J^T * step.
        T* step_dst = step_out + static_cast<std::size_t>(r) * rows;
        for (int i = tid; i < rows; i += kBlockThreads) {
            step_dst[i] = s_step[i];
        }
        T* dq_dst = dq_out + static_cast<std::size_t>(r) * nv;
        for (int c = tid; c < nv; c += kBlockThreads) {
            T s = T(0);
            for (int i = 0; i < rows; ++i) {
                s += s_jac[i * nv_pad + c] * s_step[i];
            }
            dq_dst[c] = s;
        }
    }

    template <class T>
    __global__ void ik_init_qbar_kernel(
        int robots, int nq, int nv, int jq, int jv, int nj, const T* q, const T* goal, T* q_bar)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * nv) {
            return;
        }
        const int r = idx / nv;
        const int d = idx - r * nv;
        if (d < jv) {
            q_bar[idx] = T(0);
        } else {
            const int j = d - jv;
            q_bar[idx] = T(2) * (q[r * nq + jq + j] - goal[r * nj + j]);
        }
    }

    inline std::size_t ik_backward_smem_elems(int n_sites, int nv)
    {
        const int rows = 6 * n_sites;
        const int nv_pad = nv | 1;
        const int rows_pad = rows | 1;
        const int l_or_tmp = std::max(rows * rows_pad, nv * 6);
        return static_cast<std::size_t>(
            rows * nv_pad + l_or_tmp + n_sites * 9 + 4 * rows + 3 * nv + n_sites * 12);
    }

    template <class T, int kBlockThreads>
    __global__ void ik_backward_step_kernel(int robots, int n_sites, int nv, const T* pose,
        const T* local_all, const T* L_all, const T* step_all, const T* dq_all,
        const T* dq_bar_all, const T* target_r, T* target_p_bar, T* target_r_bar, T* local_bar_all,
        T* pose_bar_all)
    {
        const int r = static_cast<int>(blockIdx.x);
        if (r >= robots) {
            return;
        }
        const int tid = static_cast<int>(threadIdx.x);
        const int rows = 6 * n_sites;
        const int nv_pad = nv | 1;
        const int rows_pad = rows | 1;
        const int l_or_tmp = (rows * rows_pad > nv * 6) ? (rows * rows_pad) : (nv * 6);
        const int n_tri = rows * (rows + 1) / 2;

        extern __shared__ unsigned char smem_raw[];
        T* smem = reinterpret_cast<T*>(smem_raw);
        T* s_jac = smem;
        T* s_L = s_jac + rows * nv_pad; // Also reused as s_tmp for local_all / local_bar
        T* s_R = s_L + l_or_tmp;
        T* s_step = s_R + n_sites * 9;
        T* s_rhs = s_step + rows; // Also reused for s_mu_w
        T* s_err_bar = s_rhs + rows;
        T* s_md_w = s_err_bar + rows;
        T* s_dq = s_md_w + rows;
        T* s_dq_bar = s_dq + nv;
        T* s_u = s_dq_bar + nv;
        T* s_rvecs = s_u + nv; // n_sites * 12: [r_sl(3), r_el(3), r_sa(3), r_ea(3)]

        // 1. Coalesced loads of R, step, dq, dq_bar.
        for (int f = tid; f < n_sites; f += kBlockThreads) {
            const T* R = pose + (static_cast<std::size_t>(r) * n_sites + f) * 12;
            T* sR = s_R + f * 9;
            for (int k = 0; k < 9; ++k) {
                sR[k] = R[k];
            }
        }
        const T* step_src = step_all + static_cast<std::size_t>(r) * rows;
        for (int i = tid; i < rows; i += kBlockThreads) {
            s_step[i] = step_src[i];
        }
        const T* dq_src = dq_all + static_cast<std::size_t>(r) * nv;
        const T* dq_bar_src = dq_bar_all + static_cast<std::size_t>(r) * nv;
        for (int c = tid; c < nv; c += kBlockThreads) {
            s_dq[c] = dq_src[c];
            s_dq_bar[c] = dq_bar_src[c];
        }
        ik_sync<kBlockThreads>();

        // 2. Coalesced load of local_all and reconstruct world-aligned s_jac.
        for (int f = 0; f < n_sites; ++f) {
            const T* loc = local_all
                + (static_cast<std::size_t>(f) * robots + r) * static_cast<std::size_t>(nv) * 6;
            for (int idx = tid; idx < nv * 6; idx += kBlockThreads) {
                s_L[idx] = loc[idx];
            }
            ik_sync<kBlockThreads>();
            const T* R = s_R + f * 9;
            for (int c = tid; c < nv; c += kBlockThreads) {
                const T* lc = s_L + c * 6;
                const T a0 = lc[0], a1 = lc[1], a2 = lc[2];
                const T l0 = lc[3], l1 = lc[4], l2 = lc[5];
                s_jac[(f * 6 + 0) * nv_pad + c] = R[0] * l0 + R[1] * l1 + R[2] * l2;
                s_jac[(f * 6 + 1) * nv_pad + c] = R[3] * l0 + R[4] * l1 + R[5] * l2;
                s_jac[(f * 6 + 2) * nv_pad + c] = R[6] * l0 + R[7] * l1 + R[8] * l2;
                s_jac[(f * 6 + 3) * nv_pad + c] = R[0] * a0 + R[1] * a1 + R[2] * a2;
                s_jac[(f * 6 + 4) * nv_pad + c] = R[3] * a0 + R[4] * a1 + R[5] * a2;
                s_jac[(f * 6 + 5) * nv_pad + c] = R[6] * a0 + R[7] * a1 + R[8] * a2;
            }
            ik_sync<kBlockThreads>();
        }

        // 3. Coalesced load of packed lower-triangular L and compute rhs = J * dq_bar.
        const T* L_src = L_all + static_cast<std::size_t>(r) * n_tri;
        for (int p = tid; p < n_tri; p += kBlockThreads) {
            int i, j;
            tri_index(p, i, j);
            s_L[i * rows_pad + j] = L_src[p];
        }
        for (int i = tid; i < rows; i += kBlockThreads) {
            const T* ji = s_jac + i * nv_pad;
            T s = T(0);
            for (int c = 0; c < nv; ++c) {
                s += ji[c] * s_dq_bar[c];
            }
            s_rhs[i] = s;
        }
        ik_sync<kBlockThreads>();

        // 4. Solve L L^T err_bar = rhs.
        block_cholesky_solve<T, kBlockThreads>(rows, rows_pad, s_L, s_rhs, s_err_bar);

        // 5. u = dq_bar - J^T * err_bar.
        for (int c = tid; c < nv; c += kBlockThreads) {
            T s = T(0);
            for (int i = 0; i < rows; ++i) {
                s += s_jac[i * nv_pad + c] * s_err_bar[i];
            }
            s_u[c] = s_dq_bar[c] - s;
        }
        ik_sync<kBlockThreads>();

        // 6. Compute world-aligned J * u (into s_rhs) and J * dq (into s_md_w).
        for (int i = tid; i < rows; i += kBlockThreads) {
            const T* ji = s_jac + i * nv_pad;
            T su = T(0);
            T sd = T(0);
            for (int c = 0; c < nv; ++c) {
                const T jic = ji[c];
                su += jic * s_u[c];
                sd += jic * s_dq[c];
            }
            s_rhs[i] = su;
            s_md_w[i] = sd;
        }
        ik_sync<kBlockThreads>();

        // 7. Per-site gradients (tpb, trb, pose_bar) and cache r_sl/r_el/r_sa/r_ea.
        for (int f = tid; f < n_sites; f += kBlockThreads) {
            const T* R = s_R + f * 9;
            const T* eb = s_err_bar + f * 6;
            const T* st = s_step + f * 6;
            const T* tr = target_r + (static_cast<std::size_t>(r) * n_sites + f) * 9;
            T* tpb = target_p_bar + (static_cast<std::size_t>(r) * n_sites + f) * 3;
            T* trb = target_r_bar + (static_cast<std::size_t>(r) * n_sites + f) * 9;

            tpb[0] += eb[0];
            tpb[1] += eb[1];
            tpb[2] += eb[2];

            // rel_bar = 0.5 * hat(eb[3..5])
            const T wx = T(0.5) * eb[3], wy = T(0.5) * eb[4], wz = T(0.5) * eb[5];
            const T rb[9] = { T(0), -wz, wy, wz, T(0), -wx, -wy, wx, T(0) };

            // target_r_bar += rb * R
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    trb[i * 3 + j] += rb[i * 3 + 0] * R[0 * 3 + j] + rb[i * 3 + 1] * R[1 * 3 + j]
                        + rb[i * 3 + 2] * R[2 * 3 + j];
                }
            }

            // R^T * s_lin, R^T * (-e_lin), R^T * s_ang, R^T * (-e_ang)
            T* rv = s_rvecs + f * 12;
            for (int i = 0; i < 3; ++i) {
                rv[0 + i] = R[0 * 3 + i] * st[0] + R[1 * 3 + i] * st[1] + R[2 * 3 + i] * st[2];
                rv[3 + i] = -(R[0 * 3 + i] * eb[0] + R[1 * 3 + i] * eb[1] + R[2 * 3 + i] * eb[2]);
                rv[6 + i] = R[0 * 3 + i] * st[3] + R[1 * 3 + i] * st[4] + R[2 * 3 + i] * st[5];
                rv[9 + i] = -(R[0 * 3 + i] * eb[3] + R[1 * 3 + i] * eb[4] + R[2 * 3 + i] * eb[5]);
            }

            // Recover local moved_u = local * u and moved_dq = local * dq via R^T * (J * v).
            const T* mu_w = s_rhs + f * 6;
            const T* md_w = s_md_w + f * 6;
            T mu[6], md[6];
            for (int i = 0; i < 3; ++i) {
                mu[0 + i]
                    = R[0 * 3 + i] * mu_w[3] + R[1 * 3 + i] * mu_w[4] + R[2 * 3 + i] * mu_w[5];
                mu[3 + i]
                    = R[0 * 3 + i] * mu_w[0] + R[1 * 3 + i] * mu_w[1] + R[2 * 3 + i] * mu_w[2];
                md[0 + i]
                    = R[0 * 3 + i] * md_w[3] + R[1 * 3 + i] * md_w[4] + R[2 * 3 + i] * md_w[5];
                md[3 + i]
                    = R[0 * 3 + i] * md_w[0] + R[1 * 3 + i] * md_w[1] + R[2 * 3 + i] * md_w[2];
            }

            // R_bar = -(rb * tr) + outer(s_lin, mu_lin) + outer(-e_lin, md_lin)
            //                    + outer(s_ang, mu_ang) + outer(-e_ang, md_ang)
            T Rbar[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const T rbt = rb[i * 3 + 0] * tr[0 * 3 + j] + rb[i * 3 + 1] * tr[1 * 3 + j]
                        + rb[i * 3 + 2] * tr[2 * 3 + j];
                    Rbar[i * 3 + j] = -rbt + st[i] * mu[3 + j] - eb[i] * md[3 + j]
                        + st[3 + i] * mu[j] - eb[3 + i] * md[j];
                }
            }
            // M = R^T * Rbar; pose_bar = [vee(M - M^T), R^T * (-eb[0..2])]
            T M[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    M[i * 3 + j] = R[0 * 3 + i] * Rbar[0 * 3 + j] + R[1 * 3 + i] * Rbar[1 * 3 + j]
                        + R[2 * 3 + i] * Rbar[2 * 3 + j];
                }
            }
            T* pb = pose_bar_all + (static_cast<std::size_t>(r) * n_sites + f) * 6;
            pb[0] = M[2 * 3 + 1] - M[1 * 3 + 2];
            pb[1] = M[0 * 3 + 2] - M[2 * 3 + 0];
            pb[2] = M[1 * 3 + 0] - M[0 * 3 + 1];
            pb[3] = rv[3 + 0];
            pb[4] = rv[3 + 1];
            pb[5] = rv[3 + 2];
        }
        ik_sync<kBlockThreads>();

        // 8. Coalesced write of local_bar_all via s_L staging buffer.
        for (int f = 0; f < n_sites; ++f) {
            const T* rv = s_rvecs + f * 12;
            const T* r_sl = rv + 0;
            const T* r_el = rv + 3;
            const T* r_sa = rv + 6;
            const T* r_ea = rv + 9;
            for (int c = tid; c < nv; c += kBlockThreads) {
                const T uc = s_u[c];
                const T dc = s_dq[c];
                T* lbc = s_L + c * 6;
                lbc[0] = r_sa[0] * uc + r_ea[0] * dc;
                lbc[1] = r_sa[1] * uc + r_ea[1] * dc;
                lbc[2] = r_sa[2] * uc + r_ea[2] * dc;
                lbc[3] = r_sl[0] * uc + r_el[0] * dc;
                lbc[4] = r_sl[1] * uc + r_el[1] * dc;
                lbc[5] = r_sl[2] * uc + r_el[2] * dc;
            }
            ik_sync<kBlockThreads>();
            T* lbar = local_bar_all
                + (static_cast<std::size_t>(f) * robots + r) * static_cast<std::size_t>(nv) * 6;
            for (int idx = tid; idx < nv * 6; idx += kBlockThreads) {
                lbar[idx] = s_L[idx];
            }
            ik_sync<kBlockThreads>();
        }
    }

    // 1-thread-per-robot path for tiny single-site problems (n_sites == 1, nv <= 16) at large N,
    // keeping full 32-lane warp utilization (important for FP64 throughput on Panda).
    template <class T>
    __global__ void ik_forward_step_small_kernel(int robots, int nv, T damping, const T* pose,
        const T* local_all, const T* target_p, const T* target_r, T* L_out, T* step_out, T* dq_out)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* pf = pose + static_cast<std::size_t>(r) * 12;
        const T* R = pf;
        const T* p = pf + 9;
        const T* tp = target_p + static_cast<std::size_t>(r) * 3;
        const T* tr = target_r + static_cast<std::size_t>(r) * 9;

        T err[6];
        err[0] = tp[0] - p[0];
        err[1] = tp[1] - p[1];
        err[2] = tp[2] - p[2];
        const T rel21 = tr[6] * R[3] + tr[7] * R[4] + tr[8] * R[5];
        const T rel12 = tr[3] * R[6] + tr[4] * R[7] + tr[5] * R[8];
        const T rel02 = tr[0] * R[6] + tr[1] * R[7] + tr[2] * R[8];
        const T rel20 = tr[6] * R[0] + tr[7] * R[1] + tr[8] * R[2];
        const T rel10 = tr[3] * R[0] + tr[4] * R[1] + tr[5] * R[2];
        const T rel01 = tr[0] * R[3] + tr[1] * R[4] + tr[2] * R[5];
        err[3] = T(0.5) * (rel21 - rel12);
        err[4] = T(0.5) * (rel02 - rel20);
        err[5] = T(0.5) * (rel10 - rel01);

        const T* loc = local_all + static_cast<std::size_t>(r) * nv * 6;
        T jac[6 * 16];
        for (int c = 0; c < nv; ++c) {
            const T* lc = loc + c * 6;
            const T a0 = lc[0], a1 = lc[1], a2 = lc[2];
            const T l0 = lc[3], l1 = lc[4], l2 = lc[5];
            jac[0 * 16 + c] = R[0] * l0 + R[1] * l1 + R[2] * l2;
            jac[1 * 16 + c] = R[3] * l0 + R[4] * l1 + R[5] * l2;
            jac[2 * 16 + c] = R[6] * l0 + R[7] * l1 + R[8] * l2;
            jac[3 * 16 + c] = R[0] * a0 + R[1] * a1 + R[2] * a2;
            jac[4 * 16 + c] = R[3] * a0 + R[4] * a1 + R[5] * a2;
            jac[5 * 16 + c] = R[6] * a0 + R[7] * a1 + R[8] * a2;
        }

        T L[36];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                T s = T(0);
                for (int c = 0; c < nv; ++c) {
                    s += jac[i * 16 + c] * jac[j * 16 + c];
                }
                if (i == j) {
                    s += damping;
                }
                for (int k = 0; k < j; ++k) {
                    s -= L[i * 6 + k] * L[j * 6 + k];
                }
                L[i * 6 + j] = (i == j) ? ((s > T(0)) ? sqrt(s) : T(0)) : (s / L[j * 6 + j]);
            }
        }
        T* L_dst = L_out + static_cast<std::size_t>(r) * 21;
        int idx = 0;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                L_dst[idx++] = L[i * 6 + j];
            }
        }
        T step[6];
        for (int i = 0; i < 6; ++i) {
            T s = err[i];
            for (int k = 0; k < i; ++k) {
                s -= L[i * 6 + k] * step[k];
            }
            step[i] = s / L[i * 6 + i];
        }
        for (int i = 5; i >= 0; --i) {
            T s = step[i];
            for (int k = i + 1; k < 6; ++k) {
                s -= L[k * 6 + i] * step[k];
            }
            step[i] = s / L[i * 6 + i];
        }
        T* step_dst = step_out + static_cast<std::size_t>(r) * 6;
        for (int i = 0; i < 6; ++i) {
            step_dst[i] = step[i];
        }
        T* dq_dst = dq_out + static_cast<std::size_t>(r) * nv;
        for (int c = 0; c < nv; ++c) {
            T s = T(0);
            for (int i = 0; i < 6; ++i) {
                s += jac[i * 16 + c] * step[i];
            }
            dq_dst[c] = s;
        }
    }

    template <class T>
    __global__ void ik_backward_step_small_kernel(int robots, int nv, const T* pose,
        const T* local_all, const T* L_all, const T* step_all, const T* dq_all,
        const T* dq_bar_all, const T* target_r, T* target_p_bar, T* target_r_bar, T* local_bar_all,
        T* pose_bar_all)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* R = pose + static_cast<std::size_t>(r) * 12;
        const T* loc = local_all + static_cast<std::size_t>(r) * nv * 6;
        const T* L_src = L_all + static_cast<std::size_t>(r) * 21;
        const T* st = step_all + static_cast<std::size_t>(r) * 6;
        const T* dq = dq_all + static_cast<std::size_t>(r) * nv;
        const T* dq_bar = dq_bar_all + static_cast<std::size_t>(r) * nv;

        T jac[6 * 16];
        for (int c = 0; c < nv; ++c) {
            const T* lc = loc + c * 6;
            const T a0 = lc[0], a1 = lc[1], a2 = lc[2];
            const T l0 = lc[3], l1 = lc[4], l2 = lc[5];
            jac[0 * 16 + c] = R[0] * l0 + R[1] * l1 + R[2] * l2;
            jac[1 * 16 + c] = R[3] * l0 + R[4] * l1 + R[5] * l2;
            jac[2 * 16 + c] = R[6] * l0 + R[7] * l1 + R[8] * l2;
            jac[3 * 16 + c] = R[0] * a0 + R[1] * a1 + R[2] * a2;
            jac[4 * 16 + c] = R[3] * a0 + R[4] * a1 + R[5] * a2;
            jac[5 * 16 + c] = R[6] * a0 + R[7] * a1 + R[8] * a2;
        }

        T L[36];
        int idx = 0;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                L[i * 6 + j] = L_src[idx++];
            }
        }
        T eb[6];
        for (int i = 0; i < 6; ++i) {
            T s = T(0);
            for (int c = 0; c < nv; ++c) {
                s += jac[i * 16 + c] * dq_bar[c];
            }
            for (int k = 0; k < i; ++k) {
                s -= L[i * 6 + k] * eb[k];
            }
            eb[i] = s / L[i * 6 + i];
        }
        for (int i = 5; i >= 0; --i) {
            T s = eb[i];
            for (int k = i + 1; k < 6; ++k) {
                s -= L[k * 6 + i] * eb[k];
            }
            eb[i] = s / L[i * 6 + i];
        }

        T u[16];
        for (int c = 0; c < nv; ++c) {
            T s = T(0);
            for (int i = 0; i < 6; ++i) {
                s += jac[i * 16 + c] * eb[i];
            }
            u[c] = dq_bar[c] - s;
        }

        const T* tr = target_r + static_cast<std::size_t>(r) * 9;
        T* tpb = target_p_bar + static_cast<std::size_t>(r) * 3;
        T* trb = target_r_bar + static_cast<std::size_t>(r) * 9;
        tpb[0] += eb[0];
        tpb[1] += eb[1];
        tpb[2] += eb[2];

        const T wx = T(0.5) * eb[3], wy = T(0.5) * eb[4], wz = T(0.5) * eb[5];
        const T rb[9] = { T(0), -wz, wy, wz, T(0), -wx, -wy, wx, T(0) };
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                trb[i * 3 + j] += rb[i * 3 + 0] * R[0 * 3 + j] + rb[i * 3 + 1] * R[1 * 3 + j]
                    + rb[i * 3 + 2] * R[2 * 3 + j];
            }
        }
        T r_sl[3], r_el[3], r_sa[3], r_ea[3];
        for (int i = 0; i < 3; ++i) {
            r_sl[i] = R[0 * 3 + i] * st[0] + R[1 * 3 + i] * st[1] + R[2 * 3 + i] * st[2];
            r_el[i] = -(R[0 * 3 + i] * eb[0] + R[1 * 3 + i] * eb[1] + R[2 * 3 + i] * eb[2]);
            r_sa[i] = R[0 * 3 + i] * st[3] + R[1 * 3 + i] * st[4] + R[2 * 3 + i] * st[5];
            r_ea[i] = -(R[0 * 3 + i] * eb[3] + R[1 * 3 + i] * eb[4] + R[2 * 3 + i] * eb[5]);
        }
        T* lbar = local_bar_all + static_cast<std::size_t>(r) * nv * 6;
        T mu[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
        T md[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
        for (int c = 0; c < nv; ++c) {
            const T uc = u[c];
            const T dc = dq[c];
            T* lbc = lbar + c * 6;
            lbc[0] = r_sa[0] * uc + r_ea[0] * dc;
            lbc[1] = r_sa[1] * uc + r_ea[1] * dc;
            lbc[2] = r_sa[2] * uc + r_ea[2] * dc;
            lbc[3] = r_sl[0] * uc + r_el[0] * dc;
            lbc[4] = r_sl[1] * uc + r_el[1] * dc;
            lbc[5] = r_sl[2] * uc + r_el[2] * dc;
            const T* lc = loc + c * 6;
            for (int k = 0; k < 6; ++k) {
                mu[k] += lc[k] * uc;
                md[k] += lc[k] * dc;
            }
        }
        T Rbar[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const T rbt = rb[i * 3 + 0] * tr[0 * 3 + j] + rb[i * 3 + 1] * tr[1 * 3 + j]
                    + rb[i * 3 + 2] * tr[2 * 3 + j];
                Rbar[i * 3 + j] = -rbt + st[i] * mu[3 + j] - eb[i] * md[3 + j] + st[3 + i] * mu[j]
                    - eb[3 + i] * md[j];
            }
        }
        T M[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                M[i * 3 + j] = R[0 * 3 + i] * Rbar[0 * 3 + j] + R[1 * 3 + i] * Rbar[1 * 3 + j]
                    + R[2 * 3 + i] * Rbar[2 * 3 + j];
            }
        }
        T* pb = pose_bar_all + static_cast<std::size_t>(r) * 6;
        pb[0] = M[2 * 3 + 1] - M[1 * 3 + 2];
        pb[1] = M[0 * 3 + 2] - M[2 * 3 + 0];
        pb[2] = M[1 * 3 + 0] - M[0 * 3 + 1];
        pb[3] = r_el[0];
        pb[4] = r_el[1];
        pb[5] = r_el[2];
    }

    template <class T>
    __global__ void ik_grad_theta_kernel(
        int count, const T* target_r_bar, const T* target_r, T* grad_theta)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= count) {
            return;
        }
        const T* trb = target_r_bar + static_cast<std::size_t>(idx) * 9;
        const T* tr = target_r + static_cast<std::size_t>(idx) * 9;
        // M = trb * tr^T; grad_theta = vee(M - M^T)
        const T m21 = trb[6] * tr[3] + trb[7] * tr[4] + trb[8] * tr[5];
        const T m12 = trb[3] * tr[6] + trb[4] * tr[7] + trb[5] * tr[8];
        const T m02 = trb[0] * tr[6] + trb[1] * tr[7] + trb[2] * tr[8];
        const T m20 = trb[6] * tr[0] + trb[7] * tr[1] + trb[8] * tr[2];
        const T m10 = trb[3] * tr[0] + trb[4] * tr[1] + trb[5] * tr[2];
        const T m01 = trb[0] * tr[3] + trb[1] * tr[4] + trb[2] * tr[5];
        T* g = grad_theta + static_cast<std::size_t>(idx) * 3;
        g[0] = m21 - m12;
        g[1] = m02 - m20;
        g[2] = m10 - m01;
    }

    // ---- Main problem driver ----

    template <class T>
    void run_articulus_cuda(const Options& opt, const ArrayMap& inputs,
        const std::vector<SiteSpec>& sites, ArrayMap& outputs)
    {
        std::vector<int> frame_ids;
        const articulus::Model<T> model = load_articulus_model<T>(opt, sites, frame_ids);
        articulus::cuda::DeviceModel<T> dm(model);
        articulus::cuda::Batch<T> batch(dm, opt.robots);

        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

        const int robots = opt.robots;
        const std::size_t ru = static_cast<std::size_t>(robots);
        const int nq = model.nq();
        const int nv = model.nv();
        const int jq = opt.floating ? 7 : 0;
        const int jv = opt.floating ? 6 : 0;
        const int nj = nv - jv;

        auto emit_both = [&](auto&& compute_enqueue, auto&& e2e_once) {
            GraphOrStream runner(stream);
            runner.capture(compute_enqueue);
            const double ms_c = time_gpu_compute_ms(
                stream, [&] { runner.launch(compute_enqueue); }, opt.samples, opt.sample_ms,
                opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms_c);
            const double ms_e = time_gpu_e2e_ms([&] { e2e_once(runner); }, opt.samples,
                opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=end-to-end ms=%.10g\n", ms_e);
            if (!opt.outputs_path.empty()) {
                runner.launch(compute_enqueue);
                cuda_check(cudaStreamSynchronize(stream), "final output sync");
            }
        };

        // ---- 1. sim / sim_dr ----
        if (opt.problem == "sim" || opt.problem == "sim_dr") {
            if (opt.problem == "sim_dr") {
                const auto& scale = inputs.at("scale");
                const int nb = model.num_bodies();
                std::vector<articulus::SpatialInertia<T>> inertias(
                    ru * static_cast<std::size_t>(nb));
                for (int r = 0; r < robots; ++r) {
                    inertias[static_cast<std::size_t>(r) * static_cast<std::size_t>(nb)]
                        = model.inertia()[0];
                    for (int b = 1; b < nb; ++b) {
                        const T s = static_cast<T>(
                            scale[static_cast<std::size_t>(r) * static_cast<std::size_t>(nb - 1)
                                + static_cast<std::size_t>(b - 1)]);
                        const auto& in = model.inertia()[b];
                        inertias[static_cast<std::size_t>(r) * static_cast<std::size_t>(nb)
                            + static_cast<std::size_t>(b)]
                            = articulus::SpatialInertia<T>::from_com(
                                in.mass * s, in.center, in.inertia_com * s);
                    }
                }
                batch.upload_inertias(inertias);
            }
            const std::vector<T> h_q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> h_v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> h_target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> h_kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> h_kd = cast_vec<T>(inputs.at("kd"));

            DevBuf<T> d_q0(ru * nq), d_v0(ru * nv), d_target(ru * nj), d_kp(nj), d_kd(nj);
            d_q0.upload(h_q0);
            d_v0.upload(h_v0);
            d_target.upload(h_target);
            d_kp.upload(h_kp);
            d_kd.upload(h_kd);
            DevBuf<T> d_qa(ru * nq), d_qb(ru * nq), d_va(ru * nv), d_vb(ru * nv), d_tau(ru * nv);
            PinnedBuf<T> p_q0(h_q0), p_v0(h_v0), p_qout(ru * nq), p_vout(ru * nv);

            const T dt = static_cast<T>(kDt);
            const int g_nv = grid_for(ru * nv);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemcpyAsync(d_qa.ptr, d_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToDevice, s),
                    "reset q");
                cuda_check(cudaMemcpyAsync(d_va.ptr, d_v0.ptr, ru * nv * sizeof(T),
                               cudaMemcpyDeviceToDevice, s),
                    "reset v");
                batch.bind(articulus::cuda::BatchArray::tau, d_tau.ptr);
                T* qc = d_qa.ptr;
                T* qn = d_qb.ptr;
                T* vc = d_va.ptr;
                T* vn = d_vb.ptr;
                for (int step = 0; step < kSimSteps; ++step) {
                    pd_control_kernel<T><<<g_nv, kBlock, 0, s>>>(robots, nq, nv, jq, jv, nj, qc, vc,
                        d_target.ptr, d_kp.ptr, d_kd.ptr, d_tau.ptr);
                    batch.bind(articulus::cuda::BatchArray::q, qc);
                    batch.bind(articulus::cuda::BatchArray::v, vc);
                    articulus::cuda::step(dm, batch, dt, qn, vn, s);
                    std::swap(qc, qn);
                    std::swap(vc, vn);
                }
            };
            // After even kSimSteps=500 swaps, final state is in d_qa, d_va.
            T* final_q = (kSimSteps % 2 == 0) ? d_qa.ptr : d_qb.ptr;
            T* final_v = (kSimSteps % 2 == 0) ? d_va.ptr : d_vb.ptr;

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "e2e H2D q");
                cuda_check(cudaMemcpyAsync(d_v0.ptr, p_v0.ptr, ru * nv * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "e2e H2D v");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_qout.ptr, final_q, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "e2e D2H q");
                cuda_check(cudaMemcpyAsync(p_vout.ptr, final_v, ru * nv * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "e2e D2H v");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                outputs["q"]
                    = (kSimSteps % 2 == 0) ? d_qa.download_double() : d_qb.download_double();
                outputs["v"]
                    = (kSimSteps % 2 == 0) ? d_va.download_double() : d_vb.download_double();
            }
            cudaStreamDestroy(stream);
            return;
        }

        // ---- 2. sim_contacts ----
        if (opt.problem == "sim_contacts") {
            const articulus::ContactKind kind = (opt.contact_kind == "point")
                ? articulus::ContactKind::Point
                : articulus::ContactKind::Wrench;
            std::vector<articulus::Contact> contacts;
            for (int fid : frame_ids) {
                contacts.push_back(articulus::Contact { fid, kind });
            }
            const articulus::ContactSet<T> set(model, contacts);
            batch.upload_contacts(set);
            const std::size_t cdim = static_cast<std::size_t>(set.force_dimension());

            articulus::ConstraintSettings<T> settings_cold { };
            settings_cold.Kd = static_cast<T>(kContactKd);
            settings_cold.warm_start = false;
            articulus::ConstraintSettings<T> settings_warm = settings_cold;
            settings_warm.warm_start = true;

            const std::vector<T> h_q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> h_v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> h_target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> h_kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> h_kd = cast_vec<T>(inputs.at("kd"));

            DevBuf<T> d_q0(ru * nq), d_v0(ru * nv), d_target(ru * nj), d_kp(nj), d_kd(nj);
            d_q0.upload(h_q0);
            d_v0.upload(h_v0);
            d_target.upload(h_target);
            d_kp.upload(h_kp);
            d_kd.upload(h_kd);
            DevBuf<T> d_qa(ru * nq), d_qb(ru * nq), d_va(ru * nv), d_vb(ru * nv), d_tau(ru * nv);
            DevBuf<T> d_lam(ru * cdim);
            PinnedBuf<T> p_q0(h_q0), p_v0(h_v0), p_qout(ru * nq), p_vout(ru * nv), p_lam(ru * cdim);

            const T dt = static_cast<T>(kDt);
            const int g_nv = grid_for(ru * nv);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemcpyAsync(d_qa.ptr, d_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToDevice, s),
                    "reset q");
                cuda_check(cudaMemcpyAsync(d_va.ptr, d_v0.ptr, ru * nv * sizeof(T),
                               cudaMemcpyDeviceToDevice, s),
                    "reset v");
                batch.bind(articulus::cuda::BatchArray::tau, d_tau.ptr);
                T* qc = d_qa.ptr;
                T* qn = d_qb.ptr;
                T* vc = d_va.ptr;
                T* vn = d_vb.ptr;
                for (int step = 0; step < kSimSteps; ++step) {
                    pd_control_kernel<T><<<g_nv, kBlock, 0, s>>>(robots, nq, nv, jq, jv, nj, qc, vc,
                        d_target.ptr, d_kp.ptr, d_kd.ptr, d_tau.ptr);
                    batch.bind(articulus::cuda::BatchArray::q, qc);
                    batch.bind(articulus::cuda::BatchArray::v, vc);
                    articulus::cuda::constrained_step<T>(dm, batch,
                        (step == 0) ? settings_cold : settings_warm, dt, qn, vn, d_lam.ptr, nullptr,
                        s);
                    std::swap(qc, qn);
                    std::swap(vc, vn);
                }
            };
            T* final_q = (kSimSteps % 2 == 0) ? d_qa.ptr : d_qb.ptr;
            T* final_v = (kSimSteps % 2 == 0) ? d_va.ptr : d_vb.ptr;

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "e2e H2D q");
                cuda_check(cudaMemcpyAsync(d_v0.ptr, p_v0.ptr, ru * nv * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "e2e H2D v");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_qout.ptr, final_q, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "e2e D2H q");
                cuda_check(cudaMemcpyAsync(p_vout.ptr, final_v, ru * nv * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "e2e D2H v");
                cuda_check(cudaMemcpyAsync(p_lam.ptr, d_lam.ptr, ru * cdim * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "e2e D2H lam");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                outputs["q"]
                    = (kSimSteps % 2 == 0) ? d_qa.download_double() : d_qb.download_double();
                outputs["v"]
                    = (kSimSteps % 2 == 0) ? d_va.download_double() : d_vb.download_double();
                outputs["lambda"] = d_lam.download_double();
            }
            cudaStreamDestroy(stream);
            return;
        }

        // ---- 3. trajopt_fd / trajopt_id ----
        if (opt.problem == "trajopt_fd" || opt.problem == "trajopt_id") {
            const bool fd = (opt.problem == "trajopt_fd");
            const std::size_t m2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
            const std::vector<T> h_q = cast_vec<T>(inputs.at("q"));
            const std::vector<T> h_v = cast_vec<T>(inputs.at("v"));
            const std::vector<T> h_x = cast_vec<T>(inputs.at(fd ? "tau" : "a"));

            DevBuf<T> d_q(ru * nq), d_v(ru * nv), d_x(ru * nv);
            d_q.upload(h_q);
            d_v.upload(h_v);
            d_x.upload(h_x);
            batch.bind(articulus::cuda::BatchArray::q, d_q.ptr);
            batch.bind(articulus::cuda::BatchArray::v, d_v.ptr);
            if (fd) {
                batch.bind(articulus::cuda::BatchArray::tau, d_x.ptr);
            } else {
                batch.bind(articulus::cuda::BatchArray::a, d_x.ptr);
            }

            PinnedBuf<T> p_q(h_q), p_v(h_v), p_x(h_x);
            PinnedBuf<T> p_xout(ru * nv), p_dq(ru * m2), p_dv(ru * m2), p_dx(ru * m2);

            auto enqueue = [&](cudaStream_t s) {
                if (fd) {
                    articulus::cuda::aba_derivatives(dm, batch, s);
                } else {
                    articulus::cuda::rnea(dm, batch, s);
                    articulus::cuda::rnea_derivatives(dm, batch, /*with_mass_matrix=*/true, s);
                }
            };

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q.ptr, p_q.ptr, ru * nq * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q");
                cuda_check(cudaMemcpyAsync(d_v.ptr, p_v.ptr, ru * nv * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D v");
                cuda_check(cudaMemcpyAsync(d_x.ptr, p_x.ptr, ru * nv * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D x");
                runner.launch(enqueue);
                const T* x_dev = fd ? batch.a_data() : batch.tau_data();
                const T* dq_dev = fd ? batch.ddq_dq_device() : batch.dtau_dq_device();
                const T* dv_dev = fd ? batch.ddq_dv_device() : batch.dtau_dv_device();
                const T* dx_dev
                    = fd ? batch.inverse_mass_matrix_device() : batch.mass_matrix_device();
                cuda_check(cudaMemcpyAsync(p_xout.ptr, x_dev, ru * nv * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H x");
                cuda_check(cudaMemcpyAsync(p_dq.ptr, dq_dev, ru * m2 * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H dq");
                cuda_check(cudaMemcpyAsync(p_dv.ptr, dv_dev, ru * m2 * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H dv");
                cuda_check(cudaMemcpyAsync(p_dx.ptr, dx_dev, ru * m2 * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H dx");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                auto dl = [&](const T* dev, std::size_t n) {
                    std::vector<T> tmp(n);
                    cuda_check(cudaMemcpy(tmp.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost),
                        "D2H out");
                    std::vector<double> out(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        out[i] = static_cast<double>(tmp[i]);
                    }
                    return out;
                };
                if (fd) {
                    outputs["x"] = dl(batch.a_data(), ru * nv);
                    outputs["dq"] = dl(batch.ddq_dq_device(), ru * m2);
                    outputs["dv"] = dl(batch.ddq_dv_device(), ru * m2);
                    outputs["dx"] = dl(batch.inverse_mass_matrix_device(), ru * m2);
                } else {
                    outputs["x"] = dl(batch.tau_data(), ru * nv);
                    outputs["dq"] = dl(batch.dtau_dq_device(), ru * m2);
                    outputs["dv"] = dl(batch.dtau_dv_device(), ru * m2);
                    outputs["dx"] = dl(batch.mass_matrix_device(), ru * m2);
                }
            }
            cudaStreamDestroy(stream);
            return;
        }

        // ---- 4. bptt ----
        if (opt.problem == "bptt") {
            const std::vector<T> h_q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> h_v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> h_target = cast_vec<T>(inputs.at("q_target"));
            const auto& inertia_d = inputs.at("inertia");
            std::vector<T> h_cscale(nj);
            for (int j = 0; j < nj; ++j) {
                h_cscale[j] = static_cast<T>(kBpttControlScale * inertia_d[j]);
            }

            DevBuf<T> d_q0(ru * nq), d_v0(ru * nv), d_target(ru * nj), d_cscale(nj);
            d_q0.upload(h_q0);
            d_v0.upload(h_v0);
            d_target.upload(h_target);
            d_cscale.upload(h_cscale);

            const std::size_t total_u = static_cast<std::size_t>(kBpttSteps) * ru * nj;
            DevBuf<T> d_u(total_u), d_ubar(total_u);
            DevBuf<T> d_qhist(static_cast<std::size_t>(kBpttSteps + 1) * ru * nq);
            DevBuf<T> d_vhist(static_cast<std::size_t>(kBpttSteps + 1) * ru * nv);
            DevBuf<T> d_tauhist(static_cast<std::size_t>(kBpttSteps) * ru * nv);
            DevBuf<T> d_qbar_a(ru * nv), d_qbar_b(ru * nv), d_vbar_a(ru * nv), d_vbar_b(ru * nv),
                d_taubar(ru * nv);
            DevBuf<double> d_state_acc(1), d_effort_acc(1), d_losses(kBpttIterations);

            PinnedBuf<T> p_q0(h_q0), p_v0(h_v0), p_uout(total_u);
            PinnedBuf<double> p_losses(kBpttIterations);

            const T dt = static_cast<T>(kDt);
            const T effort_w = static_cast<T>(kBpttEffortWeight);
            const T lr = static_cast<T>(kBpttLearningRate);
            const T loss_qscale = static_cast<T>(2.0 / static_cast<double>(kBpttSteps));
            const int g_nv = grid_for(ru * nv);
            const int g_nj = grid_for(ru * nj);
            const int g_u = grid_for(total_u);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemsetAsync(d_u.ptr, 0, total_u * sizeof(T), s), "zero u");
                for (int iter = 0; iter < kBpttIterations; ++iter) {
                    cuda_check(cudaMemcpyAsync(d_qhist.ptr, d_q0.ptr, ru * nq * sizeof(T),
                                   cudaMemcpyDeviceToDevice, s),
                        "init q0");
                    cuda_check(cudaMemcpyAsync(d_vhist.ptr, d_v0.ptr, ru * nv * sizeof(T),
                                   cudaMemcpyDeviceToDevice, s),
                        "init v0");
                    cuda_check(cudaMemsetAsync(d_state_acc.ptr, 0, sizeof(double), s), "zero acc");
                    cuda_check(cudaMemsetAsync(d_effort_acc.ptr, 0, sizeof(double), s), "zero eff");

                    // Forward rollout
                    for (int k = 0; k < kBpttSteps; ++k) {
                        T* qk = d_qhist.ptr + static_cast<std::size_t>(k) * ru * nq;
                        T* qn = d_qhist.ptr + static_cast<std::size_t>(k + 1) * ru * nq;
                        T* vk = d_vhist.ptr + static_cast<std::size_t>(k) * ru * nv;
                        T* vn = d_vhist.ptr + static_cast<std::size_t>(k + 1) * ru * nv;
                        T* tauk = d_tauhist.ptr + static_cast<std::size_t>(k) * ru * nv;
                        const T* uk = d_u.ptr + static_cast<std::size_t>(k) * ru * nj;

                        bptt_tau_kernel<T>
                            <<<g_nv, kBlock, 0, s>>>(robots, nv, jv, nj, uk, d_cscale.ptr, tauk);
                        batch.bind(articulus::cuda::BatchArray::q, qk);
                        batch.bind(articulus::cuda::BatchArray::v, vk);
                        batch.bind(articulus::cuda::BatchArray::tau, tauk);
                        articulus::cuda::step(dm, batch, dt, qn, vn, s);
                        bptt_step_loss_kernel<T><<<g_nj, kBlock, 0, s>>>(
                            robots, nq, jq, nj, qn, d_target.ptr, d_state_acc.ptr);
                    }
                    bptt_init_ubar_and_effort_kernel<T><<<g_u, kBlock, 0, s>>>(
                        static_cast<int>(total_u), effort_w, d_u.ptr, d_ubar.ptr, d_effort_acc.ptr);
                    bptt_store_loss_kernel<<<1, 1, 0, s>>>(iter,
                        1.0 / static_cast<double>(kBpttSteps), kBpttEffortWeight, d_state_acc.ptr,
                        d_effort_acc.ptr, d_losses.ptr);

                    // Backward pass
                    cuda_check(cudaMemsetAsync(d_qbar_a.ptr, 0, ru * nv * sizeof(T), s), "zero qb");
                    cuda_check(cudaMemsetAsync(d_vbar_a.ptr, 0, ru * nv * sizeof(T), s), "zero vb");
                    T* qbc = d_qbar_a.ptr;
                    T* qbn = d_qbar_b.ptr;
                    T* vbc = d_vbar_a.ptr;
                    T* vbn = d_vbar_b.ptr;
                    for (int k = kBpttSteps - 1; k >= 0; --k) {
                        T* qk = d_qhist.ptr + static_cast<std::size_t>(k) * ru * nq;
                        const T* qn = d_qhist.ptr + static_cast<std::size_t>(k + 1) * ru * nq;
                        T* vk = d_vhist.ptr + static_cast<std::size_t>(k) * ru * nv;
                        const T* vn = d_vhist.ptr + static_cast<std::size_t>(k + 1) * ru * nv;
                        T* tauk = d_tauhist.ptr + static_cast<std::size_t>(k) * ru * nv;
                        T* ubk = d_ubar.ptr + static_cast<std::size_t>(k) * ru * nj;

                        bptt_qbar_add_kernel<T><<<g_nj, kBlock, 0, s>>>(
                            robots, nq, nv, jq, jv, nj, loss_qscale, qn, d_target.ptr, qbc);
                        batch.bind(articulus::cuda::BatchArray::q, qk);
                        batch.bind(articulus::cuda::BatchArray::v, vk);
                        batch.bind(articulus::cuda::BatchArray::tau, tauk);
                        articulus::cuda::step_vjp(
                            dm, batch, dt, vn, qbc, vbc, qbn, vbn, d_taubar.ptr, s);
                        bptt_ubar_add_kernel<T><<<g_nj, kBlock, 0, s>>>(
                            robots, nv, jv, nj, d_cscale.ptr, d_taubar.ptr, ubk);
                        std::swap(qbc, qbn);
                        std::swap(vbc, vbn);
                    }
                    bptt_u_update_kernel<T>
                        <<<g_u, kBlock, 0, s>>>(static_cast<int>(total_u), lr, d_ubar.ptr, d_u.ptr);
                }
            };

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q0");
                cuda_check(cudaMemcpyAsync(d_v0.ptr, p_v0.ptr, ru * nv * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D v0");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_losses.ptr, d_losses.ptr,
                               kBpttIterations * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "D2H losses");
                cuda_check(cudaMemcpyAsync(p_uout.ptr, d_u.ptr, total_u * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H u");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                outputs["loss"] = d_losses.download_double();
                // Reorder u from (steps, robots, nj) -> canonical (robots, steps, nj)
                const std::vector<double> u_srj = d_u.download_double();
                std::vector<double> u_rsj(total_u);
                for (int k = 0; k < kBpttSteps; ++k) {
                    for (int r = 0; r < robots; ++r) {
                        for (int j = 0; j < nj; ++j) {
                            u_rsj[(static_cast<std::size_t>(r) * kBpttSteps + k) * nj + j]
                                = u_srj[(static_cast<std::size_t>(k) * robots + r) * nj + j];
                        }
                    }
                }
                outputs["u"] = std::move(u_rsj);
            }
            cudaStreamDestroy(stream);
            return;
        }

        // ---- 5. ik ----
        if (opt.problem == "ik") {
            const int n_sites = static_cast<int>(frame_ids.size());
            const int rows = 6 * n_sites;
            const std::vector<T> h_q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> h_tp = cast_vec<T>(inputs.at("target_p"));
            const std::vector<T> h_tr = cast_vec<T>(inputs.at("target_r"));
            const auto& q_goal_full = inputs.at("q_goal");
            std::vector<T> h_goal(ru * nj);
            for (int r = 0; r < robots; ++r) {
                for (int j = 0; j < nj; ++j) {
                    h_goal[static_cast<std::size_t>(r) * nj + j]
                        = static_cast<T>(q_goal_full[static_cast<std::size_t>(r) * nq + jq + j]);
                }
            }

            DevBuf<T> d_q0(ru * nq), d_tp(ru * n_sites * 3), d_tr(ru * n_sites * 9),
                d_goal(ru * nj);
            d_q0.upload(h_q0);
            d_tp.upload(h_tp);
            d_tr.upload(h_tr);
            d_goal.upload(h_goal);

            const std::size_t pose_sz = ru * n_sites * 12;
            const std::size_t local_sz = static_cast<std::size_t>(n_sites) * ru * nv * 6;
            const std::size_t L_sz = ru * static_cast<std::size_t>(rows * (rows + 1) / 2);
            const std::size_t step_sz = ru * rows;

            DevBuf<T> d_qhist(static_cast<std::size_t>(kIkIterations + 1) * ru * nq);
            DevBuf<T> d_pose_hist(static_cast<std::size_t>(kIkIterations) * pose_sz);
            DevBuf<T> d_local_hist(static_cast<std::size_t>(kIkIterations) * local_sz);
            DevBuf<T> d_L_hist(static_cast<std::size_t>(kIkIterations) * L_sz);
            DevBuf<T> d_step_hist(static_cast<std::size_t>(kIkIterations) * step_sz);
            DevBuf<T> d_dq_hist(static_cast<std::size_t>(kIkIterations) * ru * nv);

            DevBuf<T> d_qbar_a(ru * nv), d_qbar_b(ru * nv), d_dqbar(ru * nv);
            DevBuf<T> d_tp_bar(ru * n_sites * 3), d_tr_bar(ru * n_sites * 9),
                d_gtheta(ru * n_sites * 3);
            DevBuf<T> d_local_bar(local_sz), d_pose_bar(ru * n_sites * 6);

            PinnedBuf<T> p_q0(h_q0), p_tp(h_tp), p_tr(h_tr);
            PinnedBuf<T> p_qout(ru * nq), p_tpbar(ru * n_sites * 3), p_gtheta(ru * n_sites * 3);

            const T damping = static_cast<T>(kIkDamping);
            const int g_nv = grid_for(ru * nv);
            const int g_sites = grid_for(ru * n_sites);
            const std::size_t smem_fwd = ik_forward_smem_elems(n_sites, nv) * sizeof(T);
            const std::size_t smem_bwd = ik_backward_smem_elems(n_sites, nv) * sizeof(T);
            const bool use_small_1t = (n_sites == 1 && nv <= 16 && robots >= 256);
            const bool small_rows = (rows <= 8);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemcpyAsync(d_qhist.ptr, d_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToDevice, s),
                    "init q0");
                // Forward Gauss-Newton iterations
                for (int iter = 0; iter < kIkIterations; ++iter) {
                    T* qk = d_qhist.ptr + static_cast<std::size_t>(iter) * ru * nq;
                    T* qn = d_qhist.ptr + static_cast<std::size_t>(iter + 1) * ru * nq;
                    T* pose_k = d_pose_hist.ptr + static_cast<std::size_t>(iter) * pose_sz;
                    T* local_k = d_local_hist.ptr + static_cast<std::size_t>(iter) * local_sz;
                    T* L_k = d_L_hist.ptr + static_cast<std::size_t>(iter) * L_sz;
                    T* step_k = d_step_hist.ptr + static_cast<std::size_t>(iter) * step_sz;
                    T* dq_k = d_dq_hist.ptr + static_cast<std::size_t>(iter) * ru * nv;

                    batch.bind(articulus::cuda::BatchArray::q, qk);
                    articulus::cuda::frame_kinematics<T>(dm, batch, frame_ids, pose_k, nullptr,
                        nullptr, articulus::ReferenceFrame::Local, s);
                    articulus::cuda::compute_jacobians(dm, batch, s);
                    for (int f = 0; f < n_sites; ++f) {
                        batch.bind(articulus::cuda::BatchArray::jacobian,
                            local_k + static_cast<std::size_t>(f) * ru * nv * 6);
                        articulus::cuda::frame_jacobian(
                            dm, batch, frame_ids[f], articulus::ReferenceFrame::Local, s);
                    }
                    if (use_small_1t) {
                        ik_forward_step_small_kernel<T><<<grid_for(ru, 32), 32, 0, s>>>(robots, nv,
                            damping, pose_k, local_k, d_tp.ptr, d_tr.ptr, L_k, step_k, dq_k);
                    } else if (small_rows) {
                        ik_forward_step_kernel<T, 32><<<robots, 32, smem_fwd, s>>>(robots, n_sites,
                            nv, damping, pose_k, local_k, d_tp.ptr, d_tr.ptr, L_k, step_k, dq_k);
                    } else {
                        ik_forward_step_kernel<T, 64><<<robots, 64, smem_fwd, s>>>(robots, n_sites,
                            nv, damping, pose_k, local_k, d_tp.ptr, d_tr.ptr, L_k, step_k, dq_k);
                    }
                    articulus::cuda::integrate(dm, batch, qk, dq_k, T(1), qn, s);
                }

                // Backward pass
                const T* q_final = d_qhist.ptr + static_cast<std::size_t>(kIkIterations) * ru * nq;
                ik_init_qbar_kernel<T><<<g_nv, kBlock, 0, s>>>(
                    robots, nq, nv, jq, jv, nj, q_final, d_goal.ptr, d_qbar_a.ptr);
                cuda_check(
                    cudaMemsetAsync(d_tp_bar.ptr, 0, ru * n_sites * 3 * sizeof(T), s), "zero tpb");
                cuda_check(
                    cudaMemsetAsync(d_tr_bar.ptr, 0, ru * n_sites * 9 * sizeof(T), s), "zero trb");

                T* qbc = d_qbar_a.ptr;
                T* qbn = d_qbar_b.ptr;
                for (int iter = kIkIterations - 1; iter >= 0; --iter) {
                    T* qk = d_qhist.ptr + static_cast<std::size_t>(iter) * ru * nq;
                    const T* pose_k = d_pose_hist.ptr + static_cast<std::size_t>(iter) * pose_sz;
                    const T* local_k = d_local_hist.ptr + static_cast<std::size_t>(iter) * local_sz;
                    const T* L_k = d_L_hist.ptr + static_cast<std::size_t>(iter) * L_sz;
                    const T* step_k = d_step_hist.ptr + static_cast<std::size_t>(iter) * step_sz;
                    const T* dq_k = d_dq_hist.ptr + static_cast<std::size_t>(iter) * ru * nv;

                    articulus::cuda::integrate_vjp(
                        dm, batch, qk, dq_k, T(1), qbc, qbn, d_dqbar.ptr, s);
                    std::swap(qbc, qbn);

                    if (use_small_1t) {
                        ik_backward_step_small_kernel<T><<<grid_for(ru, 32), 32, 0, s>>>(robots, nv,
                            pose_k, local_k, L_k, step_k, dq_k, d_dqbar.ptr, d_tr.ptr, d_tp_bar.ptr,
                            d_tr_bar.ptr, d_local_bar.ptr, d_pose_bar.ptr);
                    } else if (small_rows) {
                        ik_backward_step_kernel<T, 32><<<robots, 32, smem_bwd, s>>>(robots, n_sites,
                            nv, pose_k, local_k, L_k, step_k, dq_k, d_dqbar.ptr, d_tr.ptr,
                            d_tp_bar.ptr, d_tr_bar.ptr, d_local_bar.ptr, d_pose_bar.ptr);
                    } else {
                        ik_backward_step_kernel<T, 64><<<robots, 64, smem_bwd, s>>>(robots, n_sites,
                            nv, pose_k, local_k, L_k, step_k, dq_k, d_dqbar.ptr, d_tr.ptr,
                            d_tp_bar.ptr, d_tr_bar.ptr, d_local_bar.ptr, d_pose_bar.ptr);
                    }

                    batch.bind(articulus::cuda::BatchArray::q, qk);
                    for (int f = 0; f < n_sites; ++f) {
                        articulus::cuda::frame_jacobian_vjp(dm, batch, frame_ids[f],
                            d_local_bar.ptr + static_cast<std::size_t>(f) * ru * nv * 6, s);
                        vec_add_kernel<T><<<g_nv, kBlock, 0, s>>>(
                            static_cast<int>(ru * nv), batch.rnea_vjp_q_bar_device(), qbc);
                    }
                    articulus::cuda::frame_kinematics_vjp<T>(
                        dm, batch, frame_ids, d_pose_bar.ptr, nullptr, nullptr, s);
                    vec_add_kernel<T><<<g_nv, kBlock, 0, s>>>(
                        static_cast<int>(ru * nv), batch.rnea_vjp_q_bar_device(), qbc);
                }
                ik_grad_theta_kernel<T><<<g_sites, kBlock, 0, s>>>(
                    static_cast<int>(ru * n_sites), d_tr_bar.ptr, d_tr.ptr, d_gtheta.ptr);
            };

            const T* q_final = d_qhist.ptr + static_cast<std::size_t>(kIkIterations) * ru * nq;
            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * nq * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q0");
                cuda_check(cudaMemcpyAsync(d_tp.ptr, p_tp.ptr, ru * n_sites * 3 * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D tp");
                cuda_check(cudaMemcpyAsync(d_tr.ptr, p_tr.ptr, ru * n_sites * 9 * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
                    "H2D tr");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_qout.ptr, q_final, ru * nq * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H q");
                cuda_check(cudaMemcpyAsync(p_tpbar.ptr, d_tp_bar.ptr, ru * n_sites * 3 * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H grad_p");
                cuda_check(cudaMemcpyAsync(p_gtheta.ptr, d_gtheta.ptr, ru * n_sites * 3 * sizeof(T),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H grad_theta");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                std::vector<T> tmp(ru * nq);
                cuda_check(
                    cudaMemcpy(tmp.data(), q_final, ru * nq * sizeof(T), cudaMemcpyDeviceToHost),
                    "D2H q_final");
                std::vector<double> qd(ru * nq);
                for (std::size_t i = 0; i < ru * nq; ++i) {
                    qd[i] = static_cast<double>(tmp[i]);
                }
                outputs["q"] = std::move(qd);
                outputs["grad_p"] = d_tp_bar.download_double();
                outputs["grad_theta"] = d_gtheta.download_double();
            }
            cudaStreamDestroy(stream);
            return;
        }

        cudaStreamDestroy(stream);
        throw std::runtime_error("unknown problem: " + opt.problem);
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options opt = parse_args(argc, argv);
        const ArrayMap inputs = read_arrays(opt.inputs_path);
        const std::vector<SiteSpec> sites = read_sites(opt.sites_path);
        ArrayMap outputs;

        if (opt.precision == "float") {
            run_articulus_cuda<float>(opt, inputs, sites, outputs);
        } else if (opt.precision == "double") {
            run_articulus_cuda<double>(opt, inputs, sites, outputs);
        } else {
            throw std::runtime_error("unknown precision: " + opt.precision);
        }

        if (!opt.outputs_path.empty()) {
            write_arrays(opt.outputs_path, outputs);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "articulus_cuda_problem_benchmarks error: " << e.what() << "\n";
        return 1;
    }
}
