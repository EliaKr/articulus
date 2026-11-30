// Pure C++/CUDA whole-problem benchmark for GRiD (zero Python/PyTorch overhead).
//
// Compiled once per (model, floating, mode, precision) against GRiD's generated `grid.cuh`:
//   -DGRID_PROB_MODE_DYNAMICS : sim, trajopt_fd, trajopt_id, bptt
//   -DGRID_PROB_MODE_IK       : ik
// Optional: -DGRID_BENCH_DOUBLE (defaults to float).
//
// Times BOTH "compute" (device-resident, CUDA graph + cudaEventRecord + 200 ms clock ramp)
// and "end-to-end" (pinned host H2D -> graph/kernels -> pinned host D2H + steady_clock).
// Uses GRiD's own generated kernels directly, with manual CUDA reverse-mode loops for bptt & ik.

#include "grid.cuh"
#include "problem_io.hpp"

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
#include <vector>

#ifdef GRID_BENCH_DOUBLE
using Scalar = double;
#else
using Scalar = float;
#endif

namespace
{
    using namespace articulus::problem_bench;

    constexpr int kNj = grid::NUM_JOINTS;
    constexpr int kNv = grid::NUM_VEL;
#ifndef GRID_PROB_MODE_IK
    constexpr int kNb = grid::NUM_BODIES;
    constexpr int kStride = 3 * kNj;
#endif
    constexpr bool kFloating = (kNj != kNv);
    constexpr int kJq = kFloating ? 7 : 0;
    constexpr int kJv = kFloating ? 6 : 0;
    constexpr int kAct = kNv - kJv;
    constexpr int kBlock = 128;

    inline int grid_for(std::size_t count, int block = kBlock)
    {
        return static_cast<int>(
            (count + static_cast<std::size_t>(block) - 1) / static_cast<std::size_t>(block));
    }

    inline void cuda_check(cudaError_t err, const char* what)
    {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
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

        void upload(const T* host, std::size_t n)
        {
            if (n > 0) {
                cuda_check(
                    cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
            }
        }

        void upload(const std::vector<T>& h) { upload(h.data(), h.size()); }

        std::vector<double> download_double() const
        {
            std::vector<T> tmp(count);
            if (count > 0) {
                cuda_check(cudaMemcpy(tmp.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                    "cudaMemcpy D2H");
            }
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
        int robots = 1;
        std::string inputs_path;
        std::string outputs_path;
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
            } else if (a == "--robots") {
                opt.robots = std::stoi(need(i));
            } else if (a == "--inputs") {
                opt.inputs_path = need(i);
            } else if (a == "--outputs") {
                opt.outputs_path = need(i);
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

    // ---- Graph capture & GPU event timing ----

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
        cuda_check(cudaEventCreate(&ev_start), "event create");
        cuda_check(cudaEventCreate(&ev_stop), "event create");

        auto run_n = [&](int n) -> double {
            cuda_check(cudaEventRecord(ev_start, stream), "event start");
            for (int i = 0; i < n; ++i) {
                launch_once();
            }
            cuda_check(cudaEventRecord(ev_stop, stream), "event stop");
            cuda_check(cudaEventSynchronize(ev_stop), "event sync");
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed");
            return static_cast<double>(ms) * 1e-3;
        };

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

    // ---- SE(3) device helpers (GRiD layout: q = [p(3), quat_xyzw(4), joints], v = [lin(3),
    // ang(3), joints]) ----

    template <class T> __device__ inline void cross3(const T a[3], const T b[3], T c[3])
    {
        c[0] = a[1] * b[2] - a[2] * b[1];
        c[1] = a[2] * b[0] - a[0] * b[2];
        c[2] = a[0] * b[1] - a[1] * b[0];
    }

    template <class T> __device__ inline T dot3(const T a[3], const T b[3])
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    // (I + c1 [w]x + c2 [w]x^2) * x
    template <class T>
    __device__ inline void quad_skew_mul(const T w[3], T c1, T c2, const T x[3], T out[3])
    {
        T wx[3], wwx[3];
        cross3(w, x, wx);
        cross3(w, wx, wwx);
        for (int i = 0; i < 3; ++i) {
            out[i] = x[i] + c1 * wx[i] + c2 * wwx[i];
        }
    }

    template <class T>
    __device__ inline void se3_exp_coeffs(T theta2, T& a, T& b, T& c, T& b_dot, T& c_dot)
    {
        if (theta2 < T(1e-4)) {
            a = T(1) - theta2 / T(6) + (theta2 * theta2) / T(120);
            b = T(0.5) - theta2 / T(24) + (theta2 * theta2) / T(720);
            c = T(1) / T(6) - theta2 / T(120) + (theta2 * theta2) / T(5040);
            b_dot = T(-1) / T(24) + theta2 / T(360) - (theta2 * theta2) / T(13440);
            c_dot = T(-1) / T(120) + theta2 / T(2520) - (theta2 * theta2) / T(120960);
        } else {
            const T theta = sqrt(theta2);
            const T s = sin(theta);
            const T cs = cos(theta);
            a = s / theta;
            b = (T(1) - cs) / theta2;
            c = (T(1) - a) / theta2;
            b_dot = (a - T(2) * b) / (T(2) * theta2);
            c_dot = (b - T(3) * c) / (T(2) * theta2);
        }
    }

    // GRiD floating base integration: q_next = q * exp(dt * [v_lin; v_ang]), joints += dt * v_j.
    template <class T>
    __device__ inline void grid_integrate_robot(const T* q, const T* v, T dt, T* qn)
    {
        if constexpr (kFloating) {
            const T vl[3] = { dt * v[0], dt * v[1], dt * v[2] };
            const T w[3] = { dt * v[3], dt * v[4], dt * v[5] };
            const T theta2 = dot3(w, w);
            T a, b, c, bd, cd;
            se3_exp_coeffs(theta2, a, b, c, bd, cd);
            T cos_h, sinc_h;
            if (theta2 < T(1e-8)) {
                cos_h = T(1) - theta2 / T(8);
                sinc_h = T(0.5) - theta2 / T(48);
            } else {
                const T theta = sqrt(theta2);
                cos_h = cos(T(0.5) * theta);
                sinc_h = sin(T(0.5) * theta) / theta;
            }
            // dp = V(w) * vl = (I + b [w]x + c [w]x^2) * vl
            T dp[3];
            quad_skew_mul(w, b, c, vl, dp);
            // Current quaternion (xyzw -> wxyz)
            const T qx = q[3], qy = q[4], qz = q[5], qw = q[6];
            // Rotate dp by current quat: dp + 2*qw*(u x dp) + 2*(u x (u x dp))
            const T u[3] = { qx, qy, qz };
            T ux[3], uux[3];
            cross3(u, dp, ux);
            cross3(u, ux, uux);
            qn[0] = q[0] + dp[0] + T(2) * (qw * ux[0] + uux[0]);
            qn[1] = q[1] + dp[1] + T(2) * (qw * ux[1] + uux[1]);
            qn[2] = q[2] + dp[2] + T(2) * (qw * ux[2] + uux[2]);
            // Multiply quat * dquat
            const T dw = cos_h, dx = sinc_h * w[0], dy = sinc_h * w[1], dz = sinc_h * w[2];
            T nw = qw * dw - qx * dx - qy * dy - qz * dz;
            T nx = qw * dx + qx * dw + qy * dz - qz * dy;
            T ny = qw * dy - qx * dz + qy * dw + qz * dx;
            T nz = qw * dz + qx * dy - qy * dx + qz * dw;
            const T inv_n = T(1) / sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
            qn[3] = nx * inv_n;
            qn[4] = ny * inv_n;
            qn[5] = nz * inv_n;
            qn[6] = nw * inv_n;
        }
        for (int j = 0; j < kAct; ++j) {
            qn[kJq + j] = q[kJq + j] + dt * v[kJv + j];
        }
    }

    // Reverse-mode VJP of grid_integrate_robot in GRiD's body-frame tangent [lin(3), ang(3),
    // joints]. Accumulates v_bar (adds to existing v_bar if add_vbar=true, overwrites if false);
    // writes q_bar.
    template <class T>
    __device__ inline void grid_integrate_vjp_robot(
        const T* v, T dt, const T* qn_bar, T* q_bar, T* v_bar, bool add_vbar)
    {
        if constexpr (kFloating) {
            const T rho[3] = { dt * v[0], dt * v[1], dt * v[2] };
            const T phi[3] = { dt * v[3], dt * v[4], dt * v[5] };
            const T theta2 = dot3(phi, phi);
            T a, b, c, b_dot, c_dot;
            se3_exp_coeffs(theta2, a, b, c, b_dot, c_dot);

            // t_h = J_l(phi) * rho = (I + b K + c K^2) * rho
            T th[3];
            quad_skew_mul(phi, b, c, rho, th);

            const T fl[3] = { qn_bar[0], qn_bar[1], qn_bar[2] };
            const T fa[3] = { qn_bar[3], qn_bar[4], qn_bar[5] };

            // 1) q_bar = Ad(exp(-xi))^T * qn_bar:
            //    q_bar_lin = R_h * fl
            //    q_bar_ang = R_h * fa + th x (R_h * fl)
            T Rfl[3], Rfa[3], th_x_Rfl[3];
            quad_skew_mul(phi, a, b, fl, Rfl);
            quad_skew_mul(phi, a, b, fa, Rfa);
            cross3(th, Rfl, th_x_Rfl);
            for (int i = 0; i < 3; ++i) {
                q_bar[i] = Rfl[i];
                q_bar[3 + i] = Rfa[i] + th_x_Rfl[i];
            }

            // 2) v_bar (+)= dt * J_r(xi)^T * qn_bar (matching
            // articulus::SE3::exp_right_jacobian_transpose_action):
            //    u = R_h * fl (= Rfl)
            //    phi_x_rho = phi x rho
            //    grad_ang = b*(rho x u) + c*(phi_x_rho x u + rho x (u x phi))
            //               + phi * (2 * (b_dot*(phi_x_rho . u) + c_dot*((phi x phi_x_rho) . u)))
            //    dv_lin = J_r(phi)^T * fl = (I + b K + c K^2) * fl
            //    dv_ang = J_r(phi)^T * fa + grad_ang
            T phi_x_rho[3], phi_x_phi_x_rho[3];
            cross3(phi, rho, phi_x_rho);
            cross3(phi, phi_x_rho, phi_x_phi_x_rho);
            T rho_x_u[3], pxr_x_u[3], u_x_phi[3], rho_x_uxp[3];
            cross3(rho, Rfl, rho_x_u);
            cross3(phi_x_rho, Rfl, pxr_x_u);
            cross3(Rfl, phi, u_x_phi);
            cross3(rho, u_x_phi, rho_x_uxp);
            const T scalar_term
                = T(2) * (b_dot * dot3(phi_x_rho, Rfl) + c_dot * dot3(phi_x_phi_x_rho, Rfl));

            T jrt_fl[3], jrt_fa[3];
            quad_skew_mul(phi, b, c, fl, jrt_fl);
            quad_skew_mul(phi, b, c, fa, jrt_fa);
            for (int i = 0; i < 3; ++i) {
                const T grad_a
                    = b * rho_x_u[i] + c * (pxr_x_u[i] + rho_x_uxp[i]) + phi[i] * scalar_term;
                const T vl_b = dt * jrt_fl[i];
                const T va_b = dt * (jrt_fa[i] + grad_a);
                if (add_vbar) {
                    v_bar[i] += vl_b;
                    v_bar[3 + i] += va_b;
                } else {
                    v_bar[i] = vl_b;
                    v_bar[3 + i] = va_b;
                }
            }
        }
        for (int j = 0; j < kAct; ++j) {
            const T qb = qn_bar[kJv + j];
            q_bar[kJv + j] = qb;
            if (add_vbar) {
                v_bar[kJv + j] += dt * qb;
            } else {
                v_bar[kJv + j] = dt * qb;
            }
        }
    }

#ifndef GRID_PROB_MODE_IK

    // ======================== DYNAMICS MODE (sim, trajopt_fd, trajopt_id, bptt)
    // ========================

    template <class T>
    __global__ void pack_pd_and_state_kernel(
        int robots, const T* q, const T* v, const T* target, const T* kp, const T* kd, T* q_qd_u)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* qr = q + static_cast<std::size_t>(r) * kNj;
        const T* vr = v + static_cast<std::size_t>(r) * kNv;
        const T* tr = target + static_cast<std::size_t>(r) * kAct;
        T* dst = q_qd_u + static_cast<std::size_t>(r) * kStride;
        for (int i = 0; i < kNj; ++i) {
            dst[i] = qr[i];
        }
        for (int i = 0; i < kNv; ++i) {
            dst[kNj + i] = vr[i];
        }
        for (int i = 0; i < kJv; ++i) {
            dst[2 * kNj + i] = T(0);
        }
        for (int j = 0; j < kAct; ++j) {
            dst[2 * kNj + kJv + j] = kp[j] * (tr[j] - qr[kJq + j]) - kd[j] * vr[kJv + j];
        }
    }

    template <class T>
    __global__ void euler_step_kernel(
        int robots, T dt, const T* q_in, const T* v_in, const T* a_pitched, T* q_out, T* v_out)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* qr = q_in + static_cast<std::size_t>(r) * kNj;
        const T* vr = v_in + static_cast<std::size_t>(r) * kNv;
        const T* ar = a_pitched + static_cast<std::size_t>(r) * kNj;
        T* qn = q_out + static_cast<std::size_t>(r) * kNj;
        T* vn = v_out + static_cast<std::size_t>(r) * kNv;
        for (int i = 0; i < kNv; ++i) {
            vn[i] = vr[i] + dt * ar[i];
        }
        grid_integrate_robot(qr, vn, dt, qn);
    }

    template <class T>
    __global__ void pack_q_v_u_kernel(int robots, const T* q, const T* v, const T* u, T* q_qd_u)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* qr = q + static_cast<std::size_t>(r) * kNj;
        const T* vr = v + static_cast<std::size_t>(r) * kNv;
        const T* ur = u + static_cast<std::size_t>(r) * kNv;
        T* dst = q_qd_u + static_cast<std::size_t>(r) * kStride;
        for (int i = 0; i < kNj; ++i) {
            dst[i] = qr[i];
        }
        for (int i = 0; i < kNv; ++i) {
            dst[kNj + i] = vr[i];
            dst[2 * kNj + i] = ur[i];
        }
    }

    template <class T> __global__ void pack_qdd_kernel(int robots, const T* a, T* a_pitched)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* src = a + static_cast<std::size_t>(r) * kNv;
        T* dst = a_pitched + static_cast<std::size_t>(r) * kNj;
        for (int i = 0; i < kNv; ++i) {
            dst[i] = src[i];
        }
        for (int i = kNv; i < kNj; ++i) {
            dst[i] = T(0);
        }
    }

    template <class T>
    __global__ void bptt_pack_state_kernel(
        int robots, const T* q, const T* v, const T* u_step, const T* cscale, T* q_qd_u)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* qr = q + static_cast<std::size_t>(r) * kNj;
        const T* vr = v + static_cast<std::size_t>(r) * kNv;
        const T* ur = u_step + static_cast<std::size_t>(r) * kAct;
        T* dst = q_qd_u + static_cast<std::size_t>(r) * kStride;
        for (int i = 0; i < kNj; ++i) {
            dst[i] = qr[i];
        }
        for (int i = 0; i < kNv; ++i) {
            dst[kNj + i] = vr[i];
        }
        for (int i = 0; i < kJv; ++i) {
            dst[2 * kNj + i] = T(0);
        }
        for (int j = 0; j < kAct; ++j) {
            dst[2 * kNj + kJv + j] = cscale[j] * ur[j];
        }
    }

    template <class T>
    __global__ void bptt_step_loss_kernel(
        int robots, const T* q_next, const T* target, double* loss_acc)
    {
        __shared__ double sh[kBlock];
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        double val = 0.0;
        if (idx < robots * kAct) {
            const int r = idx / kAct;
            const int j = idx - r * kAct;
            const double diff
                = static_cast<double>(q_next[r * kNj + kJq + j]) - static_cast<double>(target[idx]);
            val = diff * diff;
        }
        sh[threadIdx.x] = val;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sh[threadIdx.x] += sh[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && sh[0] != 0.0) {
            atomicAdd(loss_acc, sh[0]);
        }
    }

    template <class T>
    __global__ void bptt_init_ubar_effort_kernel(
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
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sh[threadIdx.x] += sh[threadIdx.x + s];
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

    // Backward step contraction: combines loss grad, integrate_vjp, euler velocity vjp,
    // and GRiD fd_grad + minv contractions in a single fused kernel!
    template <class T>
    __global__ void bptt_backward_step_kernel(int robots, T dt, T loss_qscale, const T* q_next,
        const T* target, const T* v_next, const T* cscale, const T* fd_grad, const T* minv,
        const T* qbar_in, const T* vbar_in, T* qbar_out, T* vbar_out, T* ubar_step)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const T* qn = q_next + static_cast<std::size_t>(r) * kNj;
        const T* tr = target + static_cast<std::size_t>(r) * kAct;
        const T* vn = v_next + static_cast<std::size_t>(r) * kNv;
        const T* qbi = qbar_in + static_cast<std::size_t>(r) * kNv;
        const T* vbi = vbar_in + static_cast<std::size_t>(r) * kNv;
        T* qbo = qbar_out + static_cast<std::size_t>(r) * kNv;
        T* vbo = vbar_out + static_cast<std::size_t>(r) * kNv;
        T* ubs = ubar_step + static_cast<std::size_t>(r) * kAct;

        T qn_b[kNv];
        T vn_b[kNv];
        for (int i = 0; i < kNv; ++i) {
            qn_b[i] = qbi[i];
            vn_b[i] = vbi[i];
        }
        for (int j = 0; j < kAct; ++j) {
            qn_b[kJv + j] += loss_qscale * (qn[kJq + j] - tr[j]);
        }

        // Pull through q_next = integrate(q_k, v_next, dt) -> (qbo, vn_b += ...)
        grid_integrate_vjp_robot(vn, dt, qn_b, qbo, vn_b, /*add_vbar=*/true);

        // Pull through v_next = v_k + dt * a_k -> vbo = vn_b, a_bar = dt * vn_b
        // Contract a_bar with fd_grad = [half0(col-major da/dq) | half1(col-major da/dv)]
        // and minv (single triangle).
        const std::size_t mat = static_cast<std::size_t>(kNv) * kNv;
        const T* half0 = fd_grad + static_cast<std::size_t>(r) * 2 * mat;
        const T* half1 = half0 + mat;
        const T* M = minv + static_cast<std::size_t>(r) * mat;

        for (int col = 0; col < kNv; ++col) {
            const T* c0 = half0 + col * kNv;
            const T* c1 = half1 + col * kNv;
            T sq = T(0);
            T sv = T(0);
            for (int row = 0; row < kNv; ++row) {
                const T ab = dt * vn_b[row];
                sq += c0[row] * ab;
                sv += c1[row] * ab;
            }
            qbo[col] += sq;
            vbo[col] = vn_b[col] + sv;
        }
        // u_bar[j] += cscale[j] * (Minv * a_bar)[kJv + j]
        for (int j = 0; j < kAct; ++j) {
            const int row = kJv + j;
            T st = T(0);
            for (int col = 0; col < kNv; ++col) {
                const T entry
                    = (row == col) ? M[row * kNv + row] : (M[row * kNv + col] + M[col * kNv + row]);
                st += entry * (dt * vn_b[col]);
            }
            ubs[j] += cscale[j] * st;
        }
    }

    template <class T> __global__ void bptt_u_update_kernel(int total_u, T lr, const T* ub, T* u)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx < total_u) {
            u[idx] -= lr * ub[idx];
        }
    }

    void run_dynamics(const Options& opt, const ArrayMap& inputs, ArrayMap& outputs)
    {
        const char* failed_op = nullptr;
        auto init_attr = [&](cudaError_t err, const char* name) {
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("init_grid_kernel_attr_") + name + ": " + cudaGetErrorString(err));
            }
        };
        init_attr(grid::init_grid_kernel_attr_aba_checked<Scalar>(&failed_op), "aba");
        init_attr(grid::init_grid_kernel_attr_crba_checked<Scalar>(&failed_op), "crba");
        init_attr(grid::init_grid_kernel_attr_minv_checked<Scalar>(&failed_op), "minv");
        init_attr(grid::init_grid_kernel_attr_inverse_dynamics_checked<Scalar>(&failed_op), "id");
        init_attr(grid::init_grid_kernel_attr_inverse_dynamics_gradient_checked<Scalar>(&failed_op),
            "idg");
        init_attr(grid::init_grid_kernel_attr_forward_dynamics_gradient_checked<Scalar>(&failed_op),
            "fdg");

        grid::robotModel<Scalar>* d_robot = grid::init_robotModel<Scalar>();
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

        const int robots = opt.robots;
        const std::size_t ru = static_cast<std::size_t>(robots);
        std::size_t free_b = 0, total_b = 0;
        cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const std::size_t ws_per = grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<Scalar>();
        int ws_slots = robots;
        if (ws_per > 0) {
            const std::size_t max_slots = std::max<std::size_t>(1, (free_b / 2) / ws_per);
            ws_slots = static_cast<int>(std::min<std::size_t>(ru, max_slots));
        }
        DevBuf<unsigned char> d_ws(ws_per > 0 ? static_cast<std::size_t>(ws_slots) * ws_per : 0);
        DevBuf<Scalar> d_fext(ru * 6 * kNb);
        cuda_check(cudaMemset(d_fext.ptr, 0, ru * 6 * kNb * sizeof(Scalar)), "zero fext");
        const Scalar gravity = static_cast<Scalar>(-9.81);

        const dim3 grid_ws(static_cast<unsigned>(std::max(1, std::min(robots, ws_slots))), 1, 1);

        auto clamped_thr = [](const void* fn, int n) -> dim3 {
            return grid::grid_host_clamp_threads(fn, dim3(static_cast<unsigned>(n), 1, 1));
        };

        constexpr int kTierAba = grid::launch_cfg<grid::GRID_ALGO_ABA>::TIER;
        constexpr int kTierCrba = grid::launch_cfg<grid::GRID_ALGO_CRBA>::TIER;
        constexpr int kTierMinv = grid::launch_cfg<grid::GRID_ALGO_MINV>::TIER;
        constexpr int kTierId = grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS>::TIER;
        constexpr int kTierIdg = grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS_GRADIENT>::TIER;
        constexpr int kTierFdg = grid::launch_cfg<grid::GRID_ALGO_FORWARD_DYNAMICS_GRADIENT>::TIER;

        using IdFn = void (*)(Scalar*, const Scalar*, int, const Scalar*, Scalar*,
            const grid::robotModel<Scalar>*, Scalar, int);
        using IdgFn = void (*)(Scalar*, unsigned char*, const Scalar*, int, const Scalar*, Scalar*,
            const grid::robotModel<Scalar>*, Scalar, int);
        using FdgFn = void (*)(Scalar*, unsigned char*, const Scalar*, int, Scalar*,
            const grid::robotModel<Scalar>*, Scalar, int);

        const dim3 thr_aba
            = clamped_thr(reinterpret_cast<const void*>(grid::aba_kernel<Scalar, kTierAba>),
                grid::launch_cfg<grid::GRID_ALGO_ABA>::THREADS);
        const dim3 thr_crba
            = clamped_thr(reinterpret_cast<const void*>(grid::crba_kernel<Scalar, kTierCrba>),
                grid::launch_cfg<grid::GRID_ALGO_CRBA>::THREADS);
        const dim3 thr_minv
            = clamped_thr(reinterpret_cast<const void*>(grid::minv_kernel<Scalar, kTierMinv>),
                grid::launch_cfg<grid::GRID_ALGO_MINV>::THREADS);
        const dim3 thr_id = clamped_thr(reinterpret_cast<const void*>(static_cast<IdFn>(
                                            grid::inverse_dynamics_kernel<Scalar, kTierId>)),
            grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS>::THREADS);
        const dim3 thr_idg = clamped_thr(
            reinterpret_cast<const void*>(
                static_cast<IdgFn>(grid::inverse_dynamics_gradient_kernel<Scalar, kTierIdg>)),
            grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS_GRADIENT>::THREADS);
        const dim3 thr_fdg = clamped_thr(
            reinterpret_cast<const void*>(
                static_cast<FdgFn>(grid::forward_dynamics_gradient_kernel<Scalar, kTierFdg>)),
            grid::launch_cfg<grid::GRID_ALGO_FORWARD_DYNAMICS_GRADIENT>::THREADS);

        const std::size_t smem_aba = grid::ABA_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierAba>();
        const std::size_t smem_crba = grid::CRBA_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierCrba>();
        const std::size_t smem_minv = grid::MINV_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierMinv>();
        const std::size_t smem_id = grid::INVERSE_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<Scalar>();
        const std::size_t smem_idg
            = grid::INVERSE_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierIdg>();
        const std::size_t smem_fdg
            = grid::FORWARD_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierFdg>();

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
                cuda_check(cudaStreamSynchronize(stream), "final sync");
            }
        };

        // ---- sim ----
        if (opt.problem == "sim") {
            const std::vector<Scalar> h_q0 = cast_vec<Scalar>(inputs.at("q"));
            const std::vector<Scalar> h_v0 = cast_vec<Scalar>(inputs.at("v"));
            const std::vector<Scalar> h_target = cast_vec<Scalar>(inputs.at("q_target"));
            const std::vector<Scalar> h_kp = cast_vec<Scalar>(inputs.at("kp"));
            const std::vector<Scalar> h_kd = cast_vec<Scalar>(inputs.at("kd"));

            DevBuf<Scalar> d_q0(ru * kNj), d_v0(ru * kNv), d_target(ru * kAct), d_kp(kAct),
                d_kd(kAct);
            d_q0.upload(h_q0);
            d_v0.upload(h_v0);
            d_target.upload(h_target);
            d_kp.upload(h_kp);
            d_kd.upload(h_kd);
            DevBuf<Scalar> d_qa(ru * kNj), d_qb(ru * kNj), d_va(ru * kNv), d_vb(ru * kNv);
            DevBuf<Scalar> d_q_qd_u(ru * kStride), d_a(ru * kNj);
            PinnedBuf<Scalar> p_q0(h_q0), p_v0(h_v0), p_qout(ru * kNj), p_vout(ru * kNv);

            const Scalar dt = static_cast<Scalar>(kDt);
            const int g_r = grid_for(ru);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemcpyAsync(d_qa.ptr, d_q0.ptr, ru * kNj * sizeof(Scalar),
                               cudaMemcpyDeviceToDevice, s),
                    "reset q");
                cuda_check(cudaMemcpyAsync(d_va.ptr, d_v0.ptr, ru * kNv * sizeof(Scalar),
                               cudaMemcpyDeviceToDevice, s),
                    "reset v");
                Scalar* qc = d_qa.ptr;
                Scalar* qn = d_qb.ptr;
                Scalar* vc = d_va.ptr;
                Scalar* vn = d_vb.ptr;
                for (int step = 0; step < kSimSteps; ++step) {
                    pack_pd_and_state_kernel<Scalar><<<g_r, kBlock, 0, s>>>(
                        robots, qc, vc, d_target.ptr, d_kp.ptr, d_kd.ptr, d_q_qd_u.ptr);
                    grid::aba_kernel<Scalar, kTierAba><<<grid_ws, thr_aba, smem_aba, s>>>(d_a.ptr,
                        d_ws.ptr, d_q_qd_u.ptr, kStride, d_fext.ptr, d_robot, gravity, robots);
                    euler_step_kernel<Scalar>
                        <<<g_r, kBlock, 0, s>>>(robots, dt, qc, vc, d_a.ptr, qn, vn);
                    std::swap(qc, qn);
                    std::swap(vc, vn);
                }
            };
            Scalar* fq = (kSimSteps % 2 == 0) ? d_qa.ptr : d_qb.ptr;
            Scalar* fv = (kSimSteps % 2 == 0) ? d_va.ptr : d_vb.ptr;

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * kNj * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q");
                cuda_check(cudaMemcpyAsync(d_v0.ptr, p_v0.ptr, ru * kNv * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D v");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_qout.ptr, fq, ru * kNj * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H q");
                cuda_check(cudaMemcpyAsync(p_vout.ptr, fv, ru * kNv * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H v");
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

        // ---- trajopt_fd / trajopt_id ----
        if (opt.problem == "trajopt_fd" || opt.problem == "trajopt_id") {
            const bool fd = (opt.problem == "trajopt_fd");
            const std::size_t m2 = static_cast<std::size_t>(kNv) * kNv;
            const std::vector<Scalar> h_q = cast_vec<Scalar>(inputs.at("q"));
            const std::vector<Scalar> h_v = cast_vec<Scalar>(inputs.at("v"));
            const std::vector<Scalar> h_x = cast_vec<Scalar>(inputs.at(fd ? "tau" : "a"));

            DevBuf<Scalar> d_q(ru * kNj), d_v(ru * kNv), d_x(ru * kNv);
            d_q.upload(h_q);
            d_v.upload(h_v);
            d_x.upload(h_x);
            DevBuf<Scalar> d_q_qd_u(ru * kStride), d_qdd_p(ru * kNj);
            DevBuf<Scalar> d_out_x(ru * kNj), d_grad(ru * 2 * m2), d_dx(ru * m2);
            const int g_r = grid_for(ru);
            pack_q_v_u_kernel<Scalar>
                <<<g_r, kBlock, 0, stream>>>(robots, d_q.ptr, d_v.ptr, d_x.ptr, d_q_qd_u.ptr);
            if (!fd) {
                pack_qdd_kernel<Scalar><<<g_r, kBlock, 0, stream>>>(robots, d_x.ptr, d_qdd_p.ptr);
            }
            cuda_check(cudaStreamSynchronize(stream), "pack sync");

            PinnedBuf<Scalar> p_q(h_q), p_v(h_v), p_x(h_x);
            PinnedBuf<Scalar> p_outx(ru * kNj), p_grad(ru * 2 * m2), p_dx(ru * m2);

            auto enqueue = [&](cudaStream_t s) {
                if (fd) {
                    grid::aba_kernel<Scalar, kTierAba>
                        <<<grid_ws, thr_aba, smem_aba, s>>>(d_out_x.ptr, d_ws.ptr, d_q_qd_u.ptr,
                            kStride, d_fext.ptr, d_robot, gravity, robots);
                    grid::forward_dynamics_gradient_kernel<Scalar, kTierFdg>
                        <<<grid_ws, thr_fdg, smem_fdg, s>>>(d_grad.ptr, d_ws.ptr, d_q_qd_u.ptr,
                            kStride, d_fext.ptr, d_robot, gravity, robots);
                    grid::minv_kernel<Scalar, kTierMinv><<<grid_ws, thr_minv, smem_minv, s>>>(
                        d_dx.ptr, d_ws.ptr, d_q_qd_u.ptr, kStride, d_robot, robots);
                } else {
                    grid::inverse_dynamics_kernel<Scalar, kTierId>
                        <<<grid_ws, thr_id, smem_id, s>>>(d_out_x.ptr, d_q_qd_u.ptr, kStride,
                            d_qdd_p.ptr, d_fext.ptr, d_robot, gravity, robots);
                    grid::inverse_dynamics_gradient_kernel<Scalar, kTierIdg>
                        <<<grid_ws, thr_idg, smem_idg, s>>>(d_grad.ptr, d_ws.ptr, d_q_qd_u.ptr,
                            kStride, d_qdd_p.ptr, d_fext.ptr, d_robot, gravity, robots);
                    grid::crba_kernel<Scalar, kTierCrba><<<grid_ws, thr_crba, smem_crba, s>>>(
                        d_dx.ptr, d_ws.ptr, d_q_qd_u.ptr, kStride, d_robot, gravity, robots);
                }
            };

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q.ptr, p_q.ptr, ru * kNj * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q");
                cuda_check(cudaMemcpyAsync(d_v.ptr, p_v.ptr, ru * kNv * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D v");
                cuda_check(cudaMemcpyAsync(d_x.ptr, p_x.ptr, ru * kNv * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D x");
                pack_q_v_u_kernel<Scalar>
                    <<<g_r, kBlock, 0, stream>>>(robots, d_q.ptr, d_v.ptr, d_x.ptr, d_q_qd_u.ptr);
                if (!fd) {
                    pack_qdd_kernel<Scalar>
                        <<<g_r, kBlock, 0, stream>>>(robots, d_x.ptr, d_qdd_p.ptr);
                }
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_outx.ptr, d_out_x.ptr, ru * kNj * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H x");
                cuda_check(cudaMemcpyAsync(p_grad.ptr, d_grad.ptr, ru * 2 * m2 * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H grad");
                cuda_check(cudaMemcpyAsync(p_dx.ptr, d_dx.ptr, ru * m2 * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H dx");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                outputs["x_pitched"] = d_out_x.download_double();
                outputs["grad"] = d_grad.download_double();
                outputs["dx_raw"] = d_dx.download_double();
            }
            cudaStreamDestroy(stream);
            return;
        }

        // ---- bptt ----
        if (opt.problem == "bptt") {
            const std::vector<Scalar> h_q0 = cast_vec<Scalar>(inputs.at("q"));
            const std::vector<Scalar> h_v0 = cast_vec<Scalar>(inputs.at("v"));
            const std::vector<Scalar> h_target = cast_vec<Scalar>(inputs.at("q_target"));
            const auto& inertia_d = inputs.at("inertia");
            std::vector<Scalar> h_cscale(kAct);
            for (int j = 0; j < kAct; ++j) {
                h_cscale[j] = static_cast<Scalar>(kBpttControlScale * inertia_d[j]);
            }

            DevBuf<Scalar> d_q0(ru * kNj), d_v0(ru * kNv), d_target(ru * kAct), d_cscale(kAct);
            d_q0.upload(h_q0);
            d_v0.upload(h_v0);
            d_target.upload(h_target);
            d_cscale.upload(h_cscale);

            const std::size_t total_u = static_cast<std::size_t>(kBpttSteps) * ru * kAct;
            const std::size_t m2 = static_cast<std::size_t>(kNv) * kNv;
            DevBuf<Scalar> d_u(total_u), d_ubar(total_u);
            DevBuf<Scalar> d_qhist(static_cast<std::size_t>(kBpttSteps + 1) * ru * kNj);
            DevBuf<Scalar> d_vhist(static_cast<std::size_t>(kBpttSteps + 1) * ru * kNv);
            DevBuf<Scalar> d_q_qd_u_hist(static_cast<std::size_t>(kBpttSteps) * ru * kStride);
            DevBuf<Scalar> d_a(ru * kNj), d_fdg(ru * 2 * m2), d_minv(ru * m2);
            DevBuf<Scalar> d_qba(ru * kNv), d_qbb(ru * kNv), d_vba(ru * kNv), d_vbb(ru * kNv);
            DevBuf<double> d_sacc(1), d_eacc(1), d_losses(kBpttIterations);

            PinnedBuf<Scalar> p_q0(h_q0), p_v0(h_v0), p_uout(total_u);
            PinnedBuf<double> p_losses(kBpttIterations);

            const Scalar dt = static_cast<Scalar>(kDt);
            const Scalar effort_w = static_cast<Scalar>(kBpttEffortWeight);
            const Scalar lr = static_cast<Scalar>(kBpttLearningRate);
            const Scalar loss_qscale = static_cast<Scalar>(2.0 / static_cast<double>(kBpttSteps));
            const int g_r = grid_for(ru);
            const int g_nj = grid_for(ru * kAct);
            const int g_u = grid_for(total_u);

            auto enqueue = [&](cudaStream_t s) {
                cuda_check(cudaMemsetAsync(d_u.ptr, 0, total_u * sizeof(Scalar), s), "zero u");
                for (int iter = 0; iter < kBpttIterations; ++iter) {
                    cuda_check(cudaMemcpyAsync(d_qhist.ptr, d_q0.ptr, ru * kNj * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice, s),
                        "init q0");
                    cuda_check(cudaMemcpyAsync(d_vhist.ptr, d_v0.ptr, ru * kNv * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice, s),
                        "init v0");
                    cuda_check(cudaMemsetAsync(d_sacc.ptr, 0, sizeof(double), s), "zero sacc");
                    cuda_check(cudaMemsetAsync(d_eacc.ptr, 0, sizeof(double), s), "zero eacc");

                    // Forward
                    for (int k = 0; k < kBpttSteps; ++k) {
                        const Scalar* qk = d_qhist.ptr + static_cast<std::size_t>(k) * ru * kNj;
                        Scalar* qn = d_qhist.ptr + static_cast<std::size_t>(k + 1) * ru * kNj;
                        const Scalar* vk = d_vhist.ptr + static_cast<std::size_t>(k) * ru * kNv;
                        Scalar* vn = d_vhist.ptr + static_cast<std::size_t>(k + 1) * ru * kNv;
                        Scalar* qvu
                            = d_q_qd_u_hist.ptr + static_cast<std::size_t>(k) * ru * kStride;
                        const Scalar* uk = d_u.ptr + static_cast<std::size_t>(k) * ru * kAct;

                        bptt_pack_state_kernel<Scalar>
                            <<<g_r, kBlock, 0, s>>>(robots, qk, vk, uk, d_cscale.ptr, qvu);
                        grid::aba_kernel<Scalar, kTierAba><<<grid_ws, thr_aba, smem_aba, s>>>(
                            d_a.ptr, d_ws.ptr, qvu, kStride, d_fext.ptr, d_robot, gravity, robots);
                        euler_step_kernel<Scalar>
                            <<<g_r, kBlock, 0, s>>>(robots, dt, qk, vk, d_a.ptr, qn, vn);
                        bptt_step_loss_kernel<Scalar>
                            <<<g_nj, kBlock, 0, s>>>(robots, qn, d_target.ptr, d_sacc.ptr);
                    }
                    bptt_init_ubar_effort_kernel<Scalar><<<g_u, kBlock, 0, s>>>(
                        static_cast<int>(total_u), effort_w, d_u.ptr, d_ubar.ptr, d_eacc.ptr);
                    bptt_store_loss_kernel<<<1, 1, 0, s>>>(iter,
                        1.0 / static_cast<double>(kBpttSteps), kBpttEffortWeight, d_sacc.ptr,
                        d_eacc.ptr, d_losses.ptr);

                    // Backward
                    cuda_check(cudaMemsetAsync(d_qba.ptr, 0, ru * kNv * sizeof(Scalar), s), "qb0");
                    cuda_check(cudaMemsetAsync(d_vba.ptr, 0, ru * kNv * sizeof(Scalar), s), "vb0");
                    Scalar* qbc = d_qba.ptr;
                    Scalar* qbn = d_qbb.ptr;
                    Scalar* vbc = d_vba.ptr;
                    Scalar* vbn = d_vbb.ptr;
                    for (int k = kBpttSteps - 1; k >= 0; --k) {
                        const Scalar* qn = d_qhist.ptr + static_cast<std::size_t>(k + 1) * ru * kNj;
                        const Scalar* vn = d_vhist.ptr + static_cast<std::size_t>(k + 1) * ru * kNv;
                        const Scalar* qvu
                            = d_q_qd_u_hist.ptr + static_cast<std::size_t>(k) * ru * kStride;
                        Scalar* ubk = d_ubar.ptr + static_cast<std::size_t>(k) * ru * kAct;

                        grid::forward_dynamics_gradient_kernel<Scalar, kTierFdg>
                            <<<grid_ws, thr_fdg, smem_fdg, s>>>(d_fdg.ptr, d_ws.ptr, qvu, kStride,
                                d_fext.ptr, d_robot, gravity, robots);
                        grid::minv_kernel<Scalar, kTierMinv><<<grid_ws, thr_minv, smem_minv, s>>>(
                            d_minv.ptr, d_ws.ptr, qvu, kStride, d_robot, robots);
                        bptt_backward_step_kernel<Scalar><<<g_r, kBlock, 0, s>>>(robots, dt,
                            loss_qscale, qn, d_target.ptr, vn, d_cscale.ptr, d_fdg.ptr, d_minv.ptr,
                            qbc, vbc, qbn, vbn, ubk);
                        std::swap(qbc, qbn);
                        std::swap(vbc, vbn);
                    }
                    bptt_u_update_kernel<Scalar>
                        <<<g_u, kBlock, 0, s>>>(static_cast<int>(total_u), lr, d_ubar.ptr, d_u.ptr);
                }
            };

            auto e2e = [&](const GraphOrStream& runner) {
                cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * kNj * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D q0");
                cuda_check(cudaMemcpyAsync(d_v0.ptr, p_v0.ptr, ru * kNv * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream),
                    "H2D v0");
                runner.launch(enqueue);
                cuda_check(cudaMemcpyAsync(p_losses.ptr, d_losses.ptr,
                               kBpttIterations * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "D2H losses");
                cuda_check(cudaMemcpyAsync(p_uout.ptr, d_u.ptr, total_u * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream),
                    "D2H u");
                cuda_check(cudaStreamSynchronize(stream), "e2e sync");
            };

            emit_both(enqueue, e2e);
            if (!opt.outputs_path.empty()) {
                outputs["loss"] = d_losses.download_double();
                outputs["u_srj"] = d_u.download_double();
            }
            cudaStreamDestroy(stream);
            return;
        }

        cudaStreamDestroy(stream);
        throw std::runtime_error("unsupported dynamics problem: " + opt.problem);
    }

#else

    // ======================== IK MODE (ik) ========================

    constexpr int kNumEes = GRID_RBD_NUM_EES;

    template <class T> __device__ inline void dev_cholesky_factor(int n, T* L)
    {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                T sum = L[i * n + j];
                for (int k = 0; k < j; ++k) {
                    sum -= L[i * n + k] * L[j * n + k];
                }
                L[i * n + j] = (i == j) ? ((sum > T(0)) ? sqrt(sum) : T(0)) : (sum / L[j * n + j]);
            }
        }
    }

    template <class T>
    __device__ inline void dev_cholesky_solve(int n, const T* L, const T* b, T* x)
    {
        for (int i = 0; i < n; ++i) {
            T sum = b[i];
            for (int k = 0; k < i; ++k) {
                sum -= L[i * n + k] * x[k];
            }
            x[i] = sum / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            T sum = x[i];
            for (int k = i + 1; k < n; ++k) {
                sum -= L[k * n + i] * x[k];
            }
            x[i] = sum / L[i * n + i];
        }
    }

    template <class T>
    __global__ void grid_ik_forward_step_kernel(int robots, int n_sites, bool has_placements,
        T damping, const int* leaf_idx, const T* placements, const T* q_in, const T* ee_pose,
        const T* ee_grad, const T* target_p, const T* target_r, T* jac_out, T* L_out, T* step_out,
        T* dq_out, T* q_next)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const int rows = 6 * n_sites;
        T* jac = jac_out + static_cast<std::size_t>(r) * rows * kNv;
        T* L = L_out + static_cast<std::size_t>(r) * rows * rows;
        T* step = step_out + static_cast<std::size_t>(r) * rows;
        T* dq = dq_out + static_cast<std::size_t>(r) * kNv;

        T err[32];
        for (int f = 0; f < n_sites; ++f) {
            const int e = leaf_idx[f];
            const T* ep = ee_pose + (static_cast<std::size_t>(r) * kNumEes + e) * 6;
            const T px = ep[0], py = ep[1], pz = ep[2];
            const T roll = ep[3], pitch = ep[4], yaw = ep[5];
            const T cr = cos(roll), sr = sin(roll);
            const T cp = cos(pitch), sp = sin(pitch);
            const T cy = cos(yaw), sy = sin(yaw);

            T Rl[9] = { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp,
                sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr };
            // E = rates(roll, pitch, yaw)
            const T E[9] = { cy * cp, -sy, T(0), sy * cp, cy, T(0), -sp, T(0), T(1) };

            T R[9];
            T pos[3] = { px, py, pz };
            T off[3] = { T(0), T(0), T(0) };
            if (has_placements) {
                const T* pl = placements + static_cast<std::size_t>(f) * 16;
                const T toff[3] = { pl[3], pl[7], pl[11] };
                for (int i = 0; i < 3; ++i) {
                    off[i] = Rl[i * 3 + 0] * toff[0] + Rl[i * 3 + 1] * toff[1]
                        + Rl[i * 3 + 2] * toff[2];
                    pos[i] += off[i];
                    for (int j = 0; j < 3; ++j) {
                        R[i * 3 + j] = Rl[i * 3 + 0] * pl[0 * 4 + j] + Rl[i * 3 + 1] * pl[1 * 4 + j]
                            + Rl[i * 3 + 2] * pl[2 * 4 + j];
                    }
                }
            } else {
                for (int i = 0; i < 9; ++i) {
                    R[i] = Rl[i];
                }
            }

            const T* tp = target_p + (static_cast<std::size_t>(r) * n_sites + f) * 3;
            const T* tr = target_r + (static_cast<std::size_t>(r) * n_sites + f) * 9;
            err[f * 6 + 0] = tp[0] - pos[0];
            err[f * 6 + 1] = tp[1] - pos[1];
            err[f * 6 + 2] = tp[2] - pos[2];
            const T rel21 = tr[6] * R[3] + tr[7] * R[4] + tr[8] * R[5];
            const T rel12 = tr[3] * R[6] + tr[4] * R[7] + tr[5] * R[8];
            const T rel02 = tr[0] * R[6] + tr[1] * R[7] + tr[2] * R[8];
            const T rel20 = tr[6] * R[0] + tr[7] * R[1] + tr[8] * R[2];
            const T rel10 = tr[3] * R[0] + tr[4] * R[1] + tr[5] * R[2];
            const T rel01 = tr[0] * R[3] + tr[1] * R[4] + tr[2] * R[5];
            err[f * 6 + 3] = T(0.5) * (rel21 - rel12);
            err[f * 6 + 4] = T(0.5) * (rel02 - rel20);
            err[f * 6 + 5] = T(0.5) * (rel10 - rel01);

            // GRiD ee_grad layout: [((r * kNumEes + e) * kNv + col) * 6 + row]
            const T* eg = ee_grad + (static_cast<std::size_t>(r) * kNumEes + e) * kNv * 6;
            for (int c = 0; c < kNv; ++c) {
                const T* gc = eg + c * 6;
                const T jang[3] = { E[0] * gc[3] + E[1] * gc[4] + E[2] * gc[5],
                    E[3] * gc[3] + E[4] * gc[4] + E[5] * gc[5],
                    E[6] * gc[3] + E[7] * gc[4] + E[8] * gc[5] };
                T jlin[3] = { gc[0], gc[1], gc[2] };
                if (has_placements) {
                    T oxa[3];
                    cross3(off, jang, oxa);
                    jlin[0] -= oxa[0];
                    jlin[1] -= oxa[1];
                    jlin[2] -= oxa[2];
                }
                jac[(f * 6 + 0) * kNv + c] = jlin[0];
                jac[(f * 6 + 1) * kNv + c] = jlin[1];
                jac[(f * 6 + 2) * kNv + c] = jlin[2];
                jac[(f * 6 + 3) * kNv + c] = jang[0];
                jac[(f * 6 + 4) * kNv + c] = jang[1];
                jac[(f * 6 + 5) * kNv + c] = jang[2];
            }
        }

        for (int i = 0; i < rows; ++i) {
            const T* ji = jac + i * kNv;
            for (int j = 0; j <= i; ++j) {
                const T* jj = jac + j * kNv;
                T s = T(0);
                for (int c = 0; c < kNv; ++c) {
                    s += ji[c] * jj[c];
                }
                if (i == j) {
                    s += damping;
                }
                L[i * rows + j] = s;
            }
        }
        dev_cholesky_factor(rows, L);
        dev_cholesky_solve(rows, L, err, step);

        for (int c = 0; c < kNv; ++c) {
            T s = T(0);
            for (int i = 0; i < rows; ++i) {
                s += jac[i * kNv + c] * step[i];
            }
            dq[c] = s;
        }
        grid_integrate_robot(q_in + static_cast<std::size_t>(r) * kNj, dq, T(1),
            q_next + static_cast<std::size_t>(r) * kNj);
    }

    template <class T>
    __global__ void grid_ik_init_qbar_kernel(int robots, const T* q, const T* goal, T* q_bar)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= robots * kNv) {
            return;
        }
        const int r = idx / kNv;
        const int d = idx - r * kNv;
        if (d < kJv) {
            q_bar[idx] = T(0);
        } else {
            const int j = d - kJv;
            q_bar[idx] = T(2) * (q[r * kNj + kJq + j] - goal[r * kAct + j]);
        }
    }

    template <class T>
    __global__ void grid_ik_backward_step_kernel(int robots, int n_sites, bool has_placements,
        const int* leaf_idx, const T* placements, const T* ee_pose, const T* ee_grad,
        const T* ee_hess, const T* jac_all, const T* L_all, const T* step_all, const T* dq_all,
        const T* target_r, const T* qbar_in, T* qbar_out, T* target_p_bar, T* target_r_bar)
    {
        const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (r >= robots) {
            return;
        }
        const int rows = 6 * n_sites;
        const T* jac = jac_all + static_cast<std::size_t>(r) * rows * kNv;
        const T* L = L_all + static_cast<std::size_t>(r) * rows * rows;
        const T* step = step_all + static_cast<std::size_t>(r) * rows;
        const T* dq = dq_all + static_cast<std::size_t>(r) * kNv;
        const T* qbi = qbar_in + static_cast<std::size_t>(r) * kNv;
        T* qbo = qbar_out + static_cast<std::size_t>(r) * kNv;

        // 1) integrate_vjp: (q_bar_k, dq_bar) from qbi
        T dq_bar[kNv];
        grid_integrate_vjp_robot(dq, T(1), qbi, qbo, dq_bar, /*add_vbar=*/false);

        // 2) err_bar = (J J^T + lam I)^{-1} (J dq_bar), u = dq_bar - J^T err_bar
        T rhs[32], err_bar[32];
        for (int i = 0; i < rows; ++i) {
            const T* ji = jac + i * kNv;
            T s = T(0);
            for (int c = 0; c < kNv; ++c) {
                s += ji[c] * dq_bar[c];
            }
            rhs[i] = s;
        }
        dev_cholesky_solve(rows, L, rhs, err_bar);

        T u[kNv];
        for (int c = 0; c < kNv; ++c) {
            T s = T(0);
            for (int i = 0; i < rows; ++i) {
                s += jac[i * kNv + c] * err_bar[i];
            }
            u[c] = dq_bar[c] - s;
        }

        // Accumulate floating-base Lie-bracket moment M[6x6] across sites if kFloating.
        T moment[36];
        if constexpr (kFloating) {
            for (int i = 0; i < 36; ++i) {
                moment[i] = T(0);
            }
        }

        const T* hess_r = ee_hess
            + static_cast<std::size_t>(r) * (6 * kNumEes) * static_cast<std::size_t>(kNv) * kNv;

        for (int f = 0; f < n_sites; ++f) {
            const int e = leaf_idx[f];
            const T* ep = ee_pose + (static_cast<std::size_t>(r) * kNumEes + e) * 6;
            const T roll = ep[3], pitch = ep[4], yaw = ep[5];
            const T cr = cos(roll), sr = sin(roll);
            const T cp = cos(pitch), sp = sin(pitch);
            const T cy = cos(yaw), sy = sin(yaw);

            const T Rl[9] = { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp,
                sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr };
            const T E[9] = { cy * cp, -sy, T(0), sy * cp, cy, T(0), -sp, T(0), T(1) };

            T R[9];
            T off[3] = { T(0), T(0), T(0) };
            const T* pl
                = has_placements ? (placements + static_cast<std::size_t>(f) * 16) : nullptr;
            if (has_placements) {
                const T toff[3] = { pl[3], pl[7], pl[11] };
                for (int i = 0; i < 3; ++i) {
                    off[i] = Rl[i * 3 + 0] * toff[0] + Rl[i * 3 + 1] * toff[1]
                        + Rl[i * 3 + 2] * toff[2];
                    for (int j = 0; j < 3; ++j) {
                        R[i * 3 + j] = Rl[i * 3 + 0] * pl[0 * 4 + j] + Rl[i * 3 + 1] * pl[1 * 4 + j]
                            + Rl[i * 3 + 2] * pl[2 * 4 + j];
                    }
                }
            } else {
                for (int i = 0; i < 9; ++i) {
                    R[i] = Rl[i];
                }
            }

            const T* eb = err_bar + f * 6;
            const T* st = step + f * 6;
            const T* tr = target_r + (static_cast<std::size_t>(r) * n_sites + f) * 9;
            T* tpb = target_p_bar + (static_cast<std::size_t>(r) * n_sites + f) * 3;
            T* trb = target_r_bar + (static_cast<std::size_t>(r) * n_sites + f) * 9;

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

            // R_bar = -(rb * tr), pos_bar = -eb[0..2]
            T Rbar[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    Rbar[i * 3 + j] = -(rb[i * 3 + 0] * tr[0 * 3 + j]
                        + rb[i * 3 + 1] * tr[1 * 3 + j] + rb[i * 3 + 2] * tr[2 * 3 + j]);
                }
            }
            const T p_bar[3] = { -eb[0], -eb[1], -eb[2] };

            // Backprop through placement + E to get Rl_bar, E_bar, and J_raw_bar[6, kNv].
            T Rl_bar[9];
            T off_bar[3] = { p_bar[0], p_bar[1], p_bar[2] };
            T E_bar[9] = { T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0) };

            const T* eg = ee_grad + (static_cast<std::size_t>(r) * kNumEes + e) * kNv * 6;
            const T* jang_rows = jac + (f * 6 + 3) * kNv;

            for (int c = 0; c < kNv; ++c) {
                const T uc = u[c], dc = dq[c];
                const T jl_b[3]
                    = { st[0] * uc - eb[0] * dc, st[1] * uc - eb[1] * dc, st[2] * uc - eb[2] * dc };
                T ja_b[3]
                    = { st[3] * uc - eb[3] * dc, st[4] * uc - eb[4] * dc, st[5] * uc - eb[5] * dc };
                if (has_placements) {
                    const T ja_c[3] = { jang_rows[0 * kNv + c], jang_rows[1 * kNv + c],
                        jang_rows[2 * kNv + c] };
                    T oxjl[3], jl_x_ja[3];
                    cross3(off, jl_b, oxjl);
                    cross3(jl_b, ja_c, jl_x_ja);
                    for (int i = 0; i < 3; ++i) {
                        ja_b[i] += oxjl[i];
                        off_bar[i] += jl_x_ja[i];
                    }
                }
                const T* gc = eg + c * 6;
                // E_bar += outer(ja_b, gc[3..5])
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        E_bar[i * 3 + j] += ja_b[i] * gc[3 + j];
                    }
                }
                // J_raw_bar[:, c] = [jl_b; E^T * ja_b]
                T jraw_b[6];
                jraw_b[0] = jl_b[0];
                jraw_b[1] = jl_b[1];
                jraw_b[2] = jl_b[2];
                for (int j = 0; j < 3; ++j) {
                    jraw_b[3 + j]
                        = E[0 * 3 + j] * ja_b[0] + E[1 * 3 + j] * ja_b[1] + E[2 * 3 + j] * ja_b[2];
                }
                // Contract J_raw_bar[:, c] with ee_hess[(e*6 + k), c, w] -> qbo[w]
                for (int k = 0; k < 6; ++k) {
                    const T jb = jraw_b[k];
                    const T* h_row = hess_r + (static_cast<std::size_t>(e * 6 + k) * kNv + c) * kNv;
                    for (int w = 0; w < kNv; ++w) {
                        qbo[w] += jb * h_row[w];
                    }
                }
                // Floating-base Lie-bracket moment[i, c] += sum_k J_raw[e, k, i] * jraw_b[k]
                if constexpr (kFloating) {
                    if (c < 6) {
                        for (int i = 0; i < 6; ++i) {
                            const T* gi = eg + i * 6;
                            T s = T(0);
                            for (int k = 0; k < 6; ++k) {
                                s += gi[k] * jraw_b[k];
                            }
                            moment[i * 6 + c] += s;
                        }
                    }
                }
            }

            if (has_placements) {
                const T toff[3] = { pl[3], pl[7], pl[11] };
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        Rl_bar[i * 3 + j] = Rbar[i * 3 + 0] * pl[j * 4 + 0]
                            + Rbar[i * 3 + 1] * pl[j * 4 + 1] + Rbar[i * 3 + 2] * pl[j * 4 + 2]
                            + off_bar[i] * toff[j];
                    }
                }
            } else {
                for (int i = 0; i < 9; ++i) {
                    Rl_bar[i] = Rbar[i];
                }
            }

            // Derivatives of Rl(r,p,y) and E(r,p,y) w.r.t. (roll, pitch, yaw)
            const T dR_dr[9] = { T(0), cy * sp * cr + sy * sr, -cy * sp * sr + sy * cr, T(0),
                sy * sp * cr - cy * sr, -sy * sp * sr - cy * cr, T(0), cp * cr, -cp * sr };
            const T dR_dp[9] = { -cy * sp, cy * cp * sr, cy * cp * cr, -sy * sp, sy * cp * sr,
                sy * cp * cr, -cp, -sp * sr, -sp * cr };
            const T dR_dy[9] = { -sy * cp, -sy * sp * sr - cy * cr, -sy * sp * cr + cy * sr,
                cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, T(0), T(0), T(0) };

            T roll_b = T(0), pitch_b = T(0), yaw_b = T(0);
            for (int i = 0; i < 9; ++i) {
                roll_b += Rl_bar[i] * dR_dr[i];
                pitch_b += Rl_bar[i] * dR_dp[i];
                yaw_b += Rl_bar[i] * dR_dy[i];
            }
            // E = [cy*cp, -sy, 0; sy*cp, cy, 0; -sp, 0, 1]
            pitch_b += E_bar[0] * (-cy * sp) + E_bar[3] * (-sy * sp) + E_bar[6] * (-cp);
            yaw_b += E_bar[0] * (-sy * cp) + E_bar[1] * (-cy) + E_bar[3] * (cy * cp)
                + E_bar[4] * (-sy);

            const T pose_b[6] = { p_bar[0], p_bar[1], p_bar[2], roll_b, pitch_b, yaw_b };
            // qbo[w] += sum_k pose_b[k] * J_raw[e, k, w]
            for (int w = 0; w < kNv; ++w) {
                const T* gw = eg + w * 6;
                T s = T(0);
                for (int k = 0; k < 6; ++k) {
                    s += pose_b[k] * gw[k];
                }
                qbo[w] += s;
            }
        }

        if constexpr (kFloating) {
            // Add 0.5 * sum_{i,j} moment[i,j] * ad(e_w)[i,j]
            // w in 0..2: ad[:3, 3:] = skew(e_w)
            qbo[0] += T(0.5) * (moment[2 * 6 + 4] - moment[1 * 6 + 5]);
            qbo[1] += T(0.5) * (moment[0 * 6 + 5] - moment[2 * 6 + 3]);
            qbo[2] += T(0.5) * (moment[1 * 6 + 3] - moment[0 * 6 + 4]);
            // w in 3..5: ad[:3, :3] = skew(e_{w-3}), ad[3:, 3:] = skew(e_{w-3})
            qbo[3] += T(0.5)
                * ((moment[2 * 6 + 1] - moment[1 * 6 + 2])
                    + (moment[5 * 6 + 4] - moment[4 * 6 + 5]));
            qbo[4] += T(0.5)
                * ((moment[0 * 6 + 2] - moment[2 * 6 + 0])
                    + (moment[3 * 6 + 5] - moment[5 * 6 + 3]));
            qbo[5] += T(0.5)
                * ((moment[1 * 6 + 0] - moment[0 * 6 + 1])
                    + (moment[4 * 6 + 3] - moment[3 * 6 + 4]));
        }
    }

    template <class T>
    __global__ void grid_ik_grad_theta_kernel(
        int count, const T* target_r_bar, const T* target_r, T* grad_theta)
    {
        const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (idx >= count) {
            return;
        }
        const T* trb = target_r_bar + static_cast<std::size_t>(idx) * 9;
        const T* tr = target_r + static_cast<std::size_t>(idx) * 9;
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

    void run_ik(const Options& opt, const ArrayMap& inputs, ArrayMap& outputs)
    {
        const char* failed_op = nullptr;
        if (grid::init_grid_kernel_attrs_checked<Scalar>(&failed_op) != cudaSuccess) {
            throw std::runtime_error(std::string("init_grid_kernel_attrs_checked failed at: ")
                + (failed_op ? failed_op : "unknown"));
        }

        grid::robotModel<Scalar>* d_robot = grid::init_robotModel<Scalar>();
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

        const int robots = opt.robots;
        const std::size_t ru = static_cast<std::size_t>(robots);
        std::size_t free_b = 0, total_b = 0;
        cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const std::size_t ws_per = grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<Scalar>();
        int ws_slots = robots;
        if (ws_per > 0) {
            const std::size_t max_slots = std::max<std::size_t>(1, (free_b / 2) / ws_per);
            ws_slots = static_cast<int>(std::min<std::size_t>(ru, max_slots));
        }
        DevBuf<unsigned char> d_ws(ws_per > 0 ? static_cast<std::size_t>(ws_slots) * ws_per : 0);

        const dim3 grid_r(static_cast<unsigned>(robots), 1, 1);
        const dim3 grid_ws(static_cast<unsigned>(std::max(1, std::min(robots, ws_slots))), 1, 1);

        constexpr int kTierPose = grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE>::TIER;
        constexpr int kTierGrad
            = grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE_GRADIENT>::TIER;
        constexpr int kTierHess = grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE_HESSIAN>::TIER;

        auto clamped_thr = [](const void* fn, int n) -> dim3 {
            return grid::grid_host_clamp_threads(fn, dim3(static_cast<unsigned>(n), 1, 1));
        };
        const dim3 thr_pose
            = clamped_thr((const void*)&grid::GRID_RBD_EE_POSE_KERNEL<Scalar, kTierPose>,
                grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE>::THREADS);
        const dim3 thr_grad
            = clamped_thr((const void*)&grid::GRID_RBD_EE_POSE_GRADIENT_KERNEL<Scalar, kTierGrad>,
                grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE_GRADIENT>::THREADS);
        const dim3 thr_hess
            = clamped_thr((const void*)&grid::GRID_RBD_EE_POSE_HESSIAN_KERNEL<Scalar, kTierHess>,
                grid::launch_cfg<grid::GRID_ALGO_END_EFFECTOR_POSE_HESSIAN>::THREADS);

        const std::size_t smem_pose = grid::END_EFFECTOR_POSE_DYNAMIC_SHARED_MEM_BYTES<Scalar>();
        const std::size_t smem_grad
            = grid::END_EFFECTOR_POSE_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierGrad>();
        const std::size_t smem_hess
            = grid::END_EFFECTOR_POSE_HESSIAN_DYNAMIC_SHARED_MEM_BYTES<Scalar, kTierHess>();

        const auto& leaf_d = inputs.at("leaf_idx");
        const int n_sites = static_cast<int>(leaf_d.size());
        const int rows = 6 * n_sites;
        std::vector<int> h_leaf(static_cast<std::size_t>(n_sites));
        for (int f = 0; f < n_sites; ++f) {
            h_leaf[static_cast<std::size_t>(f)] = static_cast<int>(leaf_d[f]);
        }
        const bool has_placements
            = (inputs.count("placements") && !inputs.at("placements").empty());
        const std::vector<Scalar> h_placements
            = has_placements ? cast_vec<Scalar>(inputs.at("placements")) : std::vector<Scalar>();

        const std::vector<Scalar> h_q0 = cast_vec<Scalar>(inputs.at("q"));
        const std::vector<Scalar> h_tp = cast_vec<Scalar>(inputs.at("target_p"));
        const std::vector<Scalar> h_tr = cast_vec<Scalar>(inputs.at("target_r"));
        const std::vector<Scalar> h_goal = cast_vec<Scalar>(inputs.at("goal"));

        DevBuf<int> d_leaf(static_cast<std::size_t>(n_sites));
        d_leaf.upload(h_leaf);
        DevBuf<Scalar> d_pl(h_placements.size());
        if (has_placements) {
            d_pl.upload(h_placements);
        }
        DevBuf<Scalar> d_q0(ru * kNj), d_tp(ru * n_sites * 3), d_tr(ru * n_sites * 9),
            d_goal(ru * kAct);
        d_q0.upload(h_q0);
        d_tp.upload(h_tp);
        d_tr.upload(h_tr);
        d_goal.upload(h_goal);

        const std::size_t pose_sz = ru * 6 * kNumEes;
        const std::size_t grad_sz = ru * 6 * kNumEes * kNv;
        const std::size_t hess_sz = ru * 6 * kNumEes * static_cast<std::size_t>(kNv) * kNv;
        const std::size_t jac_sz = ru * rows * kNv;
        const std::size_t L_sz = ru * rows * rows;
        const std::size_t step_sz = ru * rows;

        DevBuf<Scalar> d_qhist(static_cast<std::size_t>(kIkIterations + 1) * ru * kNj);
        DevBuf<Scalar> d_pose_hist(static_cast<std::size_t>(kIkIterations) * pose_sz);
        DevBuf<Scalar> d_grad_hist(static_cast<std::size_t>(kIkIterations) * grad_sz);
        DevBuf<Scalar> d_jac_hist(static_cast<std::size_t>(kIkIterations) * jac_sz);
        DevBuf<Scalar> d_L_hist(static_cast<std::size_t>(kIkIterations) * L_sz);
        DevBuf<Scalar> d_step_hist(static_cast<std::size_t>(kIkIterations) * step_sz);
        DevBuf<Scalar> d_dq_hist(static_cast<std::size_t>(kIkIterations) * ru * kNv);
        DevBuf<Scalar> d_hess(hess_sz), d_grad_scratch(grad_sz);

        DevBuf<Scalar> d_qba(ru * kNv), d_qbb(ru * kNv);
        DevBuf<Scalar> d_tp_bar(ru * n_sites * 3), d_tr_bar(ru * n_sites * 9),
            d_gtheta(ru * n_sites * 3);

        PinnedBuf<Scalar> p_q0(h_q0), p_tp(h_tp), p_tr(h_tr);
        PinnedBuf<Scalar> p_qout(ru * kNj), p_tpbar(ru * n_sites * 3), p_gtheta(ru * n_sites * 3);

        const Scalar damping = static_cast<Scalar>(kIkDamping);
        const int g_r = grid_for(ru);
        const int g_nv = grid_for(ru * kNv);
        const int g_sites = grid_for(ru * n_sites);

        auto enqueue = [&](cudaStream_t s) {
            cuda_check(cudaMemcpyAsync(d_qhist.ptr, d_q0.ptr, ru * kNj * sizeof(Scalar),
                           cudaMemcpyDeviceToDevice, s),
                "init q0");
            for (int iter = 0; iter < kIkIterations; ++iter) {
                Scalar* qk = d_qhist.ptr + static_cast<std::size_t>(iter) * ru * kNj;
                Scalar* qn = d_qhist.ptr + static_cast<std::size_t>(iter + 1) * ru * kNj;
                Scalar* ep = d_pose_hist.ptr + static_cast<std::size_t>(iter) * pose_sz;
                Scalar* eg = d_grad_hist.ptr + static_cast<std::size_t>(iter) * grad_sz;
                Scalar* jk = d_jac_hist.ptr + static_cast<std::size_t>(iter) * jac_sz;
                Scalar* Lk = d_L_hist.ptr + static_cast<std::size_t>(iter) * L_sz;
                Scalar* sk = d_step_hist.ptr + static_cast<std::size_t>(iter) * step_sz;
                Scalar* dqk = d_dq_hist.ptr + static_cast<std::size_t>(iter) * ru * kNv;

                grid::GRID_RBD_EE_POSE_KERNEL<Scalar, kTierPose>
                    <<<grid_r, thr_pose, smem_pose, s>>>(ep, qk, kNj, d_robot, robots);
                grid::GRID_RBD_EE_POSE_GRADIENT_KERNEL<Scalar, kTierGrad>
                    <<<grid_ws, thr_grad, smem_grad, s>>>(eg, d_ws.ptr, qk, kNj, d_robot, robots);
                grid_ik_forward_step_kernel<Scalar><<<g_r, kBlock, 0, s>>>(robots, n_sites,
                    has_placements, damping, d_leaf.ptr, d_pl.ptr, qk, ep, eg, d_tp.ptr, d_tr.ptr,
                    jk, Lk, sk, dqk, qn);
            }

            const Scalar* q_final
                = d_qhist.ptr + static_cast<std::size_t>(kIkIterations) * ru * kNj;
            grid_ik_init_qbar_kernel<Scalar>
                <<<g_nv, kBlock, 0, s>>>(robots, q_final, d_goal.ptr, d_qba.ptr);
            cuda_check(
                cudaMemsetAsync(d_tp_bar.ptr, 0, ru * n_sites * 3 * sizeof(Scalar), s), "zero tpb");
            cuda_check(
                cudaMemsetAsync(d_tr_bar.ptr, 0, ru * n_sites * 9 * sizeof(Scalar), s), "zero trb");

            Scalar* qbc = d_qba.ptr;
            Scalar* qbn = d_qbb.ptr;
            for (int iter = kIkIterations - 1; iter >= 0; --iter) {
                const Scalar* qk = d_qhist.ptr + static_cast<std::size_t>(iter) * ru * kNj;
                const Scalar* ep = d_pose_hist.ptr + static_cast<std::size_t>(iter) * pose_sz;
                const Scalar* eg = d_grad_hist.ptr + static_cast<std::size_t>(iter) * grad_sz;
                const Scalar* jk = d_jac_hist.ptr + static_cast<std::size_t>(iter) * jac_sz;
                const Scalar* Lk = d_L_hist.ptr + static_cast<std::size_t>(iter) * L_sz;
                const Scalar* sk = d_step_hist.ptr + static_cast<std::size_t>(iter) * step_sz;
                const Scalar* dqk = d_dq_hist.ptr + static_cast<std::size_t>(iter) * ru * kNv;

                grid::GRID_RBD_EE_POSE_HESSIAN_KERNEL<Scalar, kTierHess>
                    <<<grid_ws, thr_hess, smem_hess, s>>>(
                        d_hess.ptr, d_grad_scratch.ptr, d_ws.ptr, qk, kNj, d_robot, robots);
                grid_ik_backward_step_kernel<Scalar><<<g_r, kBlock, 0, s>>>(robots, n_sites,
                    has_placements, d_leaf.ptr, d_pl.ptr, ep, eg, d_hess.ptr, jk, Lk, sk, dqk,
                    d_tr.ptr, qbc, qbn, d_tp_bar.ptr, d_tr_bar.ptr);
                std::swap(qbc, qbn);
            }
            grid_ik_grad_theta_kernel<Scalar><<<g_sites, kBlock, 0, s>>>(
                static_cast<int>(ru * n_sites), d_tr_bar.ptr, d_tr.ptr, d_gtheta.ptr);
        };

        const Scalar* q_final = d_qhist.ptr + static_cast<std::size_t>(kIkIterations) * ru * kNj;
        auto e2e = [&](const GraphOrStream& runner) {
            cuda_check(cudaMemcpyAsync(d_q0.ptr, p_q0.ptr, ru * kNj * sizeof(Scalar),
                           cudaMemcpyHostToDevice, stream),
                "H2D q0");
            cuda_check(cudaMemcpyAsync(d_tp.ptr, p_tp.ptr, ru * n_sites * 3 * sizeof(Scalar),
                           cudaMemcpyHostToDevice, stream),
                "H2D tp");
            cuda_check(cudaMemcpyAsync(d_tr.ptr, p_tr.ptr, ru * n_sites * 9 * sizeof(Scalar),
                           cudaMemcpyHostToDevice, stream),
                "H2D tr");
            runner.launch(enqueue);
            cuda_check(cudaMemcpyAsync(p_qout.ptr, q_final, ru * kNj * sizeof(Scalar),
                           cudaMemcpyDeviceToHost, stream),
                "D2H q");
            cuda_check(cudaMemcpyAsync(p_tpbar.ptr, d_tp_bar.ptr, ru * n_sites * 3 * sizeof(Scalar),
                           cudaMemcpyDeviceToHost, stream),
                "D2H grad_p");
            cuda_check(cudaMemcpyAsync(p_gtheta.ptr, d_gtheta.ptr,
                           ru * n_sites * 3 * sizeof(Scalar), cudaMemcpyDeviceToHost, stream),
                "D2H grad_theta");
            cuda_check(cudaStreamSynchronize(stream), "e2e sync");
        };

        GraphOrStream runner(stream);
        runner.capture(enqueue);
        const double ms_c = time_gpu_compute_ms(
            stream, [&] { runner.launch(enqueue); }, opt.samples, opt.sample_ms, opt.warmup_ms,
            opt.max_call_s);
        std::printf("RESULT mode=compute ms=%.10g\n", ms_c);
        const double ms_e = time_gpu_e2e_ms(
            [&] { e2e(runner); }, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
        std::printf("RESULT mode=end-to-end ms=%.10g\n", ms_e);

        if (!opt.outputs_path.empty()) {
            runner.launch(enqueue);
            cuda_check(cudaStreamSynchronize(stream), "final sync");
            std::vector<Scalar> tmp(ru * kNj);
            cuda_check(
                cudaMemcpy(tmp.data(), q_final, ru * kNj * sizeof(Scalar), cudaMemcpyDeviceToHost),
                "D2H q_final");
            std::vector<double> qd(ru * kNj);
            for (std::size_t i = 0; i < ru * kNj; ++i) {
                qd[i] = static_cast<double>(tmp[i]);
            }
            outputs["q"] = std::move(qd);
            outputs["grad_p"] = d_tp_bar.download_double();
            outputs["grad_theta"] = d_gtheta.download_double();
        }
        cudaStreamDestroy(stream);
    }

#endif

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options opt = parse_args(argc, argv);
        const ArrayMap inputs = read_arrays(opt.inputs_path);
        ArrayMap outputs;
#ifndef GRID_PROB_MODE_IK
        run_dynamics(opt, inputs, outputs);
#else
        run_ik(opt, inputs, outputs);
#endif
        if (!opt.outputs_path.empty()) {
            write_arrays(opt.outputs_path, outputs);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "grid_problems error: " << e.what() << "\n";
        return 1;
    }
}
