// Pure C++ host whole-problem benchmark (Articulus scalar CPU, Articulus SIMD, and Pinocchio).
//
// Solves the exact seven whole-problem workloads of scripts/benchmarks/problems/spec.py:
//   sim, sim_dr, sim_contacts, trajopt_fd, trajopt_id, bptt, ik
// Reads canonical inputs from a binary file written by scripts/benchmarks/run_cpp_problems.py,
// times with steady_clock (zero Python overhead), and optionally dumps canonical outputs for
// problem_benchmark.py --check.

#include "problem_io.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/jacobian.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/articulus.hpp>
#include <articulus/io/urdf.hpp>
#include <articulus/simd.hpp>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/constrained-dynamics.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/loop-constrained-aba.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/parsers/urdf.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace articulus::problem_bench;

    constexpr int kChunk = 4;

    struct Options
    {
        std::string problem;
        std::string urdf;
        std::string backend = "simd"; // cpu | simd | pinocchio
        std::string precision = "double";
        std::string inputs_path;
        std::string outputs_path;
        std::string sites_path;
        std::string contact_kind;
        bool floating = false;
        int robots = 1;
        int threads = 1;
        int samples = 5;
        double sample_ms = 5.0;
        double warmup_ms = 10.0;
        double max_call_s = 10.0;
    };

    Options parse_args(int argc, char** argv)
    {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("Missing value for " + arg);
                }
                return argv[++i];
            };
            if (arg == "--problem") {
                o.problem = next();
            } else if (arg == "--urdf") {
                o.urdf = next();
            } else if (arg == "--backend") {
                o.backend = next();
            } else if (arg == "--precision") {
                o.precision = next();
            } else if (arg == "--inputs") {
                o.inputs_path = next();
            } else if (arg == "--outputs") {
                o.outputs_path = next();
            } else if (arg == "--sites") {
                o.sites_path = next();
            } else if (arg == "--contact-kind") {
                o.contact_kind = next();
            } else if (arg == "--floating") {
                o.floating = (std::stoi(next()) != 0);
            } else if (arg == "--robots") {
                o.robots = std::stoi(next());
            } else if (arg == "--threads") {
                o.threads = std::max(1, std::stoi(next()));
            } else if (arg == "--samples") {
                o.samples = std::stoi(next());
            } else if (arg == "--sample-ms") {
                o.sample_ms = std::stod(next());
            } else if (arg == "--warmup-ms") {
                o.warmup_ms = std::stod(next());
            } else if (arg == "--max-call-s") {
                o.max_call_s = std::stod(next());
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }
        return o;
    }

    template <class T> std::vector<T> cast_vec(const std::vector<double>& src)
    {
        std::vector<T> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<T>(src[i]);
        }
        return dst;
    }

    template <class T> std::vector<double> to_double(const std::vector<T>& src)
    {
        std::vector<double> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<double>(src[i]);
        }
        return dst;
    }

    template <class T> articulus::SE3<T> make_se3_from_row_major_4x4(const double m[16])
    {
        articulus::Mat3<T> R;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R(r, c) = static_cast<T>(m[r * 4 + c]);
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

    template <class T>
    articulus::Model<T> scale_articulus_model(
        const articulus::Model<T>& base, const double* scale_row)
    {
        std::vector<articulus::SpatialInertia<T>> inertias = base.inertia();
        for (int b = 1; b < base.num_bodies(); ++b) {
            const T s = static_cast<T>(scale_row[b - 1]);
            const auto& in = inertias[b];
            inertias[b] = articulus::SpatialInertia<T>::from_com(
                in.mass * s, in.center, in.inertia_com * s);
        }
        return base.with_inertias(inertias);
    }

    // ---- 3x3 helpers for IK ----
    template <class T> inline void mat3_mul(const T* A, const T* B, T* C)
    {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j]
                    + A[i * 3 + 2] * B[2 * 3 + j];
            }
        }
    }

    template <class T> inline void mat3_mul_T(const T* A, const T* B, T* C)
    {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                C[i * 3 + j] = A[i * 3 + 0] * B[j * 3 + 0] + A[i * 3 + 1] * B[j * 3 + 1]
                    + A[i * 3 + 2] * B[j * 3 + 2];
            }
        }
    }

    template <class T> inline void mat3_T_mul(const T* A, const T* B, T* C)
    {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                C[i * 3 + j] = A[0 * 3 + i] * B[0 * 3 + j] + A[1 * 3 + i] * B[1 * 3 + j]
                    + A[2 * 3 + i] * B[2 * 3 + j];
            }
        }
    }

    template <class T> inline void vee_antisym(const T* M, T out[3])
    {
        out[0] = M[2 * 3 + 1] - M[1 * 3 + 2];
        out[1] = M[0 * 3 + 2] - M[2 * 3 + 0];
        out[2] = M[1 * 3 + 0] - M[0 * 3 + 1];
    }

    template <class T> inline void hat_scaled(const T w[3], T scale, T out[9])
    {
        const T wx = scale * w[0], wy = scale * w[1], wz = scale * w[2];
        out[0] = T(0);
        out[1] = -wz;
        out[2] = wy;
        out[3] = wz;
        out[4] = T(0);
        out[5] = -wx;
        out[6] = -wy;
        out[7] = wx;
        out[8] = T(0);
    }

    // ---- Articulus C++ scalar (CPU-C++) ----
    template <class T>
    void run_articulus_cpu(const Options& opt, const ArrayMap& inputs,
        const std::vector<SiteSpec>& sites, ArrayMap& outputs)
    {
        std::vector<int> frames;
        const articulus::Model<T> model = load_articulus_model<T>(opt, sites, frames);
        const int robots = opt.robots;
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t jq = opt.floating ? 7 : 0;
        const std::size_t jv = opt.floating ? 6 : 0;
        const std::size_t nj = nv - jv;

        articulus::simd::detail::ThreadPool pool(opt.threads);
        const int nworkers = pool.thread_count();
        auto par_robots = [&](auto&& fn) {
            pool.parallel_for((robots + kChunk - 1) / kChunk, [&](int chunk, int worker) {
                const int last = std::min(robots, (chunk + 1) * kChunk);
                for (int r = chunk * kChunk; r < last; ++r) {
                    fn(r, worker);
                }
            });
        };

        struct Worker
        {
            explicit Worker(const articulus::Model<T>& m) : ws(m), deriv(m), vjp(m) { }
            articulus::Workspace<T> ws;
            articulus::DerivativeWorkspace<T> deriv;
            articulus::VjpWorkspace<T> vjp;
        };
        std::vector<std::unique_ptr<Worker>> workers;
        for (int w = 0; w < nworkers; ++w) {
            workers.push_back(std::make_unique<Worker>(model));
        }

        if (opt.problem == "sim" || opt.problem == "sim_dr") {
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> kd = cast_vec<T>(inputs.at("kd"));
            std::vector<articulus::Model<T>> dr_models;
            if (opt.problem == "sim_dr") {
                const auto& scale = inputs.at("scale");
                const std::size_t nb = static_cast<std::size_t>(model.num_bodies() - 1);
                dr_models.reserve(static_cast<std::size_t>(robots));
                for (int r = 0; r < robots; ++r) {
                    dr_models.push_back(scale_articulus_model(model, scale.data() + r * nb));
                }
            }
            std::vector<T> q_out(static_cast<std::size_t>(robots) * nq);
            std::vector<T> v_out(static_cast<std::size_t>(robots) * nv);
            const T dt = static_cast<T>(kDt);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    const auto& m
                        = dr_models.empty() ? model : dr_models[static_cast<std::size_t>(r)];
                    auto& ws = workers[static_cast<std::size_t>(w)]->ws;
                    T* qr = q_out.data() + static_cast<std::size_t>(r) * nq;
                    T* vr = v_out.data() + static_cast<std::size_t>(r) * nv;
                    std::copy_n(q0.data() + static_cast<std::size_t>(r) * nq, nq, qr);
                    std::copy_n(v0.data() + static_cast<std::size_t>(r) * nv, nv, vr);
                    const T* tgt = target.data() + static_cast<std::size_t>(r) * nj;
                    std::vector<T> tau(nv, T(0)), a(nv), q_next(nq);
                    for (int step = 0; step < kSimSteps; ++step) {
                        for (std::size_t i = 0; i < nj; ++i) {
                            tau[jv + i] = kp[i] * (tgt[i] - qr[jq + i]) - kd[i] * vr[jv + i];
                        }
                        articulus::aba(m, ws, qr, vr, tau.data(), a.data());
                        for (std::size_t i = 0; i < nv; ++i) {
                            vr[i] += dt * a[i];
                        }
                        articulus::integrate(m, qr, vr, dt, q_next.data());
                        std::copy_n(q_next.data(), nq, qr);
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_out);
                outputs["v"] = to_double(v_out);
            }
            return;
        }

        if (opt.problem == "sim_contacts") {
            const auto kind = (opt.contact_kind == "point") ? articulus::ContactKind::Point
                                                            : articulus::ContactKind::Wrench;
            std::vector<articulus::Contact> clist;
            for (int f : frames) {
                clist.push_back(
                    articulus::Contact { f, kind, articulus::ReferenceFrame::LocalWorldAligned });
            }
            const articulus::ContactSet<T> cset(model, clist);
            const std::size_t nc = static_cast<std::size_t>(cset.force_dimension());
            articulus::ConstraintSettings<T> settings;
            settings.Kd = static_cast<T>(kContactKd);

            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> kd = cast_vec<T>(inputs.at("kd"));
            std::vector<T> q_out(static_cast<std::size_t>(robots) * nq);
            std::vector<T> v_out(static_cast<std::size_t>(robots) * nv);
            std::vector<T> lam_out(static_cast<std::size_t>(robots) * nc);
            const T dt = static_cast<T>(kDt);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    auto& ws = workers[static_cast<std::size_t>(w)]->ws;
                    T* qr = q_out.data() + static_cast<std::size_t>(r) * nq;
                    T* vr = v_out.data() + static_cast<std::size_t>(r) * nv;
                    T* lr = lam_out.data() + static_cast<std::size_t>(r) * nc;
                    std::copy_n(q0.data() + static_cast<std::size_t>(r) * nq, nq, qr);
                    std::copy_n(v0.data() + static_cast<std::size_t>(r) * nv, nv, vr);
                    std::fill_n(lr, nc, T(0));
                    const T* tgt = target.data() + static_cast<std::size_t>(r) * nj;
                    std::vector<T> tau(nv, T(0)), a(nv), q_next(nq);
                    auto s = settings;
                    for (int step = 0; step < kSimSteps; ++step) {
                        for (std::size_t i = 0; i < nj; ++i) {
                            tau[6 + i] = kp[i] * (tgt[i] - qr[7 + i]) - kd[i] * vr[6 + i];
                        }
                        s.warm_start = (step > 0);
                        articulus::constrained_aba(model, ws, cset, qr, vr, tau.data(), s, a.data(),
                            lr, static_cast<const T*>(nullptr),
                            static_cast<const articulus::SpatialForce<T>*>(nullptr));
                        for (std::size_t i = 0; i < nv; ++i) {
                            vr[i] += dt * a[i];
                        }
                        articulus::integrate(model, qr, vr, dt, q_next.data());
                        std::copy_n(q_next.data(), nq, qr);
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_out);
                outputs["v"] = to_double(v_out);
                outputs["lambda"] = to_double(lam_out);
            }
            return;
        }

        if (opt.problem == "trajopt_fd" || opt.problem == "trajopt_id") {
            const bool fd = (opt.problem == "trajopt_fd");
            const std::vector<T> q = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v = cast_vec<T>(inputs.at("v"));
            const std::vector<T> x_in = cast_vec<T>(inputs.at(fd ? "tau" : "a"));
            const std::size_t m2 = nv * nv;
            std::vector<T> x_out(static_cast<std::size_t>(robots) * nv);
            std::vector<T> dq_out(static_cast<std::size_t>(robots) * m2);
            std::vector<T> dv_out(static_cast<std::size_t>(robots) * m2);
            std::vector<T> dx_out(static_cast<std::size_t>(robots) * m2);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    auto& wk = *workers[static_cast<std::size_t>(w)];
                    const std::size_t ru = static_cast<std::size_t>(r);
                    const T* qr = q.data() + ru * nq;
                    const T* vr = v.data() + ru * nv;
                    const T* xr = x_in.data() + ru * nv;
                    if (fd) {
                        articulus::aba_derivatives(model, wk.ws, wk.deriv, qr, vr, xr,
                            dq_out.data() + ru * m2, dv_out.data() + ru * m2,
                            dx_out.data() + ru * m2, x_out.data() + ru * nv);
                    } else {
                        articulus::rnea(model, wk.ws, qr, vr, xr, x_out.data() + ru * nv);
                        articulus::rnea_derivatives(model, wk.ws, wk.deriv, qr, vr, xr,
                            dq_out.data() + ru * m2, dv_out.data() + ru * m2,
                            dx_out.data() + ru * m2);
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["x"] = to_double(x_out);
                outputs["dq"] = to_double(dq_out);
                outputs["dv"] = to_double(dv_out);
                outputs["dx"] = to_double(dx_out);
            }
            return;
        }

        if (opt.problem == "bptt") {
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> inertia = cast_vec<T>(inputs.at("inertia"));
            std::vector<T> ctrl_scale(nj);
            for (std::size_t i = 0; i < nj; ++i) {
                ctrl_scale[i] = static_cast<T>(kBpttControlScale) * inertia[i];
            }
            const T dt = static_cast<T>(kDt);
            const T lr = static_cast<T>(kBpttLearningRate);
            const T ew = static_cast<T>(kBpttEffortWeight);

            // u layout for output: (robots, BPTT_STEPS, nj)
            std::vector<T> u_out(static_cast<std::size_t>(robots) * kBpttSteps * nj);
            std::vector<double> per_robot_loss(static_cast<std::size_t>(robots) * kBpttIterations);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    auto& wk = *workers[static_cast<std::size_t>(w)];
                    const std::size_t ru = static_cast<std::size_t>(r);
                    const T* q0r = q0.data() + ru * nq;
                    const T* v0r = v0.data() + ru * nv;
                    const T* tgtr = target.data() + ru * nj;
                    T* ur = u_out.data() + ru * kBpttSteps * nj;
                    std::fill_n(ur, kBpttSteps * nj, T(0));

                    std::vector<T> qs((kBpttSteps + 1) * nq);
                    std::vector<T> vs((kBpttSteps + 1) * nv);
                    std::vector<T> taus(kBpttSteps * nv, T(0));
                    std::vector<T> q_bar(nv), v_bar(nv), int_v_bar(nv), a_bar(nv), a_tmp(nv),
                        aba_qb(nv), aba_vb(nv), tau_bar(nv), u_bar(kBpttSteps * nj);

                    for (int it = 0; it < kBpttIterations; ++it) {
                        std::copy_n(q0r, nq, qs.data());
                        std::copy_n(v0r, nv, vs.data());
                        double loss_track = 0.0;
                        for (int k = 0; k < kBpttSteps; ++k) {
                            const T* qk = qs.data() + static_cast<std::size_t>(k) * nq;
                            const T* vk = vs.data() + static_cast<std::size_t>(k) * nv;
                            T* qn = qs.data() + static_cast<std::size_t>(k + 1) * nq;
                            T* vn = vs.data() + static_cast<std::size_t>(k + 1) * nv;
                            T* tk = taus.data() + static_cast<std::size_t>(k) * nv;
                            const T* uk = ur + static_cast<std::size_t>(k) * nj;
                            for (std::size_t i = 0; i < nj; ++i) {
                                tk[jv + i] = ctrl_scale[i] * uk[i];
                            }
                            articulus::aba(model, wk.ws, qk, vk, tk, vn);
                            for (std::size_t i = 0; i < nv; ++i) {
                                vn[i] = vk[i] + dt * vn[i];
                            }
                            articulus::integrate(model, qk, vn, dt, qn);
                            for (std::size_t i = 0; i < nj; ++i) {
                                const double diff = static_cast<double>(qn[jq + i] - tgtr[i]);
                                loss_track += diff * diff;
                            }
                        }
                        double effort = 0.0;
                        for (std::size_t i = 0; i < kBpttSteps * nj; ++i) {
                            const double ui = static_cast<double>(ur[i]);
                            effort += ui * ui;
                            u_bar[i] = T(2) * ew * ur[i];
                        }
                        per_robot_loss[ru * kBpttIterations + static_cast<std::size_t>(it)]
                            = loss_track / kBpttSteps + kBpttEffortWeight * effort;

                        std::fill(q_bar.begin(), q_bar.end(), T(0));
                        std::fill(v_bar.begin(), v_bar.end(), T(0));
                        for (int k = kBpttSteps - 1; k >= 0; --k) {
                            const T* qk = qs.data() + static_cast<std::size_t>(k) * nq;
                            const T* vk = vs.data() + static_cast<std::size_t>(k) * nv;
                            const T* qn = qs.data() + static_cast<std::size_t>(k + 1) * nq;
                            const T* vn = vs.data() + static_cast<std::size_t>(k + 1) * nv;
                            const T* tk = taus.data() + static_cast<std::size_t>(k) * nv;
                            for (std::size_t i = 0; i < nj; ++i) {
                                q_bar[jv + i]
                                    += static_cast<T>(2.0 / kBpttSteps) * (qn[jq + i] - tgtr[i]);
                            }
                            articulus::integrate_vjp(
                                model, qk, vn, dt, q_bar.data(), q_bar.data(), int_v_bar.data());
                            for (std::size_t i = 0; i < nv; ++i) {
                                int_v_bar[i] += v_bar[i];
                                a_bar[i] = dt * int_v_bar[i];
                            }
                            articulus::aba_vjp(model, wk.ws, wk.vjp, qk, vk, tk, a_bar.data(),
                                a_tmp.data(), tau_bar.data(), aba_qb.data(), aba_vb.data());
                            for (std::size_t i = 0; i < nv; ++i) {
                                q_bar[i] += aba_qb[i];
                                v_bar[i] = aba_vb[i] + int_v_bar[i];
                            }
                            T* ubk = u_bar.data() + static_cast<std::size_t>(k) * nj;
                            for (std::size_t i = 0; i < nj; ++i) {
                                ubk[i] += ctrl_scale[i] * tau_bar[jv + i];
                            }
                        }
                        for (std::size_t i = 0; i < kBpttSteps * nj; ++i) {
                            ur[i] -= lr * u_bar[i];
                        }
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                std::vector<double> total_loss(kBpttIterations, 0.0);
                for (int r = 0; r < robots; ++r) {
                    for (int it = 0; it < kBpttIterations; ++it) {
                        total_loss[static_cast<std::size_t>(it)]
                            += per_robot_loss[static_cast<std::size_t>(r) * kBpttIterations
                                + static_cast<std::size_t>(it)];
                    }
                }
                outputs["loss"] = std::move(total_loss);
                outputs["u"] = to_double(u_out);
            }
            return;
        }

        if (opt.problem == "ik") {
            const std::size_t nf = frames.size();
            const int rows = static_cast<int>(6 * nf);
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> target_p = cast_vec<T>(inputs.at("target_p"));
            const std::vector<T> target_r = cast_vec<T>(inputs.at("target_r"));
            const std::vector<T> q_goal = cast_vec<T>(inputs.at("q_goal"));

            std::vector<T> q_out(static_cast<std::size_t>(robots) * nq);
            std::vector<T> grad_p_out(static_cast<std::size_t>(robots) * nf * 3);
            std::vector<T> grad_theta_out(static_cast<std::size_t>(robots) * nf * 3);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    auto& wk = *workers[static_cast<std::size_t>(w)];
                    const std::size_t ru = static_cast<std::size_t>(r);
                    const T* tp = target_p.data() + ru * nf * 3;
                    const T* tr = target_r.data() + ru * nf * 9;
                    const T* goal = q_goal.data() + ru * nq + jq;

                    std::vector<T> hist_q(static_cast<std::size_t>(kIkIterations + 1) * nq);
                    std::vector<T> hist_rot(static_cast<std::size_t>(kIkIterations) * nf * 9);
                    std::vector<T> hist_local(
                        static_cast<std::size_t>(kIkIterations) * nf * 6 * nv);
                    std::vector<T> hist_jac(static_cast<std::size_t>(kIkIterations)
                        * static_cast<std::size_t>(rows) * nv);
                    std::vector<T> hist_chol(static_cast<std::size_t>(kIkIterations)
                        * static_cast<std::size_t>(rows * rows));
                    std::vector<T> hist_step(
                        static_cast<std::size_t>(kIkIterations) * static_cast<std::size_t>(rows));
                    std::vector<T> hist_dq(static_cast<std::size_t>(kIkIterations) * nv);

                    std::vector<T> poses(nf * 12);
                    std::vector<T> err(static_cast<std::size_t>(rows));
                    std::vector<T> jcols(6 * nv);

                    std::copy_n(q0.data() + ru * nq, nq, hist_q.data());

                    for (int it = 0; it < kIkIterations; ++it) {
                        const std::size_t itu = static_cast<std::size_t>(it);
                        const T* qk = hist_q.data() + itu * nq;
                        T* qn = hist_q.data() + (itu + 1) * nq;
                        T* rot = hist_rot.data() + itu * nf * 9;
                        T* loc = hist_local.data() + itu * nf * 6 * nv;
                        T* jac = hist_jac.data() + itu * static_cast<std::size_t>(rows) * nv;
                        T* chol = hist_chol.data() + itu * static_cast<std::size_t>(rows * rows);
                        T* step = hist_step.data() + itu * static_cast<std::size_t>(rows);
                        T* dq = hist_dq.data() + itu * nv;

                        articulus::frame_kinematics(model, wk.ws, qk,
                            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                            frames.data(), static_cast<int>(nf), poses.data(),
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                        articulus::compute_jacobians(model, wk.ws, qk);

                        for (std::size_t f = 0; f < nf; ++f) {
                            const T* pf = poses.data() + f * 12;
                            T* Rf = rot + f * 9;
                            std::copy_n(pf, 9, Rf);
                            const T* pos = pf + 9;
                            const T* tpf = tp + f * 3;
                            const T* trf = tr + f * 9;

                            // Error: [p_target - p; 0.5 * vee(R_target R^T - (R_target R^T)^T)]
                            T* ef = err.data() + f * 6;
                            ef[0] = tpf[0] - pos[0];
                            ef[1] = tpf[1] - pos[1];
                            ef[2] = tpf[2] - pos[2];
                            T rel[9], w_err[3];
                            mat3_mul_T(trf, Rf, rel);
                            vee_antisym(rel, w_err);
                            ef[3] = T(0.5) * w_err[0];
                            ef[4] = T(0.5) * w_err[1];
                            ef[5] = T(0.5) * w_err[2];

                            // Local Jacobian (angular first, column-major 6 x nv).
                            T* lf = loc + f * 6 * nv;
                            articulus::frame_jacobian(
                                model, wk.ws, frames[f], lf, articulus::ReferenceFrame::Local);
                            // World-aligned row-major jac block [R * J_lin; R * J_ang] (6 x nv).
                            T* jf = jac + f * 6 * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                const T* col = lf + c * 6;
                                for (int k = 0; k < 3; ++k) {
                                    jf[k * nv + c] = Rf[k * 3 + 0] * col[3] + Rf[k * 3 + 1] * col[4]
                                        + Rf[k * 3 + 2] * col[5];
                                    jf[(k + 3) * nv + c] = Rf[k * 3 + 0] * col[0]
                                        + Rf[k * 3 + 1] * col[1] + Rf[k * 3 + 2] * col[2];
                                }
                            }
                        }

                        // A = J J^T + damping * I (rows x rows, symmetric)
                        for (int i = 0; i < rows; ++i) {
                            const T* ji = jac + static_cast<std::size_t>(i) * nv;
                            for (int j = 0; j <= i; ++j) {
                                const T* jj = jac + static_cast<std::size_t>(j) * nv;
                                T acc = (i == j) ? static_cast<T>(kIkDamping) : T(0);
                                for (std::size_t c = 0; c < nv; ++c) {
                                    acc += ji[c] * jj[c];
                                }
                                chol[i * rows + j] = acc;
                                chol[j * rows + i] = acc;
                            }
                        }
                        cholesky_factor(chol, rows);
                        cholesky_solve(chol, rows, err.data(), step);

                        // dq = J^T * step
                        std::fill_n(dq, nv, T(0));
                        for (int i = 0; i < rows; ++i) {
                            const T si = step[i];
                            const T* ji = jac + static_cast<std::size_t>(i) * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                dq[c] += ji[c] * si;
                            }
                        }
                        articulus::integrate(model, qk, dq, T(1), qn);
                    }

                    const T* q_final = hist_q.data() + static_cast<std::size_t>(kIkIterations) * nq;
                    std::copy_n(q_final, nq, q_out.data() + ru * nq);

                    // Backward pass.
                    std::vector<T> q_bar(nv, T(0)), dq_bar(nv), jdq(static_cast<std::size_t>(rows));
                    std::vector<T> err_bar(static_cast<std::size_t>(rows)), u_vec(nv), tmp_qb(nv);
                    std::vector<T> tp_bar(nf * 3, T(0)), tr_bar(nf * 9, T(0));
                    std::vector<T> local_bar(6 * nv), pose_bar(nf * 6), unused(2 * nv);

                    for (std::size_t i = 0; i < nj; ++i) {
                        q_bar[jv + i] = T(2) * (q_final[jq + i] - goal[i]);
                    }

                    for (int it = kIkIterations - 1; it >= 0; --it) {
                        const std::size_t itu = static_cast<std::size_t>(it);
                        const T* qk = hist_q.data() + itu * nq;
                        const T* rot = hist_rot.data() + itu * nf * 9;
                        const T* loc = hist_local.data() + itu * nf * 6 * nv;
                        const T* jac = hist_jac.data() + itu * static_cast<std::size_t>(rows) * nv;
                        const T* chol
                            = hist_chol.data() + itu * static_cast<std::size_t>(rows * rows);
                        const T* step = hist_step.data() + itu * static_cast<std::size_t>(rows);
                        const T* dq = hist_dq.data() + itu * nv;

                        articulus::integrate_vjp(
                            model, qk, dq, T(1), q_bar.data(), q_bar.data(), dq_bar.data());

                        // err_bar = A^-1 (J dq_bar)
                        for (int i = 0; i < rows; ++i) {
                            const T* ji = jac + static_cast<std::size_t>(i) * nv;
                            T acc = T(0);
                            for (std::size_t c = 0; c < nv; ++c) {
                                acc += ji[c] * dq_bar[c];
                            }
                            jdq[static_cast<std::size_t>(i)] = acc;
                        }
                        cholesky_solve(chol, rows, jdq.data(), err_bar.data());

                        // u = dq_bar - J^T err_bar
                        for (std::size_t c = 0; c < nv; ++c) {
                            u_vec[c] = dq_bar[c];
                        }
                        for (int i = 0; i < rows; ++i) {
                            const T ei = err_bar[static_cast<std::size_t>(i)];
                            const T* ji = jac + static_cast<std::size_t>(i) * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                u_vec[c] -= ji[c] * ei;
                            }
                        }

                        for (std::size_t f = 0; f < nf; ++f) {
                            const T* Rf = rot + f * 9;
                            const T* lf = loc + f * 6 * nv;
                            const T* trf = tr + f * 9;
                            const T* sf = step + f * 6;
                            const T* ef = err_bar.data() + f * 6;

                            // target_p_bar += ef[0:3]
                            tp_bar[f * 3 + 0] += ef[0];
                            tp_bar[f * 3 + 1] += ef[1];
                            tp_bar[f * 3 + 2] += ef[2];

                            // rel_bar = 0.5 * hat(ef[3:6]), target_r_bar += rel_bar * Rf
                            T rel_bar[9], tr_inc[9];
                            hat_scaled(ef + 3, T(0.5), rel_bar);
                            mat3_mul(rel_bar, Rf, tr_inc);
                            for (int k = 0; k < 9; ++k) {
                                tr_bar[f * 9 + k] += tr_inc[k];
                            }

                            // Rotate step and -err_bar into local frame (angular first for
                            // local_bar). World order: [lin(0..2), ang(3..5)]. Local order:
                            // [ang(0..2), lin(3..5)].
                            T rs[6], rne[6];
                            for (int k = 0; k < 3; ++k) {
                                // Local angular <- R^T * world_ang
                                rs[k] = Rf[0 * 3 + k] * sf[3] + Rf[1 * 3 + k] * sf[4]
                                    + Rf[2 * 3 + k] * sf[5];
                                rne[k] = -(Rf[0 * 3 + k] * ef[3] + Rf[1 * 3 + k] * ef[4]
                                    + Rf[2 * 3 + k] * ef[5]);
                                // Local linear <- R^T * world_lin
                                rs[3 + k] = Rf[0 * 3 + k] * sf[0] + Rf[1 * 3 + k] * sf[1]
                                    + Rf[2 * 3 + k] * sf[2];
                                rne[3 + k] = -(Rf[0 * 3 + k] * ef[0] + Rf[1 * 3 + k] * ef[1]
                                    + Rf[2 * 3 + k] * ef[2]);
                            }

                            // local_bar (col-major 6 x nv) = rs * u^T + rne * dq^T
                            // Also compute moved_u = lf * u and moved_dq = lf * dq (each 6).
                            T mu[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
                            T md[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
                            for (std::size_t c = 0; c < nv; ++c) {
                                const T uc = u_vec[c];
                                const T dc = dq[c];
                                T* lbc = local_bar.data() + c * 6;
                                const T* lfc = lf + c * 6;
                                for (int k = 0; k < 6; ++k) {
                                    lbc[k] = rs[k] * uc + rne[k] * dc;
                                    mu[k] += lfc[k] * uc;
                                    md[k] += lfc[k] * dc;
                                }
                            }
                            articulus::frame_jacobian_vjp(
                                model, wk.ws, qk, frames[f], local_bar.data(), tmp_qb.data());
                            for (std::size_t c = 0; c < nv; ++c) {
                                q_bar[c] += tmp_qb[c];
                            }

                            // rotation_bar = -(rel_bar * trf) + [sf_lin * mu_lin^T - ef_lin *
                            // md_lin^T
                            //                                    + sf_ang * mu_ang^T - ef_ang *
                            //                                    md_ang^T]
                            T rot_bar[9];
                            mat3_mul(rel_bar, trf, rot_bar);
                            for (int i = 0; i < 3; ++i) {
                                for (int j = 0; j < 3; ++j) {
                                    rot_bar[i * 3 + j] = -rot_bar[i * 3 + j] + sf[i] * mu[3 + j]
                                        - ef[i] * md[3 + j] + sf[3 + i] * mu[j] - ef[3 + i] * md[j];
                                }
                            }

                            // pose_bar[f] = [vee(R^T * rot_bar - ...); R^T * (-ef[0:3])]
                            T rt_rb[9];
                            mat3_T_mul(Rf, rot_bar, rt_rb);
                            T* pbf = pose_bar.data() + f * 6;
                            vee_antisym(rt_rb, pbf);
                            for (int k = 0; k < 3; ++k) {
                                pbf[3 + k] = -(Rf[0 * 3 + k] * ef[0] + Rf[1 * 3 + k] * ef[1]
                                    + Rf[2 * 3 + k] * ef[2]);
                            }
                        }

                        articulus::frame_kinematics_vjp(model, wk.ws, wk.vjp, qk,
                            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                            frames.data(), static_cast<int>(nf), pose_bar.data(),
                            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                            tmp_qb.data(), unused.data(), unused.data() + nv);
                        for (std::size_t c = 0; c < nv; ++c) {
                            q_bar[c] += tmp_qb[c];
                        }
                    }

                    std::copy_n(tp_bar.data(), nf * 3, grad_p_out.data() + ru * nf * 3);
                    T* gt = grad_theta_out.data() + ru * nf * 3;
                    for (std::size_t f = 0; f < nf; ++f) {
                        T m_gt[9];
                        mat3_mul_T(tr_bar.data() + f * 9, tr + f * 9, m_gt);
                        vee_antisym(m_gt, gt + f * 3);
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_out);
                outputs["grad_p"] = to_double(grad_p_out);
                outputs["grad_theta"] = to_double(grad_theta_out);
            }
            return;
        }
        throw std::runtime_error("Unknown problem: " + opt.problem);
    }

    // ---- Articulus C++ SIMD (SIMD-C++) ----
    template <class T>
    void run_articulus_simd(const Options& opt, const ArrayMap& inputs,
        const std::vector<SiteSpec>& sites, ArrayMap& outputs)
    {
        constexpr int Width = articulus::simd::native_width_v<T>;
        using Ws = articulus::simd::Workspace<T, Width>;

        std::vector<int> frames;
        const articulus::Model<T> model = load_articulus_model<T>(opt, sites, frames);
        const int robots = opt.robots;
        const std::size_t ru_all = static_cast<std::size_t>(robots);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t jq = opt.floating ? 7 : 0;
        const std::size_t jv = opt.floating ? 6 : 0;
        const std::size_t nj = nv - jv;

        if (opt.problem == "sim" || opt.problem == "sim_dr") {
            Ws ws(model, robots, opt.threads);
            if (opt.problem == "sim_dr") {
                const auto& scale = inputs.at("scale");
                const int nb = model.num_bodies();
                std::vector<articulus::SpatialInertia<T>> inertias(
                    ru_all * static_cast<std::size_t>(nb));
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
                ws.upload_inertias(inertias);
            }
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> kd = cast_vec<T>(inputs.at("kd"));
            std::vector<T> q_a(ru_all * nq), q_b(ru_all * nq);
            std::vector<T> v_a(ru_all * nv), v_b(ru_all * nv);
            std::vector<T> tau(ru_all * nv, T(0));
            const T dt = static_cast<T>(kDt);

            auto run = [&]() {
                std::copy(q0.begin(), q0.end(), q_a.begin());
                std::copy(v0.begin(), v0.end(), v_a.begin());
                T* qc = q_a.data();
                T* qn = q_b.data();
                T* vc = v_a.data();
                T* vn = v_b.data();
                for (int step = 0; step < kSimSteps; ++step) {
                    for (std::size_t r = 0; r < ru_all; ++r) {
                        const T* qr = qc + r * nq + jq;
                        const T* vr = vc + r * nv + jv;
                        const T* tr = target.data() + r * nj;
                        T* taur = tau.data() + r * nv + jv;
                        for (std::size_t i = 0; i < nj; ++i) {
                            taur[i] = kp[i] * (tr[i] - qr[i]) - kd[i] * vr[i];
                        }
                    }
                    articulus::simd::step(model, ws, qc, vc, tau.data(), dt, qn, vn);
                    std::swap(qc, qn);
                    std::swap(vc, vn);
                }
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_a);
                outputs["v"] = to_double(v_a);
            }
            return;
        }

        if (opt.problem == "sim_contacts") {
            Ws ws(model, robots, opt.threads);
            const auto kind = (opt.contact_kind == "point") ? articulus::ContactKind::Point
                                                            : articulus::ContactKind::Wrench;
            std::vector<articulus::Contact> clist;
            for (int f : frames) {
                clist.push_back(
                    articulus::Contact { f, kind, articulus::ReferenceFrame::LocalWorldAligned });
            }
            const articulus::ContactSet<T> cset(model, clist);
            const std::size_t nc = static_cast<std::size_t>(cset.force_dimension());
            articulus::ConstraintSettings<T> settings;
            settings.Kd = static_cast<T>(kContactKd);

            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> kp = cast_vec<T>(inputs.at("kp"));
            const std::vector<T> kd = cast_vec<T>(inputs.at("kd"));
            std::vector<T> q_a(ru_all * nq), q_b(ru_all * nq);
            std::vector<T> v_a(ru_all * nv), v_b(ru_all * nv);
            std::vector<T> tau(ru_all * nv, T(0)), lam(ru_all * nc, T(0));
            const T dt = static_cast<T>(kDt);

            auto run = [&]() {
                std::copy(q0.begin(), q0.end(), q_a.begin());
                std::copy(v0.begin(), v0.end(), v_a.begin());
                std::fill(lam.begin(), lam.end(), T(0));
                T* qc = q_a.data();
                T* qn = q_b.data();
                T* vc = v_a.data();
                T* vn = v_b.data();
                auto s = settings;
                for (int step = 0; step < kSimSteps; ++step) {
                    for (std::size_t r = 0; r < ru_all; ++r) {
                        const T* qr = qc + r * nq + 7;
                        const T* vr = vc + r * nv + 6;
                        const T* tr = target.data() + r * nj;
                        T* taur = tau.data() + r * nv + 6;
                        for (std::size_t i = 0; i < nj; ++i) {
                            taur[i] = kp[i] * (tr[i] - qr[i]) - kd[i] * vr[i];
                        }
                    }
                    s.warm_start = (step > 0);
                    articulus::simd::constrained_step(
                        model, ws, cset, qc, vc, tau.data(), dt, s, qn, vn, lam.data());
                    std::swap(qc, qn);
                    std::swap(vc, vn);
                }
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_a);
                outputs["v"] = to_double(v_a);
                outputs["lambda"] = to_double(lam);
            }
            return;
        }

        if (opt.problem == "trajopt_fd" || opt.problem == "trajopt_id") {
            const bool fd = (opt.problem == "trajopt_fd");
            Ws ws(model, robots, opt.threads);
            const std::vector<T> q = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v = cast_vec<T>(inputs.at("v"));
            const std::vector<T> x_in = cast_vec<T>(inputs.at(fd ? "tau" : "a"));
            const std::size_t m2 = nv * nv;
            std::vector<T> x_out(ru_all * nv);
            std::vector<T> dq_out(ru_all * m2), dv_out(ru_all * m2), dx_out(ru_all * m2);

            auto run = [&]() {
                if (fd) {
                    articulus::simd::aba_derivatives(model, ws, q.data(), v.data(), x_in.data(),
                        static_cast<const T*>(nullptr), dq_out.data(), dv_out.data(), dx_out.data(),
                        x_out.data());
                } else {
                    articulus::simd::rnea(model, ws, q.data(), v.data(), x_in.data(), x_out.data());
                    articulus::simd::rnea_derivatives(model, ws, q.data(), v.data(), x_in.data(),
                        static_cast<const T*>(nullptr), dq_out.data(), dv_out.data(),
                        dx_out.data());
                }
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["x"] = to_double(x_out);
                outputs["dq"] = to_double(dq_out);
                outputs["dv"] = to_double(dv_out);
                outputs["dx"] = to_double(dx_out);
            }
            return;
        }

        if (opt.problem == "bptt") {
            Ws ws(model, robots, opt.threads);
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> v0 = cast_vec<T>(inputs.at("v"));
            const std::vector<T> target = cast_vec<T>(inputs.at("q_target"));
            const std::vector<T> inertia = cast_vec<T>(inputs.at("inertia"));
            std::vector<T> ctrl_scale(nj);
            for (std::size_t i = 0; i < nj; ++i) {
                ctrl_scale[i] = static_cast<T>(kBpttControlScale) * inertia[i];
            }
            const T dt = static_cast<T>(kDt);
            const T lr = static_cast<T>(kBpttLearningRate);
            const T ew = static_cast<T>(kBpttEffortWeight);

            // u layout internally: (BPTT_STEPS, robots, nj)
            std::vector<T> u(static_cast<std::size_t>(kBpttSteps) * ru_all * nj);
            std::vector<T> u_bar(u.size());
            std::vector<T> qs(static_cast<std::size_t>(kBpttSteps + 1) * ru_all * nq);
            std::vector<T> vs(static_cast<std::size_t>(kBpttSteps + 1) * ru_all * nv);
            std::vector<T> taus(static_cast<std::size_t>(kBpttSteps) * ru_all * nv, T(0));
            std::vector<T> q_bar(ru_all * nv), v_bar(ru_all * nv);
            std::vector<T> q_bar_in(ru_all * nv), v_bar_in(ru_all * nv), tau_bar(ru_all * nv);
            std::vector<double> losses(kBpttIterations);

            auto run = [&]() {
                std::fill(u.begin(), u.end(), T(0));
                for (int it = 0; it < kBpttIterations; ++it) {
                    std::copy(q0.begin(), q0.end(), qs.begin());
                    std::copy(v0.begin(), v0.end(), vs.begin());
                    double loss = 0.0;
                    for (int k = 0; k < kBpttSteps; ++k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const T* qk = qs.data() + ku * ru_all * nq;
                        const T* vk = vs.data() + ku * ru_all * nv;
                        T* qn = qs.data() + (ku + 1) * ru_all * nq;
                        T* vn = vs.data() + (ku + 1) * ru_all * nv;
                        T* tk = taus.data() + ku * ru_all * nv;
                        const T* uk = u.data() + ku * ru_all * nj;
                        for (std::size_t r = 0; r < ru_all; ++r) {
                            for (std::size_t i = 0; i < nj; ++i) {
                                tk[r * nv + jv + i] = ctrl_scale[i] * uk[r * nj + i];
                            }
                        }
                        articulus::simd::step(model, ws, qk, vk, tk, dt, qn, vn);
                        for (std::size_t r = 0; r < ru_all; ++r) {
                            for (std::size_t i = 0; i < nj; ++i) {
                                const double d
                                    = static_cast<double>(qn[r * nq + jq + i] - target[r * nj + i]);
                                loss += d * d;
                            }
                        }
                    }
                    double eff = 0.0;
                    for (std::size_t i = 0; i < u.size(); ++i) {
                        const double ui = static_cast<double>(u[i]);
                        eff += ui * ui;
                        u_bar[i] = T(2) * ew * u[i];
                    }
                    losses[static_cast<std::size_t>(it)]
                        = loss / kBpttSteps + kBpttEffortWeight * eff;

                    std::fill(q_bar.begin(), q_bar.end(), T(0));
                    std::fill(v_bar.begin(), v_bar.end(), T(0));
                    for (int k = kBpttSteps - 1; k >= 0; --k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const T* qk = qs.data() + ku * ru_all * nq;
                        const T* vk = vs.data() + ku * ru_all * nv;
                        const T* qn = qs.data() + (ku + 1) * ru_all * nq;
                        const T* vn = vs.data() + (ku + 1) * ru_all * nv;
                        const T* tk = taus.data() + ku * ru_all * nv;
                        for (std::size_t r = 0; r < ru_all; ++r) {
                            for (std::size_t i = 0; i < nj; ++i) {
                                q_bar[r * nv + jv + i] += static_cast<T>(2.0 / kBpttSteps)
                                    * (qn[r * nq + jq + i] - target[r * nj + i]);
                            }
                        }
                        std::copy(q_bar.begin(), q_bar.end(), q_bar_in.begin());
                        std::copy(v_bar.begin(), v_bar.end(), v_bar_in.begin());
                        articulus::simd::step_vjp(model, ws, qk, vk, tk, dt, vn, q_bar_in.data(),
                            v_bar_in.data(), q_bar.data(), v_bar.data(), tau_bar.data());
                        T* ubk = u_bar.data() + ku * ru_all * nj;
                        for (std::size_t r = 0; r < ru_all; ++r) {
                            for (std::size_t i = 0; i < nj; ++i) {
                                ubk[r * nj + i] += ctrl_scale[i] * tau_bar[r * nv + jv + i];
                            }
                        }
                    }
                    for (std::size_t i = 0; i < u.size(); ++i) {
                        u[i] -= lr * u_bar[i];
                    }
                }
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                // Transpose u from (BPTT_STEPS, robots, nj) -> (robots, BPTT_STEPS, nj).
                std::vector<double> u_out(u.size());
                for (int k = 0; k < kBpttSteps; ++k) {
                    for (std::size_t r = 0; r < ru_all; ++r) {
                        for (std::size_t i = 0; i < nj; ++i) {
                            u_out[(r * kBpttSteps + static_cast<std::size_t>(k)) * nj + i]
                                = static_cast<double>(
                                    u[(static_cast<std::size_t>(k) * ru_all + r) * nj + i]);
                        }
                    }
                }
                outputs["loss"] = losses;
                outputs["u"] = std::move(u_out);
            }
            return;
        }

        if (opt.problem == "ik") {
            const std::size_t nf = frames.size();
            const int rows = static_cast<int>(6 * nf);
            const std::vector<T> q0 = cast_vec<T>(inputs.at("q"));
            const std::vector<T> target_p = cast_vec<T>(inputs.at("target_p"));
            const std::vector<T> target_r = cast_vec<T>(inputs.at("target_r"));
            const std::vector<T> q_goal = cast_vec<T>(inputs.at("q_goal"));

            // Partition into pack-aligned chunks across worker threads so both SIMD kinematics and
            // per-robot Cholesky solves run in parallel in a single ThreadPool barrier.
            const int n_packs = (robots + Width - 1) / Width;
            const int nworkers = std::min(opt.threads, std::max(1, n_packs));
            struct Chunk
            {
                int start;
                int count;
                std::unique_ptr<Ws> ws;
            };
            std::vector<Chunk> chunks;
            for (int w = 0; w < nworkers; ++w) {
                const int p0 = (w * n_packs) / nworkers;
                const int p1 = ((w + 1) * n_packs) / nworkers;
                const int r0 = std::min(robots, p0 * Width);
                const int r1 = std::min(robots, p1 * Width);
                if (r1 > r0) {
                    chunks.push_back(
                        Chunk { r0, r1 - r0, std::make_unique<Ws>(model, r1 - r0, 1) });
                }
            }
            articulus::simd::detail::ThreadPool pool(static_cast<int>(chunks.size()));
            std::vector<T> q_out(ru_all * nq);
            std::vector<T> grad_p_out(ru_all * nf * 3);
            std::vector<T> grad_theta_out(ru_all * nf * 3);

            auto run_chunk = [&](const Chunk& ch) {
                const std::size_t B = static_cast<std::size_t>(ch.count);
                const std::size_t r_off = static_cast<std::size_t>(ch.start);
                Ws& ws = *ch.ws;

                std::vector<T> hist_q(static_cast<std::size_t>(kIkIterations + 1) * B * nq);
                std::vector<T> hist_rot(static_cast<std::size_t>(kIkIterations) * B * nf * 9);
                std::vector<T> hist_local(
                    static_cast<std::size_t>(kIkIterations) * B * nf * 6 * nv);
                std::vector<T> hist_jac(static_cast<std::size_t>(kIkIterations) * B
                    * static_cast<std::size_t>(rows) * nv);
                std::vector<T> hist_chol(static_cast<std::size_t>(kIkIterations) * B
                    * static_cast<std::size_t>(rows * rows));
                std::vector<T> hist_step(
                    static_cast<std::size_t>(kIkIterations) * B * static_cast<std::size_t>(rows));
                std::vector<T> hist_dq(static_cast<std::size_t>(kIkIterations) * B * nv);

                std::vector<T> poses(B * nf * 12);
                std::vector<T> jbuf(B * 6 * nv);
                std::vector<T> err(static_cast<std::size_t>(rows));

                std::copy_n(q0.data() + r_off * nq, B * nq, hist_q.data());

                for (int it = 0; it < kIkIterations; ++it) {
                    const std::size_t itu = static_cast<std::size_t>(it);
                    const T* qk = hist_q.data() + itu * B * nq;
                    T* qn = hist_q.data() + (itu + 1) * B * nq;
                    T* rot = hist_rot.data() + itu * B * nf * 9;
                    T* loc = hist_local.data() + itu * B * nf * 6 * nv;
                    T* jac = hist_jac.data() + itu * B * static_cast<std::size_t>(rows) * nv;
                    T* chol = hist_chol.data() + itu * B * static_cast<std::size_t>(rows * rows);
                    T* step = hist_step.data() + itu * B * static_cast<std::size_t>(rows);
                    T* dq = hist_dq.data() + itu * B * nv;

                    articulus::simd::frame_kinematics(model, ws, qk, static_cast<const T*>(nullptr),
                        static_cast<const T*>(nullptr), frames.data(), static_cast<int>(nf),
                        poses.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                    articulus::simd::compute_jacobians(model, ws, qk);
                    for (std::size_t f = 0; f < nf; ++f) {
                        articulus::simd::frame_jacobian(
                            model, ws, frames[f], jbuf.data(), articulus::ReferenceFrame::Local);
                        for (std::size_t r = 0; r < B; ++r) {
                            std::copy_n(
                                jbuf.data() + r * 6 * nv, 6 * nv, loc + (r * nf + f) * 6 * nv);
                        }
                    }

                    for (std::size_t r = 0; r < B; ++r) {
                        const T* tp = target_p.data() + (r_off + r) * nf * 3;
                        const T* tr = target_r.data() + (r_off + r) * nf * 9;
                        T* j_r = jac + r * static_cast<std::size_t>(rows) * nv;
                        T* c_r = chol + r * static_cast<std::size_t>(rows * rows);
                        T* s_r = step + r * static_cast<std::size_t>(rows);
                        T* dq_r = dq + r * nv;

                        for (std::size_t f = 0; f < nf; ++f) {
                            const T* pf = poses.data() + (r * nf + f) * 12;
                            T* Rf = rot + (r * nf + f) * 9;
                            std::copy_n(pf, 9, Rf);
                            const T* pos = pf + 9;
                            const T* tpf = tp + f * 3;
                            const T* trf = tr + f * 9;
                            T* ef = err.data() + f * 6;
                            ef[0] = tpf[0] - pos[0];
                            ef[1] = tpf[1] - pos[1];
                            ef[2] = tpf[2] - pos[2];
                            T rel[9], w_err[3];
                            mat3_mul_T(trf, Rf, rel);
                            vee_antisym(rel, w_err);
                            ef[3] = T(0.5) * w_err[0];
                            ef[4] = T(0.5) * w_err[1];
                            ef[5] = T(0.5) * w_err[2];

                            const T* lf = loc + (r * nf + f) * 6 * nv;
                            T* jf = j_r + f * 6 * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                const T* col = lf + c * 6;
                                for (int k = 0; k < 3; ++k) {
                                    jf[k * nv + c] = Rf[k * 3 + 0] * col[3] + Rf[k * 3 + 1] * col[4]
                                        + Rf[k * 3 + 2] * col[5];
                                    jf[(k + 3) * nv + c] = Rf[k * 3 + 0] * col[0]
                                        + Rf[k * 3 + 1] * col[1] + Rf[k * 3 + 2] * col[2];
                                }
                            }
                        }

                        for (int i = 0; i < rows; ++i) {
                            const T* ji = j_r + static_cast<std::size_t>(i) * nv;
                            for (int j = 0; j <= i; ++j) {
                                const T* jj = j_r + static_cast<std::size_t>(j) * nv;
                                T acc = (i == j) ? static_cast<T>(kIkDamping) : T(0);
                                for (std::size_t c = 0; c < nv; ++c) {
                                    acc += ji[c] * jj[c];
                                }
                                c_r[i * rows + j] = acc;
                                c_r[j * rows + i] = acc;
                            }
                        }
                        cholesky_factor(c_r, rows);
                        cholesky_solve(c_r, rows, err.data(), s_r);
                        std::fill_n(dq_r, nv, T(0));
                        for (int i = 0; i < rows; ++i) {
                            const T si = s_r[i];
                            const T* ji = j_r + static_cast<std::size_t>(i) * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                dq_r[c] += ji[c] * si;
                            }
                        }
                    }
                    articulus::simd::integrate(model, ws, qk, dq, T(1), qn);
                }

                const T* q_final = hist_q.data() + static_cast<std::size_t>(kIkIterations) * B * nq;
                std::copy_n(q_final, B * nq, q_out.data() + r_off * nq);

                std::vector<T> q_bar(B * nv, T(0)), q_bar_in(B * nv), dq_bar(B * nv),
                    tmp_qb(B * nv);
                std::vector<T> tp_bar(B * nf * 3, T(0)), tr_bar(B * nf * 9, T(0));
                std::vector<T> local_bar(nf * B * 6 * nv), pose_bar(B * nf * 6);
                std::vector<T> unused(B * nv), jdq(static_cast<std::size_t>(rows)),
                    err_bar(static_cast<std::size_t>(rows)), u_vec(nv);

                for (std::size_t r = 0; r < B; ++r) {
                    const T* goal = q_goal.data() + (r_off + r) * nq + jq;
                    for (std::size_t i = 0; i < nj; ++i) {
                        q_bar[r * nv + jv + i] = T(2) * (q_final[r * nq + jq + i] - goal[i]);
                    }
                }

                for (int it = kIkIterations - 1; it >= 0; --it) {
                    const std::size_t itu = static_cast<std::size_t>(it);
                    const T* qk = hist_q.data() + itu * B * nq;
                    const T* rot = hist_rot.data() + itu * B * nf * 9;
                    const T* loc = hist_local.data() + itu * B * nf * 6 * nv;
                    const T* jac = hist_jac.data() + itu * B * static_cast<std::size_t>(rows) * nv;
                    const T* chol
                        = hist_chol.data() + itu * B * static_cast<std::size_t>(rows * rows);
                    const T* step = hist_step.data() + itu * B * static_cast<std::size_t>(rows);
                    const T* dq = hist_dq.data() + itu * B * nv;

                    std::copy(q_bar.begin(), q_bar.end(), q_bar_in.begin());
                    articulus::simd::integrate_vjp(
                        model, ws, qk, dq, T(1), q_bar_in.data(), q_bar.data(), dq_bar.data());

                    for (std::size_t r = 0; r < B; ++r) {
                        const T* tr = target_r.data() + (r_off + r) * nf * 9;
                        const T* j_r = jac + r * static_cast<std::size_t>(rows) * nv;
                        const T* c_r = chol + r * static_cast<std::size_t>(rows * rows);
                        const T* s_r = step + r * static_cast<std::size_t>(rows);
                        const T* dq_r = dq + r * nv;
                        const T* dqb_r = dq_bar.data() + r * nv;

                        for (int i = 0; i < rows; ++i) {
                            const T* ji = j_r + static_cast<std::size_t>(i) * nv;
                            T acc = T(0);
                            for (std::size_t c = 0; c < nv; ++c) {
                                acc += ji[c] * dqb_r[c];
                            }
                            jdq[static_cast<std::size_t>(i)] = acc;
                        }
                        cholesky_solve(c_r, rows, jdq.data(), err_bar.data());
                        for (std::size_t c = 0; c < nv; ++c) {
                            u_vec[c] = dqb_r[c];
                        }
                        for (int i = 0; i < rows; ++i) {
                            const T ei = err_bar[static_cast<std::size_t>(i)];
                            const T* ji = j_r + static_cast<std::size_t>(i) * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                u_vec[c] -= ji[c] * ei;
                            }
                        }

                        for (std::size_t f = 0; f < nf; ++f) {
                            const T* Rf = rot + (r * nf + f) * 9;
                            const T* lf = loc + (r * nf + f) * 6 * nv;
                            const T* trf = tr + f * 9;
                            const T* sf = s_r + f * 6;
                            const T* ef = err_bar.data() + f * 6;
                            tp_bar[(r * nf + f) * 3 + 0] += ef[0];
                            tp_bar[(r * nf + f) * 3 + 1] += ef[1];
                            tp_bar[(r * nf + f) * 3 + 2] += ef[2];

                            T rel_bar[9], tr_inc[9];
                            hat_scaled(ef + 3, T(0.5), rel_bar);
                            mat3_mul(rel_bar, Rf, tr_inc);
                            for (int k = 0; k < 9; ++k) {
                                tr_bar[(r * nf + f) * 9 + k] += tr_inc[k];
                            }

                            T rs[6], rne[6];
                            for (int k = 0; k < 3; ++k) {
                                rs[k] = Rf[0 * 3 + k] * sf[3] + Rf[1 * 3 + k] * sf[4]
                                    + Rf[2 * 3 + k] * sf[5];
                                rne[k] = -(Rf[0 * 3 + k] * ef[3] + Rf[1 * 3 + k] * ef[4]
                                    + Rf[2 * 3 + k] * ef[5]);
                                rs[3 + k] = Rf[0 * 3 + k] * sf[0] + Rf[1 * 3 + k] * sf[1]
                                    + Rf[2 * 3 + k] * sf[2];
                                rne[3 + k] = -(Rf[0 * 3 + k] * ef[0] + Rf[1 * 3 + k] * ef[1]
                                    + Rf[2 * 3 + k] * ef[2]);
                            }
                            T mu[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
                            T md[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
                            T* lbf = local_bar.data() + (f * B + r) * 6 * nv;
                            for (std::size_t c = 0; c < nv; ++c) {
                                const T uc = u_vec[c], dc = dq_r[c];
                                T* lbc = lbf + c * 6;
                                const T* lfc = lf + c * 6;
                                for (int k = 0; k < 6; ++k) {
                                    lbc[k] = rs[k] * uc + rne[k] * dc;
                                    mu[k] += lfc[k] * uc;
                                    md[k] += lfc[k] * dc;
                                }
                            }
                            T rot_bar[9];
                            mat3_mul(rel_bar, trf, rot_bar);
                            for (int i = 0; i < 3; ++i) {
                                for (int j = 0; j < 3; ++j) {
                                    rot_bar[i * 3 + j] = -rot_bar[i * 3 + j] + sf[i] * mu[3 + j]
                                        - ef[i] * md[3 + j] + sf[3 + i] * mu[j] - ef[3 + i] * md[j];
                                }
                            }
                            T rt_rb[9];
                            mat3_T_mul(Rf, rot_bar, rt_rb);
                            T* pbf = pose_bar.data() + (r * nf + f) * 6;
                            vee_antisym(rt_rb, pbf);
                            for (int k = 0; k < 3; ++k) {
                                pbf[3 + k] = -(Rf[0 * 3 + k] * ef[0] + Rf[1 * 3 + k] * ef[1]
                                    + Rf[2 * 3 + k] * ef[2]);
                            }
                        }
                    }

                    for (std::size_t f = 0; f < nf; ++f) {
                        articulus::simd::frame_jacobian_vjp(model, ws, qk, frames[f],
                            local_bar.data() + f * B * 6 * nv, tmp_qb.data());
                        for (std::size_t i = 0; i < B * nv; ++i) {
                            q_bar[i] += tmp_qb[i];
                        }
                    }
                    articulus::simd::frame_kinematics_vjp(model, ws, qk,
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        frames.data(), static_cast<int>(nf), pose_bar.data(),
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        tmp_qb.data(), unused.data(), unused.data());
                    for (std::size_t i = 0; i < B * nv; ++i) {
                        q_bar[i] += tmp_qb[i];
                    }
                }

                std::copy_n(tp_bar.data(), B * nf * 3, grad_p_out.data() + r_off * nf * 3);
                for (std::size_t r = 0; r < B; ++r) {
                    const T* tr = target_r.data() + (r_off + r) * nf * 9;
                    T* gt = grad_theta_out.data() + (r_off + r) * nf * 3;
                    for (std::size_t f = 0; f < nf; ++f) {
                        T m_gt[9];
                        mat3_mul_T(tr_bar.data() + (r * nf + f) * 9, tr + f * 9, m_gt);
                        vee_antisym(m_gt, gt + f * 3);
                    }
                }
            };

            auto run = [&]() {
                if (chunks.size() == 1) {
                    run_chunk(chunks[0]);
                } else {
                    pool.parallel_for(static_cast<int>(chunks.size()),
                        [&](int idx, int) { run_chunk(chunks[static_cast<std::size_t>(idx)]); });
                }
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = to_double(q_out);
                outputs["grad_p"] = to_double(grad_p_out);
                outputs["grad_theta"] = to_double(grad_theta_out);
            }
            return;
        }
        throw std::runtime_error("Unknown problem: " + opt.problem);
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    // ---- Pinocchio C++ (Pinocchio-C++) ----
    void run_pinocchio_cpp(const Options& opt, const ArrayMap& inputs,
        const std::vector<SiteSpec>& sites, ArrayMap& outputs)
    {
        // Load Articulus model solely to map joint/body ordering identically to pinocchio_impl.py.
        std::vector<int> unused_frames;
        const articulus::Model<double> art_model
            = load_articulus_model<double>(opt, { }, unused_frames);

        pinocchio::Model pin_model;
        if (opt.floating) {
            pinocchio::urdf::buildModel(opt.urdf, pinocchio::JointModelFreeFlyer(), pin_model);
        } else {
            pinocchio::urdf::buildModel(opt.urdf, pin_model);
        }
        pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);

        const int robots = opt.robots;
        const std::size_t ru_all = static_cast<std::size_t>(robots);
        const int nq = pin_model.nq;
        const int nv = pin_model.nv;
        const int jv = opt.floating ? 6 : 0;
        const int nj = nv - jv;

        // Build q_idx[pin_i] = canonical_q_i, v_idx[pin_i] = canonical_v_i, j_idx[pin_j] =
        // canonical_j.
        std::unordered_map<std::string, int> art_v_by_name;
        for (int b = 1; b < art_model.num_bodies(); ++b) {
            if (art_model.v_index()[b] >= jv) {
                art_v_by_name[art_model.joint_info()[b].name] = art_model.v_index()[b];
            }
        }
        std::vector<int> q_idx, v_idx, j_idx;
        if (opt.floating) {
            q_idx = { 4, 5, 6, 1, 2, 3, 0 };
            v_idx = { 3, 4, 5, 0, 1, 2 };
        }
        const int first_joint = opt.floating ? 2 : 1;
        for (int jid = first_joint; jid < pin_model.njoints; ++jid) {
            const int av = art_v_by_name.at(pin_model.names[static_cast<std::size_t>(jid)]);
            q_idx.push_back(av + (opt.floating ? 1 : 0));
            v_idx.push_back(av);
            j_idx.push_back(av - jv);
        }

        auto q_to_pin = [&](const std::vector<double>& src) -> Eigen::MatrixXd {
            Eigen::MatrixXd dst(nq, robots);
            for (int r = 0; r < robots; ++r) {
                for (int i = 0; i < nq; ++i) {
                    dst(i, r) = src[static_cast<std::size_t>(
                        r * nq + q_idx[static_cast<std::size_t>(i)])];
                }
            }
            return dst;
        };
        auto v_to_pin = [&](const std::vector<double>& src) -> Eigen::MatrixXd {
            Eigen::MatrixXd dst(nv, robots);
            for (int r = 0; r < robots; ++r) {
                for (int i = 0; i < nv; ++i) {
                    dst(i, r) = src[static_cast<std::size_t>(
                        r * nv + v_idx[static_cast<std::size_t>(i)])];
                }
            }
            return dst;
        };
        auto j_to_pin = [&](const std::vector<double>& src) -> Eigen::VectorXd {
            Eigen::VectorXd dst(nj);
            for (int i = 0; i < nj; ++i) {
                dst[i] = src[static_cast<std::size_t>(j_idx[static_cast<std::size_t>(i)])];
            }
            return dst;
        };
        auto jbatch_to_pin = [&](const std::vector<double>& src) -> Eigen::MatrixXd {
            Eigen::MatrixXd dst(nj, robots);
            for (int r = 0; r < robots; ++r) {
                for (int i = 0; i < nj; ++i) {
                    dst(i, r) = src[static_cast<std::size_t>(
                        r * nj + j_idx[static_cast<std::size_t>(i)])];
                }
            }
            return dst;
        };
        auto q_from_pin = [&](const Eigen::MatrixXd& src) -> std::vector<double> {
            std::vector<double> dst(ru_all * static_cast<std::size_t>(nq));
            for (int r = 0; r < robots; ++r) {
                for (int i = 0; i < nq; ++i) {
                    dst[static_cast<std::size_t>(r * nq + q_idx[static_cast<std::size_t>(i)])]
                        = src(i, r);
                }
            }
            return dst;
        };
        auto v_from_pin = [&](const Eigen::MatrixXd& src) -> std::vector<double> {
            std::vector<double> dst(ru_all * static_cast<std::size_t>(nv));
            for (int r = 0; r < robots; ++r) {
                for (int i = 0; i < nv; ++i) {
                    dst[static_cast<std::size_t>(r * nv + v_idx[static_cast<std::size_t>(i)])]
                        = src(i, r);
                }
            }
            return dst;
        };

        articulus::simd::detail::ThreadPool pool(opt.threads);
        const int nworkers = pool.thread_count();
        auto par_robots = [&](auto&& fn) {
            pool.parallel_for((robots + kChunk - 1) / kChunk, [&](int chunk, int worker) {
                const int last = std::min(robots, (chunk + 1) * kChunk);
                for (int r = chunk * kChunk; r < last; ++r) {
                    fn(r, worker);
                }
            });
        };

        if (opt.problem == "sim" || opt.problem == "sim_dr") {
            const Eigen::MatrixXd q0 = q_to_pin(inputs.at("q"));
            const Eigen::MatrixXd v0 = v_to_pin(inputs.at("v"));
            const Eigen::MatrixXd target = jbatch_to_pin(inputs.at("q_target"));
            const Eigen::VectorXd kp = j_to_pin(inputs.at("kp"));
            const Eigen::VectorXd kd = j_to_pin(inputs.at("kd"));

            std::vector<pinocchio::Model> dr_models;
            if (opt.problem == "sim_dr") {
                const auto& scale = inputs.at("scale");
                const int nb = art_model.num_bodies() - 1;
                std::vector<int> body_scale_idx(static_cast<std::size_t>(pin_model.njoints), -1);
                for (int jid = 1; jid < pin_model.njoints; ++jid) {
                    const int av = art_v_by_name.at(pin_model.names[static_cast<std::size_t>(jid)]);
                    // Fixed-base models: body index b corresponds to joint v_index b-1.
                    for (int b = 1; b < art_model.num_bodies(); ++b) {
                        if (art_model.v_index()[b] == av) {
                            body_scale_idx[static_cast<std::size_t>(jid)] = b - 1;
                            break;
                        }
                    }
                }
                dr_models.reserve(ru_all);
                for (int r = 0; r < robots; ++r) {
                    pinocchio::Model mr = pin_model;
                    for (int jid = 1; jid < mr.njoints; ++jid) {
                        const int sidx = body_scale_idx[static_cast<std::size_t>(jid)];
                        const double s = scale[static_cast<std::size_t>(r * nb + sidx)];
                        mr.inertias[static_cast<std::size_t>(jid)].mass() *= s;
                        mr.inertias[static_cast<std::size_t>(jid)].inertia() *= s;
                    }
                    dr_models.push_back(std::move(mr));
                }
            }

            std::vector<std::unique_ptr<pinocchio::Data>> datas;
            for (int w = 0; w < nworkers; ++w) {
                datas.push_back(std::make_unique<pinocchio::Data>(pin_model));
            }
            Eigen::MatrixXd q_out(nq, robots), v_out(nv, robots);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    const pinocchio::Model& m
                        = dr_models.empty() ? pin_model : dr_models[static_cast<std::size_t>(r)];
                    pinocchio::Data& d = *datas[static_cast<std::size_t>(w)];
                    Eigen::VectorXd q = q0.col(r);
                    Eigen::VectorXd v = v0.col(r);
                    const auto tgt = target.col(r);
                    Eigen::VectorXd tau(nv);
                    for (int step = 0; step < kSimSteps; ++step) {
                        tau.array() = kp.array() * (tgt - q).array() - kd.array() * v.array();
                        v.noalias()
                            += kDt * pinocchio::aba(m, d, q, v, tau, pinocchio::Convention::WORLD);
                        q.noalias() += kDt * v;
                    }
                    q_out.col(r) = q;
                    v_out.col(r) = v;
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = q_from_pin(q_out);
                outputs["v"] = v_from_pin(v_out);
            }
            return;
        }

        if (opt.problem == "sim_contacts") {
            const Eigen::MatrixXd q0 = q_to_pin(inputs.at("q"));
            const Eigen::MatrixXd v0 = v_to_pin(inputs.at("v"));
            const Eigen::MatrixXd target = jbatch_to_pin(inputs.at("q_target"));
            const Eigen::VectorXd kp = j_to_pin(inputs.at("kp"));
            const Eigen::VectorXd kd = j_to_pin(inputs.at("kd"));

            const auto kind = (opt.contact_kind == "point") ? pinocchio::ContactType::CONTACT_3D
                                                            : pinocchio::ContactType::CONTACT_6D;
            std::vector<pinocchio::RigidConstraintModel> contacts;
            int total_cdim = 0;
            for (const SiteSpec& s : sites) {
                const auto fid = pin_model.getFrameId(s.body);
                const auto& frame = pin_model.frames[fid];
                Eigen::Matrix3d R;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        R(r, c) = s.placement[r * 4 + c];
                    }
                }
                const Eigen::Vector3d p(s.placement[3], s.placement[7], s.placement[11]);
                pinocchio::RigidConstraintModel cm(kind, pin_model, frame.parentJoint,
                    frame.placement * pinocchio::SE3(R, p),
                    pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED);
                cm.m_baumgarte_parameters.Kp = 0.0;
                cm.m_baumgarte_parameters.Kd = kContactKd;
                total_cdim += static_cast<int>(cm.residualSize());
                contacts.push_back(std::move(cm));
            }
            const bool use_lcaba = (kind == pinocchio::ContactType::CONTACT_6D);
            struct ContactWorker
            {
                explicit ContactWorker(const pinocchio::Model& m,
                    const std::vector<pinocchio::RigidConstraintModel>& cs, bool lcaba) :
                    data(m),
                    prox(lcaba ? pinocchio::ProximalSettings(1e-10, 1e-6, 50)
                               : pinocchio::ProximalSettings(1e-12, 0.0, 1))
                {
                    for (const auto& c : cs) {
                        cdatas.emplace_back(c);
                    }
                    pinocchio::initConstraintDynamics(m, data, cs, cdatas);
                    if (lcaba) {
                        pinocchio::computeJointMinimalOrdering(m, data, cs);
                    }
                }
                pinocchio::Data data;
                std::vector<pinocchio::RigidConstraintData> cdatas;
                pinocchio::ProximalSettings prox;
            };
            std::vector<std::unique_ptr<ContactWorker>> workers;
            for (int w = 0; w < nworkers; ++w) {
                workers.push_back(std::make_unique<ContactWorker>(pin_model, contacts, use_lcaba));
            }
            Eigen::MatrixXd q_out(nq, robots), v_out(nv, robots);
            Eigen::MatrixXd lam_out(total_cdim, robots);

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    auto& cw = *workers[static_cast<std::size_t>(w)];
                    Eigen::VectorXd q = q0.col(r), q_next(nq);
                    Eigen::VectorXd v = v0.col(r);
                    const auto tgt = target.col(r);
                    Eigen::VectorXd tau = Eigen::VectorXd::Zero(nv);
                    for (int step = 0; step < kSimSteps; ++step) {
                        tau.tail(nj).array() = kp.array() * (tgt - q.tail(nj)).array()
                            - kd.array() * v.tail(nj).array();
                        if (use_lcaba) {
                            // Pinocchio 4.1 lcaba reads data.oa[joint1_id] without resetting it
                            // between calls (stale acceleration from the previous step diverges).
                            for (const auto& c : contacts) {
                                cw.data.oa[c.joint1_id].setZero();
                            }
                        }
                        const auto& a = use_lcaba
                            ? pinocchio::lcaba(
                                  pin_model, cw.data, q, v, tau, contacts, cw.cdatas, cw.prox)
                            : pinocchio::constraintDynamics(
                                  pin_model, cw.data, q, v, tau, contacts, cw.cdatas, cw.prox);
                        v.noalias() += kDt * a;
                        pinocchio::integrate(pin_model, q, kDt * v, q_next);
                        q.swap(q_next);
                    }
                    q_out.col(r) = q;
                    v_out.col(r) = v;
                    if (use_lcaba) {
                        int off = 0;
                        for (const auto& cd : cw.cdatas) {
                            // lcaba stores the body-frame reaction force in contact_force;
                            // rotate to LOCAL_WORLD_ALIGNED and negate to match lambda_c.
                            lam_out.block<3, 1>(off, r).noalias()
                                = -(cd.oMc1.rotation() * cd.contact_force.linear());
                            lam_out.block<3, 1>(off + 3, r).noalias()
                                = -(cd.oMc1.rotation() * cd.contact_force.angular());
                            off += 6;
                        }
                    } else {
                        lam_out.col(r) = cw.data.lambda_c;
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["q"] = q_from_pin(q_out);
                outputs["v"] = v_from_pin(v_out);
                std::vector<double> lam(ru_all * static_cast<std::size_t>(total_cdim));
                const bool is6d = (opt.contact_kind != "point");
                for (int r = 0; r < robots; ++r) {
                    double* dst = lam.data() + static_cast<std::size_t>(r * total_cdim);
                    if (!is6d) {
                        for (int i = 0; i < total_cdim; ++i) {
                            dst[i] = lam_out(i, r);
                        }
                    } else {
                        for (int c = 0; c < total_cdim; c += 6) {
                            // Swap Pinocchio [force(0..2), torque(3..5)] -> Articulus [torque,
                            // force].
                            dst[c + 0] = lam_out(c + 3, r);
                            dst[c + 1] = lam_out(c + 4, r);
                            dst[c + 2] = lam_out(c + 5, r);
                            dst[c + 3] = lam_out(c + 0, r);
                            dst[c + 4] = lam_out(c + 1, r);
                            dst[c + 5] = lam_out(c + 2, r);
                        }
                    }
                }
                outputs["lambda"] = std::move(lam);
            }
            return;
        }

        if (opt.problem == "trajopt_fd" || opt.problem == "trajopt_id") {
            const bool fd = (opt.problem == "trajopt_fd");
            const Eigen::MatrixXd q = q_to_pin(inputs.at("q"));
            const Eigen::MatrixXd v = v_to_pin(inputs.at("v"));
            const Eigen::MatrixXd x_in = v_to_pin(inputs.at(fd ? "tau" : "a"));

            std::vector<std::unique_ptr<pinocchio::Data>> datas;
            for (int w = 0; w < nworkers; ++w) {
                datas.push_back(std::make_unique<pinocchio::Data>(pin_model));
            }
            const std::size_t m2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
            Eigen::MatrixXd x_out(nv, robots);
            std::vector<double> dq_buf(ru_all * m2, 0.0);
            std::vector<double> dv_buf(ru_all * m2, 0.0);
            std::vector<double> dx_buf(ru_all * m2, 0.0);
            using MatMap = Eigen::Map<Eigen::MatrixXd>;

            auto run = [&]() {
                par_robots([&](int r, int w) {
                    pinocchio::Data& d = *datas[static_cast<std::size_t>(w)];
                    const std::size_t off = static_cast<std::size_t>(r) * m2;
                    if (fd) {
                        pinocchio::computeABADerivatives(
                            pin_model, d, q.col(r), v.col(r), x_in.col(r));
                        x_out.col(r) = d.ddq;
                        std::copy_n(d.ddq_dq.data(), m2, dq_buf.data() + off);
                        std::copy_n(d.ddq_dv.data(), m2, dv_buf.data() + off);
                        std::copy_n(d.Minv.data(), m2, dx_buf.data() + off);
                    } else {
                        MatMap dqm(dq_buf.data() + off, nv, nv);
                        MatMap dvm(dv_buf.data() + off, nv, nv);
                        MatMap mm(dx_buf.data() + off, nv, nv);
                        pinocchio::computeRNEADerivatives(
                            pin_model, d, q.col(r), v.col(r), x_in.col(r), dqm, dvm, mm);
                        x_out.col(r) = d.tau;
                    }
                });
            };
            const double ms
                = time_host_ms(run, opt.samples, opt.sample_ms, opt.warmup_ms, opt.max_call_s);
            std::printf("RESULT mode=compute ms=%.10g\n", ms);
            if (!opt.outputs_path.empty()) {
                run();
                outputs["x"] = v_from_pin(x_out);
                auto mat_from_pin = [&](const std::vector<double>& buf, bool row_major,
                                        bool sym_upper) {
                    std::vector<double> out(ru_all * m2);
                    for (int r = 0; r < robots; ++r) {
                        const double* src = buf.data() + static_cast<std::size_t>(r) * m2;
                        double* dst = out.data() + static_cast<std::size_t>(r) * m2;
                        for (int row = 0; row < nv; ++row) {
                            const int arow = v_idx[static_cast<std::size_t>(row)];
                            for (int col = 0; col < nv; ++col) {
                                const int acol = v_idx[static_cast<std::size_t>(col)];
                                double val = row_major ? src[row * nv + col] : src[col * nv + row];
                                if (sym_upper && row > col) {
                                    val = row_major ? src[col * nv + row] : src[row * nv + col];
                                }
                                dst[arow * nv + acol] = val;
                            }
                        }
                    }
                    return out;
                };
                // Pinocchio's Data::ddq_dq and Data::ddq_dv are RowMajor; MatMap (RNEA) and
                // Data::Minv are ColMajor.
                outputs["dq"] = mat_from_pin(dq_buf, fd, false);
                outputs["dv"] = mat_from_pin(dv_buf, fd, false);
                outputs["dx"] = mat_from_pin(dx_buf, false, true);
            }
            return;
        }
        throw std::runtime_error("Pinocchio C++ does not support problem: " + opt.problem);
    }
#endif

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options opt = parse_args(argc, argv);
        const ArrayMap inputs = read_arrays(opt.inputs_path);
        const std::vector<SiteSpec> sites = read_sites(opt.sites_path);
        ArrayMap outputs;

        if (opt.backend == "pinocchio") {
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            run_pinocchio_cpp(opt, inputs, sites, outputs);
#else
            throw std::runtime_error("Built without Pinocchio support");
#endif
        } else if (opt.backend == "cpu") {
            if (opt.precision == "float") {
                run_articulus_cpu<float>(opt, inputs, sites, outputs);
            } else {
                run_articulus_cpu<double>(opt, inputs, sites, outputs);
            }
        } else if (opt.backend == "simd") {
            if (opt.precision == "float") {
                run_articulus_simd<float>(opt, inputs, sites, outputs);
            } else {
                run_articulus_simd<double>(opt, inputs, sites, outputs);
            }
        } else {
            throw std::runtime_error("Unknown backend: " + opt.backend);
        }

        if (!opt.outputs_path.empty()) {
            write_arrays(opt.outputs_path, outputs);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
