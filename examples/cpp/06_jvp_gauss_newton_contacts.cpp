// 24. Forward-mode Gauss-Newton / Levenberg-Marquardt through contacts (constant memory).
//
// Tunes a standing balance controller on a floating-base Go2 with four point contacts under a
// lateral external push using `articulus::TangentGroup<double>` and `constrained_step_jvp`. All k
// parameter tangents share one contact factorization per step, and J^T J / J^T r are accumulated
// on the fly with zero trajectory storage (constant memory regardless of horizon length).
#include "common.hpp"

#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_jvp.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace articulus;
using namespace articulus::examples;

namespace
{

    SE3<double> base_pose_of(const double* q)
    {
        return SE3<double>(SO3<double>(Quaternion<double>(q[0], q[1], q[2], q[3]).normalized()),
            Vec3<double> { q[4], q[5], q[6] });
    }

    Vec standing_go2(const Model<double>& model)
    {
        Vec q(model.nq(), 0.0);
        neutral(model, q.data());
        q[6] = 0.32;
        for (const char* leg : { "FL", "FR", "RL", "RR" }) {
            q[coordinate_of(model, std::string(leg) + "_thigh")] = 0.75;
            q[coordinate_of(model, std::string(leg) + "_calf")] = -1.50;
        }
        Workspace<double> ws(model);
        std::vector<SE3<double>> frames(model.num_frames());
        forward_frame_kinematics(
            model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        q[6] -= frames[model.frame_index("FL_foot")].translation.z;
        return q;
    }

    // Solve symmetric positive-definite A x = b via Cholesky decomposition (in-place on copy).
    bool solve_spd(
        const std::vector<double>& A, const std::vector<double>& b, int n, std::vector<double>& x)
    {
        std::vector<double> L(n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = A[i * n + j];
                for (int p = 0; p < j; ++p) {
                    sum -= L[i * n + p] * L[j * n + p];
                }
                if (i == j) {
                    if (sum <= 1e-18 || !std::isfinite(sum)) {
                        return false;
                    }
                    L[i * n + j] = std::sqrt(sum);
                } else {
                    L[i * n + j] = sum / L[j * n + j];
                }
            }
        }
        std::vector<double> y(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = b[i];
            for (int p = 0; p < i; ++p) {
                sum -= L[i * n + p] * y[p];
            }
            y[i] = sum / L[i * n + i];
        }
        x.assign(n, 0.0);
        for (int i = n - 1; i >= 0; --i) {
            double sum = y[i];
            for (int p = i + 1; p < n; ++p) {
                sum -= L[p * n + i] * x[p];
            }
            x[i] = sum / L[i * n + i];
        }
        return true;
    }

    // Minimum-norm static-equilibrium torques tau_eq = g_j - Jc_j^T lam0, where Jc_b^T lam0 = g_b.
    Vec static_equilibrium_torques(
        const Model<double>& model, const Vec& q, const std::vector<int>& foot_frames)
    {
        const int nv = model.nv(), nj = nv - 6, nc = 3 * static_cast<int>(foot_frames.size());
        Workspace<double> ws(model);
        Vec zero_v(nv, 0.0), g(nv, 0.0), Jf(6 * nv, 0.0);
        rnea(model, ws, q.data(), zero_v.data(), zero_v.data(), g.data());
        Vec Jc(nc * nv, 0.0);
        for (std::size_t f = 0; f < foot_frames.size(); ++f) {
            frame_jacobian(
                model, ws, q.data(), foot_frames[f], Jf.data(), ReferenceFrame::LocalWorldAligned);
            for (int c = 0; c < nv; ++c) {
                for (int r = 0; r < 3; ++r) {
                    Jc[(3 * f + r) * nv + c] = Jf[c * 6 + 3 + r];
                }
            }
        }
        std::vector<double> G(36, 0.0), gb(6, 0.0), y;
        for (int i = 0; i < 6; ++i) {
            gb[i] = g[i];
            for (int j = 0; j < 6; ++j) {
                double s = 0.0;
                for (int r = 0; r < nc; ++r) {
                    s += Jc[r * nv + i] * Jc[r * nv + j];
                }
                G[i * 6 + j] = s;
            }
        }
        solve_spd(G, gb, 6, y);
        Vec lam0(nc, 0.0);
        for (int r = 0; r < nc; ++r) {
            for (int i = 0; i < 6; ++i) {
                lam0[r] += Jc[r * nv + i] * y[i];
            }
        }
        Vec tau_eq(nj, 0.0);
        for (int j = 0; j < nj; ++j) {
            double jt = 0.0;
            for (int r = 0; r < nc; ++r) {
                jt += Jc[r * nv + (6 + j)] * lam0[r];
            }
            tau_eq[j] = g[6 + j] - jt;
        }
        return tau_eq;
    }

    struct RolloutResult
    {
        double cost { 0.0 };
        double peak_slip { 0.0 };
        std::vector<double> JTJ;
        std::vector<double> JTr;
    };

    RolloutResult rollout_gn(const Model<double>& model, const ContactSet<double>& contacts,
        const ConstraintSettings<double>& settings, Workspace<double>& ws,
        JvpWorkspace<double>& jvp, const Vec& q0, const Vec& v0, const Vec& q_ref,
        const Vec& tau_eq, const SE3<double>& base_ref,
        const std::vector<std::vector<SpatialForce<double>>>& f_ext, const Vec& params, int steps,
        double dt, double mu, bool with_jvp)
    {
        const int nq = model.nq();
        const int nv = model.nv();
        const int nj = nv - 6;
        const int k = static_cast<int>(params.size());
        const int nc = contacts.force_dimension();
        const int nfeet = nc / 3;
        const int m = 6 + 6 + nj + nfeet;
        const double scale = 1.0 / static_cast<double>(steps);

        RolloutResult out;
        if (with_jvp) {
            out.JTJ.assign(k * k, 0.0);
            out.JTr.assign(k, 0.0);
        }

        // Unpack parameters: [log_kp (nj), log_kd (nj), k_base (6)]
        Vec kp(nj), dkp_dp(nj), kd(nj), dkd_dp(nj);
        for (int j = 0; j < nj; ++j) {
            const double raw_kp = std::exp(params[j]);
            kp[j] = std::clamp(raw_kp, 1.0, 250.0);
            dkp_dp[j] = (raw_kp > 1.0 && raw_kp < 250.0) ? raw_kp : 0.0;
            const double raw_kd = std::exp(params[nj + j]);
            kd[j] = std::clamp(raw_kd, 0.1, 30.0);
            dkd_dp[j] = (raw_kd > 0.1 && raw_kd < 30.0) ? raw_kd : 0.0;
        }
        const double* k_base = params.data() + 2 * nj;

        Vec q = q0, v = v0, q_next(nq), v_next(nv), tau(nv, 0.0), lam(nc, 0.0);
        Vec dq(k * nv, 0.0), dv(k * nv, 0.0), dtau(k * nv, 0.0);
        Vec dq_next(k * nv, 0.0), dv_next(k * nv, 0.0), dlam(k * nc, 0.0);
        Vec r(m, 0.0), dr(k * m, 0.0);

        const Twist6<double> zero_twist { Vec3<double> { 0, 0, 0 }, Vec3<double> { 0, 0, 0 } };
        const int thigh_j[4]
            = { coordinate_of(model, "FL_thigh") - 7, coordinate_of(model, "FR_thigh") - 7,
                  coordinate_of(model, "RL_thigh") - 7, coordinate_of(model, "RR_thigh") - 7 };
        const int calf_j[4]
            = { coordinate_of(model, "FL_calf") - 7, coordinate_of(model, "FR_calf") - 7,
                  coordinate_of(model, "RL_calf") - 7, coordinate_of(model, "RR_calf") - 7 };

        for (int t = 0; t < steps; ++t) {
            Vec q_ref_t = q_ref;
            const double sq = 0.16 * std::pow(std::sin(3.14159265358979323846 * t / steps), 2);
            for (int l = 0; l < 4; ++l) {
                q_ref_t[7 + thigh_j[l]] += sq;
                q_ref_t[7 + calf_j[l]] -= 2.0 * sq;
            }
            const SE3<double> base_pose = base_pose_of(q.data());
            const Twist6<double> base_err = (base_pose.inverse() * base_ref).log();
            const double be[6] = { base_err.angular.x, base_err.angular.y, base_err.angular.z,
                base_err.linear.x, base_err.linear.y, base_err.linear.z };

            std::fill(tau.begin(), tau.end(), 0.0);
            Vec pre_tanh(nj, 0.0), sech2(nj, 0.0);
            for (int j = 0; j < nj; ++j) {
                const double u = tau_eq[j] + kp[j] * (q_ref_t[7 + j] - q[7 + j]) - kd[j] * v[6 + j]
                    + be[0] * k_base[0] + be[1] * k_base[1] + be[3] * k_base[3] + be[4] * k_base[4];
                pre_tanh[j] = u;
                const double th = std::tanh(u / 35.0);
                tau[6 + j] = 35.0 * th;
                sech2[j] = 1.0 - th * th;
            }

            if (!with_jvp) {
                constrained_step<double>(model, ws, contacts, q.data(), v.data(), tau.data(), dt,
                    settings, q_next.data(), v_next.data(), lam.data(), nullptr, nullptr,
                    f_ext[t].data());
            } else {
                std::fill(dtau.begin(), dtau.end(), 0.0);
                for (int d = 0; d < k; ++d) {
                    const double* dq_d = dq.data() + d * nv;
                    const double* dv_d = dv.data() + d * nv;
                    double* dtau_d = dtau.data() + d * nv;
                    const Twist6<double> delta_base {
                        Vec3<double> { dq_d[0], dq_d[1], dq_d[2] },
                        Vec3<double> { dq_d[3], dq_d[4], dq_d[5] },
                    };
                    const Twist6<double> dbe_tw
                        = SE3<double>::log_jvp(base_ref, base_pose, zero_twist, delta_base);
                    const double dbe[6] = { dbe_tw.angular.x, dbe_tw.angular.y, dbe_tw.angular.z,
                        dbe_tw.linear.x, dbe_tw.linear.y, dbe_tw.linear.z };
                    for (int j = 0; j < nj; ++j) {
                        double du = -kp[j] * dq_d[6 + j] - kd[j] * dv_d[6 + j] + dbe[0] * k_base[0]
                            + dbe[1] * k_base[1] + dbe[3] * k_base[3] + dbe[4] * k_base[4];
                        if (d == j) {
                            du += dkp_dp[j] * (q_ref_t[7 + j] - q[7 + j]);
                        } else if (d == nj + j) {
                            du -= dkd_dp[j] * v[6 + j];
                        } else if (d == 2 * nj + 0) {
                            du += be[0];
                        } else if (d == 2 * nj + 1) {
                            du += be[1];
                        } else if (d == 2 * nj + 3) {
                            du += be[3];
                        } else if (d == 2 * nj + 4) {
                            du += be[4];
                        }
                        dtau_d[6 + j] = sech2[j] * du;
                    }
                }
                // --8<-- [start:jvp_step]
                const TangentGroup<double> group(k, dq.data(), dv.data(), dtau.data());
                constrained_step_jvp<double>(model, ws, jvp, contacts, q.data(), v.data(),
                    tau.data(), group, dt, settings, q_next.data(), v_next.data(), lam.data(),
                    dq_next.data(), dv_next.data(), dlam.data(), nullptr, nullptr, f_ext[t].data());
                // --8<-- [end:jvp_step]
            }

            // Step residual r_t and its tangents dr_t (accumulated on the fly, zero tape!)
            const SE3<double> next_pose = base_pose_of(q_next.data());
            const Twist6<double> next_err = (next_pose.inverse() * base_ref).log();
            const double ne[6] = { next_err.angular.x, next_err.angular.y, next_err.angular.z,
                next_err.linear.x, next_err.linear.y, next_err.linear.z };
            for (int i = 0; i < 6; ++i) {
                r[i] = 5.0 * ne[i];
                r[6 + i] = 0.5 * v_next[i];
            }
            for (int j = 0; j < nj; ++j) {
                r[12 + j] = 0.02 * (tau[6 + j] - tau_eq[j]);
            }
            int slipping = 0;
            for (int f = 0; f < nfeet; ++f) {
                const double lx = lam[3 * f + 0], ly = lam[3 * f + 1], lz = lam[3 * f + 2];
                const double tang = std::sqrt(lx * lx + ly * ly + 1e-8);
                const double norm = std::max(lz, 0.0);
                if (tang > mu * norm) {
                    ++slipping;
                }
                r[12 + nj + f] = 0.35 * std::max(0.0, tang - mu * norm);
            }
            out.peak_slip = std::max(
                out.peak_slip, static_cast<double>(slipping) / static_cast<double>(nfeet));

            double r2 = 0.0;
            for (int i = 0; i < m; ++i) {
                r2 += r[i] * r[i];
            }
            out.cost += 0.5 * r2 * scale;

            if (with_jvp) {
                for (int d = 0; d < k; ++d) {
                    const double* dqn = dq_next.data() + d * nv;
                    const double* dvn = dv_next.data() + d * nv;
                    const double* dt_d = dtau.data() + d * nv;
                    const double* dl_d = dlam.data() + d * nc;
                    double* dr_d = dr.data() + d * m;

                    const Twist6<double> delta_next {
                        Vec3<double> { dqn[0], dqn[1], dqn[2] },
                        Vec3<double> { dqn[3], dqn[4], dqn[5] },
                    };
                    const Twist6<double> dne_tw
                        = SE3<double>::log_jvp(base_ref, next_pose, zero_twist, delta_next);
                    const double dne[6] = { dne_tw.angular.x, dne_tw.angular.y, dne_tw.angular.z,
                        dne_tw.linear.x, dne_tw.linear.y, dne_tw.linear.z };
                    for (int i = 0; i < 6; ++i) {
                        dr_d[i] = 5.0 * dne[i];
                        dr_d[6 + i] = 0.5 * dvn[i];
                    }
                    for (int j = 0; j < nj; ++j) {
                        dr_d[12 + j] = 0.02 * dt_d[6 + j];
                    }
                    for (int f = 0; f < nfeet; ++f) {
                        const double lx = lam[3 * f + 0], ly = lam[3 * f + 1], lz = lam[3 * f + 2];
                        const double tang = std::sqrt(lx * lx + ly * ly + 1e-8);
                        const double norm = std::max(lz, 0.0);
                        if (tang > mu * norm) {
                            const double dtang
                                = (lx * dl_d[3 * f + 0] + ly * dl_d[3 * f + 1]) / tang;
                            const double dnorm = (lz > 0.0) ? dl_d[3 * f + 2] : 0.0;
                            dr_d[12 + nj + f] = 0.35 * (dtang - mu * dnorm);
                        } else {
                            dr_d[12 + nj + f] = 0.0;
                        }
                    }
                }
                for (int i = 0; i < k; ++i) {
                    const double* dri = dr.data() + i * m;
                    double jtr_i = 0.0;
                    for (int p = 0; p < m; ++p) {
                        jtr_i += dri[p] * r[p];
                    }
                    out.JTr[i] += jtr_i * scale;
                    for (int j = i; j < k; ++j) {
                        const double* drj = dr.data() + j * m;
                        double s = 0.0;
                        for (int p = 0; p < m; ++p) {
                            s += dri[p] * drj[p];
                        }
                        out.JTJ[i * k + j] += s * scale;
                    }
                }
                dq.swap(dq_next);
                dv.swap(dv_next);
            }
            q.swap(q_next);
            v.swap(v_next);
        }

        if (with_jvp) {
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < i; ++j) {
                    out.JTJ[i * k + j] = out.JTJ[j * k + i];
                }
            }
        }
        return out;
    }

    RolloutResult rollout_gn_batch(const Model<double>& model, const ContactSet<double>& contacts,
        const ConstraintSettings<double>& settings, const Vec& q0, const Vec& v0, const Vec& q_ref,
        const Vec& tau_eq, const SE3<double>& base_ref,
        const std::vector<std::vector<std::vector<SpatialForce<double>>>>& f_ext_batch,
        const Vec& params, int steps, double dt, double mu, bool with_jvp, int num_threads)
    {
        const int B = static_cast<int>(f_ext_batch.size());
        const int k = static_cast<int>(params.size());
        const int workers = std::max(1, std::min(num_threads, B));

        std::vector<RolloutResult> partials(workers);
        auto run_slice = [&](int tid) {
            const int begin = (B * tid) / workers;
            const int end = (B * (tid + 1)) / workers;
            Workspace<double> ws(model);
            JvpWorkspace<double> jvp(model);
            RolloutResult acc;
            if (with_jvp) {
                acc.JTJ.assign(k * k, 0.0);
                acc.JTr.assign(k, 0.0);
            }
            for (int b = begin; b < end; ++b) {
                const RolloutResult r = rollout_gn(model, contacts, settings, ws, jvp, q0, v0,
                    q_ref, tau_eq, base_ref, f_ext_batch[b], params, steps, dt, mu, with_jvp);
                acc.cost += r.cost;
                acc.peak_slip = std::max(acc.peak_slip, r.peak_slip);
                if (with_jvp) {
                    for (int i = 0; i < k * k; ++i) {
                        acc.JTJ[i] += r.JTJ[i];
                    }
                    for (int i = 0; i < k; ++i) {
                        acc.JTr[i] += r.JTr[i];
                    }
                }
            }
            partials[tid] = std::move(acc);
        };

        if (workers == 1) {
            run_slice(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(workers - 1);
            for (int tid = 1; tid < workers; ++tid) {
                pool.emplace_back(run_slice, tid);
            }
            run_slice(0);
            for (auto& th : pool) {
                th.join();
            }
        }

        RolloutResult total;
        const double inv_b = 1.0 / static_cast<double>(B);
        if (with_jvp) {
            total.JTJ.assign(k * k, 0.0);
            total.JTr.assign(k, 0.0);
        }
        for (const auto& p : partials) {
            total.cost += p.cost * inv_b;
            total.peak_slip = std::max(total.peak_slip, p.peak_slip);
            if (with_jvp) {
                for (int i = 0; i < k * k; ++i) {
                    total.JTJ[i] += p.JTJ[i] * inv_b;
                }
                for (int i = 0; i < k; ++i) {
                    total.JTr[i] += p.JTr[i] * inv_b;
                }
            }
        }
        return total;
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 06_jvp_gauss_newton_contacts [--batch 8] [--threads 0] [--steps 30] [--iters "
            "8] [--dt 0.005] [--seed 0]");
        const int batch = std::max(1, args.integer("batch", 8));
        const int req_threads = args.integer("threads", 0);
        const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        const int num_threads = req_threads > 0 ? req_threads : std::min(hw, batch);
        const int steps = args.integer("steps", 30);
        const int iters = args.integer("iters", 8);
        const double dt = args.number("dt", 0.005);
        const int seed = args.integer("seed", 0);
        args.finish();

        const Robot robot = load_robot("go2", true);
        const Model<double>& model = robot.model;
        const int nv = model.nv();
        const int nj = nv - 6;

        std::vector<Contact> foot_contacts;
        std::vector<int> foot_frames;
        for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
            const int fid = model.frame_index(foot);
            foot_frames.push_back(fid);
            foot_contacts.push_back({ fid, ContactKind::Point, ReferenceFrame::LocalWorldAligned });
        }
        const ContactSet<double> contacts(model, foot_contacts);
        ConstraintSettings<double> settings;
        settings.solver = ConstraintSolver::Direct;
        settings.Kp = 100.0;
        settings.Kd = 20.0;

        const Vec q0 = standing_go2(model);
        const Vec tau_eq = static_equilibrium_torques(model, q0, foot_frames);
        const Vec v0(nv, 0.0);
        const SE3<double> base_ref = base_pose_of(q0.data());

        // Per-robot external lateral push pulses on the floating base
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        std::uniform_real_distribution<double> push_dist(-45.0, 45.0);
        const int base_body = model.body_index("base");
        std::vector<std::vector<std::vector<SpatialForce<double>>>> f_ext_batch(batch,
            std::vector<std::vector<SpatialForce<double>>>(
                steps, std::vector<SpatialForce<double>>(model.num_bodies())));
        const int t0 = std::max(2, steps / 4);
        const int t1 = std::max(5, steps / 2);
        for (int b = 0; b < batch; ++b) {
            const double fx = push_dist(rng);
            const double fy = push_dist(rng);
            for (int t = t0; t < t1; ++t) {
                f_ext_batch[b][t][base_body].force = Vec3<double> { fx, fy, 0.0 };
            }
        }

        const int k = 2 * nj + 6;
        Vec params(k, 0.0);
        for (int j = 0; j < nj; ++j) {
            params[j] = std::log(8.0);
            params[nj + j] = std::log(0.5);
        }
        const double mu = 0.6;

        std::printf("06. JVP Gauss-Newton through contacts (C++, B=%d, %dT, k=%d, T=%d)\n", batch,
            num_threads, k, steps);
        Report report;

        // 1. Verify J^T r against central finite differences on a 10-step rollout
        const int fd_steps = std::min(10, steps);
        const RolloutResult res0 = rollout_gn_batch(model, contacts, settings, q0, v0, q0, tau_eq,
            base_ref, f_ext_batch, params, fd_steps, dt, mu, true, num_threads);
        const double eps = 1e-6;
        double err_sq = 0.0, fd_sq = 0.0;
        for (int j = 0; j < k; ++j) {
            Vec pp = params, pm = params;
            pp[j] += eps;
            pm[j] -= eps;
            const double cp = rollout_gn_batch(model, contacts, settings, q0, v0, q0, tau_eq,
                base_ref, f_ext_batch, pp, fd_steps, dt, mu, false, num_threads)
                                  .cost;
            const double cm = rollout_gn_batch(model, contacts, settings, q0, v0, q0, tau_eq,
                base_ref, f_ext_batch, pm, fd_steps, dt, mu, false, num_threads)
                                  .cost;
            const double fd = (cp - cm) / (2.0 * eps);
            const double diff = res0.JTr[j] - fd;
            err_sq += diff * diff;
            fd_sq += fd * fd;
        }
        const double rel_err = std::sqrt(err_sq) / std::max(std::sqrt(fd_sq), 1e-12);
        report.check(rel_err < 1e-4,
            "JVP gradient matches finite difference (rel err = " + std::to_string(rel_err) + ")");

        // 2. Run Levenberg-Marquardt
        const auto wall0 = std::chrono::steady_clock::now();
        double damping = 1e-2;
        const RolloutResult init = rollout_gn_batch(model, contacts, settings, q0, v0, q0, tau_eq,
            base_ref, f_ext_batch, params, steps, dt, mu, false, num_threads);
        double cost = init.cost;
        std::printf("iter 0: cost = %.4f, peak_slip = %.1f%%\n", cost, init.peak_slip * 100.0);

        // --8<-- [start:lm_step]
        for (int it = 1; it <= iters; ++it) {
            const RolloutResult gn = rollout_gn_batch(model, contacts, settings, q0, v0, q0, tau_eq,
                base_ref, f_ext_batch, params, steps, dt, mu, true, num_threads);
            std::vector<double> A = gn.JTJ;
            std::vector<double> rhs(k);
            for (int i = 0; i < k; ++i) {
                A[i * k + i] += damping * (gn.JTJ[i * k + i] + 1.0);
                rhs[i] = -gn.JTr[i];
            }
            std::vector<double> step;
            bool ok = solve_spd(A, rhs, k, step);
            Vec cand = params;
            if (ok) {
                for (int i = 0; i < k; ++i) {
                    cand[i] += step[i];
                }
            }
            const RolloutResult trial = rollout_gn_batch(model, contacts, settings, q0, v0, q0,
                tau_eq, base_ref, f_ext_batch, cand, steps, dt, mu, false, num_threads);
            if (ok && trial.cost < cost) {
                params = cand;
                cost = trial.cost;
                damping = std::max(damping * 0.3, 1e-6);
                std::printf("iter %d: cost = %.4f, peak_slip = %.1f%% (accepted)\n", it, cost,
                    trial.peak_slip * 100.0);
            } else {
                damping = std::min(damping * 5.0, 1e4);
                std::printf(
                    "iter %d: cost = %.4f (rejected, damping -> %.1e)\n", it, cost, damping);
            }
        }
        // --8<-- [end:lm_step]
        const double elapsed_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();
        const double reduction = (init.cost - cost) / std::max(init.cost, 1e-12);
        report.check(reduction > 0.25,
            "LM reduced objective by " + std::to_string(reduction * 100.0) + "% in "
                + std::to_string(elapsed_ms) + " ms");

        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
