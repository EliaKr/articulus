// 25. Reverse-mode BPTT policy learning through contacts with Coulomb friction-cone penalties.
//
// Trains a neural torque policy on a floating-base Go2 standing on four point contacts using
// `constrained_step_vjp` and `center_of_mass_vjp`. Because `constrained_step_vjp` accepts exact
// contact-force cotangents `lambda_bar`, adding a Coulomb friction-cone penalty directly to the
// loss shapes ground-reaction forces while tracking a CoM sway trajectory — saving only O(T * nv)
// state along the rollout, with zero dense Jacobians.
#include "common.hpp"

#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_vjp.hpp>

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

    Vec standing_go2(const Model<double>& model)
    {
        Vec q(model.nq(), 0.0);
        neutral(model, q.data());
        q[6] = 0.32;
        for (const char* leg : { "FL", "FR", "RL", "RR" }) {
            q[coordinate_of(model, std::string(leg) + "_thigh")] = 0.75;
            q[coordinate_of(model, std::string(leg) + "_calf")] = -1.50;
        }
        return q;
    }

    struct Policy
    {
        int in_dim { 0 }, hid_dim { 0 }, out_dim { 0 };
        Vec w1, b1, w2, b2; // row-major: w1 is (hid, in), w2 is (out, hid)

        Policy(int in_d, int hid_d, int out_d, std::mt19937_64& rng) :
            in_dim(in_d),
            hid_dim(hid_d),
            out_dim(out_d),
            w1(hid_d * in_d),
            b1(hid_d, 0.0),
            w2(out_d * hid_d, 0.0),
            b2(out_d, 0.0)
        {
            const double lim = 1.0 / std::sqrt(static_cast<double>(in_d));
            std::uniform_real_distribution<double> dist(-lim, lim);
            for (double& x : w1) {
                x = dist(rng);
            }
            for (double& x : b1) {
                x = dist(rng);
            }
        }

        int num_params() const
        {
            return static_cast<int>(w1.size() + b1.size() + w2.size() + b2.size());
        }

        Vec flatten() const
        {
            Vec p;
            p.reserve(num_params());
            p.insert(p.end(), w1.begin(), w1.end());
            p.insert(p.end(), b1.begin(), b1.end());
            p.insert(p.end(), w2.begin(), w2.end());
            p.insert(p.end(), b2.begin(), b2.end());
            return p;
        }

        void load(const Vec& p)
        {
            std::size_t off = 0;
            auto copy = [&](Vec& dst) {
                std::copy(p.begin() + off, p.begin() + off + dst.size(), dst.begin());
                off += dst.size();
            };
            copy(w1);
            copy(b1);
            copy(w2);
            copy(b2);
        }

        void forward(const double* x, double* h, double* y) const
        {
            for (int i = 0; i < hid_dim; ++i) {
                double s = b1[i];
                for (int j = 0; j < in_dim; ++j) {
                    s += w1[i * in_dim + j] * x[j];
                }
                h[i] = std::tanh(s);
            }
            for (int o = 0; o < out_dim; ++o) {
                double s = b2[o];
                for (int i = 0; i < hid_dim; ++i) {
                    s += w2[o * hid_dim + i] * h[i];
                }
                y[o] = 25.0 * std::tanh(s / 25.0);
            }
        }

        void backward(const double* x, const double* h, const double* y, const double* y_bar,
            double* x_bar, Vec& dw1, Vec& db1, Vec& dw2, Vec& db2) const
        {
            Vec h_bar(hid_dim, 0.0);
            for (int o = 0; o < out_dim; ++o) {
                const double th = y[o] / 25.0;
                const double s_bar = y_bar[o] * (1.0 - th * th);
                db2[o] += s_bar;
                for (int i = 0; i < hid_dim; ++i) {
                    dw2[o * hid_dim + i] += s_bar * h[i];
                    h_bar[i] += w2[o * hid_dim + i] * s_bar;
                }
            }
            std::fill(x_bar, x_bar + in_dim, 0.0);
            for (int i = 0; i < hid_dim; ++i) {
                const double z_bar = h_bar[i] * (1.0 - h[i] * h[i]);
                db1[i] += z_bar;
                for (int j = 0; j < in_dim; ++j) {
                    dw1[i * in_dim + j] += z_bar * x[j];
                    x_bar[j] += w1[i * in_dim + j] * z_bar;
                }
            }
        }
    };

    struct StepCache
    {
        Vec q, v, tau, v_next, lam, x, h, y;
    };

    struct RolloutStats
    {
        double loss { 0.0 };
        double com_rmse { 0.0 };
        double slip_rate { 0.0 };
        Vec grad;
    };

    RolloutStats rollout_bptt(const Model<double>& model, const ContactSet<double>& contacts,
        const ConstraintSettings<double>& settings, Workspace<double>& ws,
        VjpWorkspace<double>& vjp, const Policy& policy, const Vec& q0, const Vec& v0,
        const Vec& q_stand, const std::vector<Vec3<double>>& target_com, int steps, double dt,
        double mu, double w_slip, bool compute_grad)
    {
        const int nq = model.nq();
        const int nv = model.nv();
        const int nj = nv - 6;
        const int nc = contacts.force_dimension();
        const int nfeet = nc / 3;

        std::vector<StepCache> tape(steps);
        Vec q = q0, v = v0, q_next(nq), v_next(nv), lam(nc);
        double com_loss = 0.0, slip_loss = 0.0, slip_rate = 0.0;

        for (int t = 0; t < steps; ++t) {
            StepCache& c = tape[t];
            c.q = q;
            c.v = v;
            Vec3<double> com;
            center_of_mass(model, ws, q.data(), &com);
            const Vec3<double> com_err = target_com[t] - com;

            c.x.resize(policy.in_dim);
            for (int j = 0; j < nj; ++j) {
                c.x[j] = q[7 + j] - q_stand[7 + j];
            }
            for (int j = 0; j < nv; ++j) {
                c.x[nj + j] = v[j];
            }
            c.x[nj + nv + 0] = com_err.x;
            c.x[nj + nv + 1] = com_err.y;
            c.x[nj + nv + 2] = com_err.z;

            c.h.resize(policy.hid_dim);
            c.y.resize(policy.out_dim);
            policy.forward(c.x.data(), c.h.data(), c.y.data());

            c.tau.assign(nv, 0.0);
            for (int j = 0; j < nj; ++j) {
                c.tau[6 + j] = 35.0 * (q_stand[7 + j] - q[7 + j]) - 2.0 * v[6 + j] + c.y[j];
            }

            constrained_step(model, ws, contacts, q.data(), v.data(), c.tau.data(), dt, settings,
                q_next.data(), v_next.data(), lam.data());
            c.v_next = v_next;
            c.lam = lam;

            Vec3<double> com_next;
            center_of_mass(model, ws, q_next.data(), &com_next);
            const Vec3<double> dc = com_next - target_com[t];
            com_loss += (dc.x * dc.x + dc.y * dc.y + dc.z * dc.z) / 3.0;

            int slipping = 0;
            for (int f = 0; f < nfeet; ++f) {
                const double lx = lam[3 * f + 0], ly = lam[3 * f + 1], lz = lam[3 * f + 2];
                const double tang = std::sqrt(lx * lx + ly * ly + 1e-8);
                const double norm = std::max(lz, 0.0);
                if (tang > mu * norm) {
                    ++slipping;
                }
                const double ex = std::max(0.0, tang - mu * norm);
                slip_loss += (ex * ex) / static_cast<double>(nfeet);
            }
            slip_rate += static_cast<double>(slipping) / static_cast<double>(nfeet * steps);

            q = q_next;
            v = v_next;
        }

        RolloutStats out;
        out.loss = com_loss / steps + w_slip * (slip_loss / steps);
        out.com_rmse = std::sqrt(com_loss / steps);
        out.slip_rate = slip_rate;
        if (!compute_grad) {
            return out;
        }

        Vec dw1(policy.w1.size(), 0.0), db1(policy.b1.size(), 0.0);
        Vec dw2(policy.w2.size(), 0.0), db2(policy.b2.size(), 0.0);
        Vec q_bar_next(nv, 0.0), v_bar_next(nv, 0.0);
        Vec q_bar(nv, 0.0), v_bar(nv, 0.0), tau_bar(nv, 0.0), lam_bar(nc, 0.0), lam_tmp(nc, 0.0);
        Vec com_q_bar(nv, 0.0), x_bar(policy.in_dim, 0.0);

        for (int t = steps - 1; t >= 0; --t) {
            const StepCache& c = tape[t];
            const Vec& q_after = (t + 1 < steps) ? tape[t + 1].q : q;

            // 1. CoM tracking cotangent on q_{t+1}
            Vec3<double> com_next;
            center_of_mass(model, ws, q_after.data(), &com_next);
            const Vec3<double> dc = com_next - target_com[t];
            const double com_scale = 2.0 / (3.0 * static_cast<double>(steps));
            const double com_bar_next[3] = { com_scale * dc.x, com_scale * dc.y, com_scale * dc.z };
            center_of_mass_vjp(model, ws, q_after.data(), com_bar_next, com_q_bar.data());
            for (int i = 0; i < nv; ++i) {
                q_bar_next[i] += com_q_bar[i];
            }

            // 2. Contact-force Coulomb friction-cone cotangent lambda_bar
            std::fill(lam_bar.begin(), lam_bar.end(), 0.0);
            const double slip_scale = 2.0 * w_slip / static_cast<double>(nfeet * steps);
            for (int f = 0; f < nfeet; ++f) {
                const double lx = c.lam[3 * f + 0], ly = c.lam[3 * f + 1], lz = c.lam[3 * f + 2];
                const double tang = std::sqrt(lx * lx + ly * ly + 1e-8);
                const double norm = std::max(lz, 0.0);
                const double ex = tang - mu * norm;
                if (ex > 0.0) {
                    const double g = slip_scale * ex;
                    lam_bar[3 * f + 0] = g * (lx / tang);
                    lam_bar[3 * f + 1] = g * (ly / tang);
                    if (lz > 0.0) {
                        lam_bar[3 * f + 2] = -g * mu;
                    }
                }
            }

            // 3. Matrix-free constrained-step VJP (pulls q_bar_next, v_bar_next, lambda_bar back)
            constrained_step_vjp(model, ws, vjp, contacts, c.q.data(), c.v.data(), c.tau.data(), dt,
                c.v_next.data(), q_bar_next.data(), v_bar_next.data(), lam_bar.data(), settings,
                lam_tmp.data(), q_bar.data(), v_bar.data(), tau_bar.data());

            // 4. Backprop tau_bar through PD + neural policy into (q_bar, v_bar, params)
            policy.backward(c.x.data(), c.h.data(), c.y.data(), tau_bar.data() + 6, x_bar.data(),
                dw1, db1, dw2, db2);
            for (int j = 0; j < nj; ++j) {
                q_bar[6 + j] += -35.0 * tau_bar[6 + j] + x_bar[j];
                v_bar[6 + j] += -2.0 * tau_bar[6 + j];
            }
            for (int j = 0; j < nv; ++j) {
                v_bar[j] += x_bar[nj + j];
            }
            const double com_bar_cur[3]
                = { -x_bar[nj + nv + 0], -x_bar[nj + nv + 1], -x_bar[nj + nv + 2] };
            center_of_mass_vjp(model, ws, c.q.data(), com_bar_cur, com_q_bar.data());
            for (int i = 0; i < nv; ++i) {
                q_bar[i] += com_q_bar[i];
            }

            q_bar_next = q_bar;
            v_bar_next = v_bar;
        }

        out.grad.reserve(policy.num_params());
        out.grad.insert(out.grad.end(), dw1.begin(), dw1.end());
        out.grad.insert(out.grad.end(), db1.begin(), db1.end());
        out.grad.insert(out.grad.end(), dw2.begin(), dw2.end());
        out.grad.insert(out.grad.end(), db2.begin(), db2.end());
        return out;
    }

    RolloutStats rollout_bptt_batch(const std::vector<Model<double>>& models,
        const ContactSet<double>& contacts, const ConstraintSettings<double>& settings,
        const Policy& policy, const Vec& q0, const Vec& v0, const Vec& q_stand,
        const std::vector<Vec3<double>>& target_com, int steps, double dt, double mu, double w_slip,
        bool compute_grad, int num_threads)
    {
        const int B = static_cast<int>(models.size());
        const int np = policy.num_params();
        const int workers = std::max(1, std::min(num_threads, B));

        std::vector<RolloutStats> partials(workers);
        auto run_slice = [&](int tid) {
            const int begin = (B * tid) / workers;
            const int end = (B * (tid + 1)) / workers;
            Workspace<double> ws(models[0]);
            VjpWorkspace<double> vjp(models[0]);
            RolloutStats acc;
            if (compute_grad) {
                acc.grad.assign(np, 0.0);
            }
            for (int b = begin; b < end; ++b) {
                const RolloutStats st = rollout_bptt(models[b], contacts, settings, ws, vjp, policy,
                    q0, v0, q_stand, target_com, steps, dt, mu, w_slip, compute_grad);
                acc.loss += st.loss;
                acc.com_rmse += st.com_rmse * st.com_rmse;
                acc.slip_rate += st.slip_rate;
                if (compute_grad) {
                    for (int i = 0; i < np; ++i) {
                        acc.grad[i] += st.grad[i];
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

        RolloutStats total;
        const double inv_b = 1.0 / static_cast<double>(B);
        double com_mse = 0.0;
        if (compute_grad) {
            total.grad.assign(np, 0.0);
        }
        for (const auto& p : partials) {
            total.loss += p.loss * inv_b;
            com_mse += p.com_rmse * inv_b;
            total.slip_rate += p.slip_rate * inv_b;
            if (compute_grad) {
                for (int i = 0; i < np; ++i) {
                    total.grad[i] += p.grad[i] * inv_b;
                }
            }
        }
        total.com_rmse = std::sqrt(com_mse);
        return total;
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 25_vjp_contact_policy_friction [--batch 8] [--threads 0] [--steps 30] "
            "[--epochs 25] [--dt 0.005] [--mu 0.25] [--seed 0]");
        const int batch = std::max(1, args.integer("batch", 8));
        const int req_threads = args.integer("threads", 0);
        const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        const int num_threads = req_threads > 0 ? req_threads : std::min(hw, batch);
        const int steps = args.integer("steps", 30);
        const int epochs = args.integer("epochs", 25);
        const double dt = args.number("dt", 0.005);
        const double mu = args.number("mu", 0.25);
        const int seed = args.integer("seed", 0);
        args.finish();

        const Robot robot = load_robot("go2", true);
        const Model<double>& model = robot.model;
        const int nv = model.nv();
        const int nj = nv - 6;

        // Per-robot gravity domain randomization
        std::mt19937_64 dr_rng(static_cast<std::uint64_t>(seed));
        std::uniform_real_distribution<double> g_dist(-0.2, 0.2);
        std::vector<Model<double>> models;
        models.reserve(batch);
        for (int b = 0; b < batch; ++b) {
            models.push_back(model.with_gravity(
                Vec3<double> { g_dist(dr_rng), g_dist(dr_rng), -9.81 + g_dist(dr_rng) }));
        }

        std::vector<Contact> foot_contacts;
        for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
            foot_contacts.push_back(
                { model.frame_index(foot), ContactKind::Point, ReferenceFrame::LocalWorldAligned });
        }
        const ContactSet<double> contacts(model, foot_contacts);
        ConstraintSettings<double> settings;
        settings.solver = ConstraintSolver::Direct;
        settings.Kp = 100.0;
        settings.Kd = 20.0;

        Workspace<double> ws(model);
        const Vec q0 = standing_go2(model);
        const Vec v0(nv, 0.0);
        Vec3<double> com0;
        center_of_mass(model, ws, q0.data(), &com0);

        // Lateral + vertical CoM sway target
        std::vector<Vec3<double>> target_com(steps);
        for (int t = 0; t < steps; ++t) {
            const double s = static_cast<double>(t) / std::max(steps - 1, 1);
            const double wave = std::sin(3.14159265358979323846 * s);
            target_com[t] = Vec3<double> { com0.x, com0.y + 0.06 * wave, com0.z - 0.03 * wave };
        }

        std::printf("25. VJP contact policy + friction cone (C++, B=%d, %dT, T=%d, mu=%.2f)\n",
            batch, num_threads, steps, mu);
        Report report;

        // 1. Directional BPTT gradient check (including dL/dlambda!) vs central finite differences
        {
            std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
            Policy pol(nj + nv + 3, 16, nj, rng);
            std::uniform_real_distribution<double> init_d(-0.1, 0.1);
            Vec theta(pol.num_params());
            for (double& x : theta) {
                x = init_d(rng);
            }
            pol.load(theta);

            const int fd_steps = std::min(6, steps);
            const RolloutStats st = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0,
                target_com, fd_steps, dt, mu, 1e-2, true, num_threads);

            std::normal_distribution<double> norm_d(0.0, 1.0);
            Vec dir(pol.num_params());
            double norm = 0.0;
            for (double& d : dir) {
                d = norm_d(rng);
                norm += d * d;
            }
            norm = std::sqrt(norm);
            double analytic = 0.0;
            for (std::size_t i = 0; i < dir.size(); ++i) {
                dir[i] /= norm;
                analytic += st.grad[i] * dir[i];
            }
            const double eps = 1e-7;
            Vec tp = theta, tm = theta;
            for (std::size_t i = 0; i < dir.size(); ++i) {
                tp[i] += eps * dir[i];
                tm[i] -= eps * dir[i];
            }
            pol.load(tp);
            const double lp = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0,
                target_com, fd_steps, dt, mu, 1e-2, false, num_threads)
                                  .loss;
            pol.load(tm);
            const double lm = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0,
                target_com, fd_steps, dt, mu, 1e-2, false, num_threads)
                                  .loss;
            const double fd = (lp - lm) / (2.0 * eps);
            const double rel_err = std::abs(analytic - fd) / std::max(std::abs(fd), 1e-12);
            report.check(rel_err < 1e-4,
                "BPTT gradient w/ contact-force penalty matches FD (rel err = "
                    + std::to_string(rel_err) + ")");
        }

        // 2. Train policy with Adam
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        Policy policy(nj + nv + 3, 16, nj, rng);
        Vec theta = policy.flatten();
        Vec m_adam(theta.size(), 0.0), v_adam(theta.size(), 0.0);
        const double lr = 3e-2, beta1 = 0.9, beta2 = 0.999, eps_a = 1e-8;

        const auto wall0 = std::chrono::steady_clock::now();
        const RolloutStats init = rollout_bptt_batch(models, contacts, settings, policy, q0, v0, q0,
            target_com, steps, dt, mu, 1e-3, false, num_threads);
        std::printf("epoch  0: loss = %.5f, com_rmse = %.2f cm, slip = %.1f%%\n", init.loss,
            init.com_rmse * 100.0, init.slip_rate * 100.0);

        double final_loss = init.loss;
        for (int ep = 1; ep <= epochs; ++ep) {
            const RolloutStats st = rollout_bptt_batch(models, contacts, settings, policy, q0, v0,
                q0, target_com, steps, dt, mu, 1e-3, true, num_threads);
            final_loss = st.loss;
            const double bc1 = 1.0 - std::pow(beta1, ep);
            const double bc2 = 1.0 - std::pow(beta2, ep);
            for (std::size_t i = 0; i < theta.size(); ++i) {
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * st.grad[i];
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * st.grad[i] * st.grad[i];
                theta[i] -= lr * (m_adam[i] / bc1) / (std::sqrt(v_adam[i] / bc2) + eps_a);
            }
            policy.load(theta);
            if (ep == 1 || ep == epochs / 2 || ep == epochs) {
                std::printf("epoch %2d: loss = %.5f, com_rmse = %.2f cm, slip = %.1f%%\n", ep,
                    st.loss, st.com_rmse * 100.0, st.slip_rate * 100.0);
            }
        }
        const double elapsed_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();
        report.check(final_loss < 0.7 * init.loss,
            "BPTT reduced loss " + std::to_string(init.loss) + " -> " + std::to_string(final_loss)
                + " in " + std::to_string(elapsed_ms) + " ms");

        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
