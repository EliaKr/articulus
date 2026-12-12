// 07. Reverse-mode BPTT policy learning on Unitree G1 balancing on one leg with friction-cone
// penalties.
//
// Trains a closed-loop MLP torque policy on a floating-base Unitree G1 humanoid (29 DoF, 23
// actuated joints) balancing on its left foot (6-D WRENCH contact at `left_sole` in
// LOCAL_WORLD_ALIGNED) with the right swing leg raised. Uses `constrained_step_vjp` (with exact 6-D
// contact-wrench cotangents `lambda_bar`) and `center_of_mass_vjp` to penalize Coulomb
// friction-cone violations, foot tension, and foot moments directly while tracking a lateral +
// vertical CoM sway trajectory.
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
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace articulus;
using namespace articulus::examples;

namespace
{

    // Solve 6x6 linear system A x = b via Gaussian elimination with partial pivoting.
    void solve_6x6(double A[6][6], double b[6], double x[6])
    {
        for (int col = 0; col < 6; ++col) {
            int piv = col;
            for (int r = col + 1; r < 6; ++r) {
                if (std::abs(A[r][col]) > std::abs(A[piv][col])) {
                    piv = r;
                }
            }
            for (int c = col; c < 6; ++c) {
                std::swap(A[col][c], A[piv][c]);
            }
            std::swap(b[col], b[piv]);
            const double inv = 1.0 / A[col][col];
            for (int r = col + 1; r < 6; ++r) {
                const double f = A[r][col] * inv;
                for (int c = col; c < 6; ++c) {
                    A[r][c] -= f * A[col][c];
                }
                b[r] -= f * b[col];
            }
        }
        for (int r = 5; r >= 0; --r) {
            double s = b[r];
            for (int c = r + 1; c < 6; ++c) {
                s -= A[r][c] * x[c];
            }
            x[r] = s / A[r][r];
        }
    }

    Vec g1_single_leg_stance(const Model<double>& model, int sole_frame)
    {
        Vec q(model.nq(), 0.0);
        neutral(model, q.data());
        std::map<std::string, int> jmap;
        for (int b = 2; b < model.num_bodies(); ++b) {
            jmap[model.joint_info(b).name] = model.q_index()[b];
        }
        q[6] = 0.75;
        q[jmap["left_hip_pitch_joint"]] = -0.32;
        q[jmap["left_knee_joint"]] = 0.64;
        q[jmap["left_ankle_pitch_joint"]] = -0.32;
        q[jmap["left_hip_roll_joint"]] = -0.19;
        q[jmap["left_ankle_roll_joint"]] = 0.19;
        q[jmap["right_hip_pitch_joint"]] = -1.05;
        q[jmap["right_knee_joint"]] = 1.75;
        q[jmap["right_ankle_pitch_joint"]] = -0.45;
        q[jmap["right_hip_roll_joint"]] = -0.10;
        q[jmap["left_shoulder_pitch_joint"]] = 0.15;
        q[jmap["right_shoulder_pitch_joint"]] = 0.15;
        q[jmap["left_shoulder_roll_joint"]] = 0.48;
        q[jmap["right_shoulder_roll_joint"]] = -0.48;
        q[jmap["left_elbow_joint"]] = 0.55;
        q[jmap["right_elbow_joint"]] = 0.55;

        Workspace<double> ws(model);
        std::vector<SE3<double>> frames(model.num_frames());
        forward_frame_kinematics(
            model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        q[6] -= frames[sole_frame].translation.z;
        return q;
    }

    // Exact static-equilibrium feedforward torques tau_eq = g_j - Jc_j^T lam0 (where Jc_b^T lam0 =
    // g_b) and critically-damped PD gains scaled by constrained effective joint inertias I_c.
    struct EquilibriumGains
    {
        Vec tau_eq, kp, kd;
    };

    EquilibriumGains static_equilibrium_and_gains(
        const Model<double>& model, const Vec& q, int sole_frame)
    {
        const int nv = model.nv(), nj = nv - 6;
        Workspace<double> ws(model);
        Vec zero_v(nv, 0.0), g(nv, 0.0), J(6 * nv, 0.0);
        rnea(model, ws, q.data(), zero_v.data(), zero_v.data(), g.data());
        frame_jacobian(
            model, ws, q.data(), sole_frame, J.data(), ReferenceFrame::LocalWorldAligned);
        double A[6][6], b[6], lam0[6];
        for (int i = 0; i < 6; ++i) {
            b[i] = g[i];
            for (int j = 0; j < 6; ++j) {
                A[i][j] = J[i * 6 + j]; // J_b^T(i, j) = J(j, i) = J[i * 6 + j] (col-major)
            }
        }
        solve_6x6(A, b, lam0);
        EquilibriumGains out;
        out.tau_eq.assign(nj, 0.0);
        for (int j = 0; j < nj; ++j) {
            double jt_lam = 0.0;
            for (int r = 0; r < 6; ++r) {
                jt_lam += J[(6 + j) * 6 + r] * lam0[r];
            }
            out.tau_eq[j] = g[6 + j] - jt_lam;
        }

        // Exact M^{-1} via ABA (gravity-free) -> constrained diagonal I_c = 1 / diag(M_inv_c)[6:]
        const Model<double> model_0g = model.with_gravity(Vec3<double> { 0.0, 0.0, 0.0 });
        Vec M_inv(nv * nv, 0.0), e(nv, 0.0);
        for (int c = 0; c < nv; ++c) {
            e[c] = 1.0;
            aba(model_0g, ws, q.data(), zero_v.data(), e.data(), M_inv.data() + c * nv);
            e[c] = 0.0;
        }
        // Y = M^{-1} J^T (nv x 6), D = J Y (6 x 6)
        Vec Y(nv * 6, 0.0);
        for (int r = 0; r < 6; ++r) {
            for (int i = 0; i < nv; ++i) {
                double s = 0.0;
                for (int k = 0; k < nv; ++k) {
                    s += M_inv[k * nv + i] * J[k * 6 + r];
                }
                Y[r * nv + i] = s;
            }
        }
        double D[6][6] { };
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                double s = 0.0;
                for (int k = 0; k < nv; ++k) {
                    s += J[k * 6 + r] * Y[c * nv + k];
                }
                D[r][c] = s;
            }
        }
        out.kp.assign(nj, 0.0);
        out.kd.assign(nj, 0.0);
        for (int j = 0; j < nj; ++j) {
            const int idx = 6 + j;
            double D_copy[6][6], rhs[6], sol[6];
            for (int r = 0; r < 6; ++r) {
                rhs[r] = Y[r * nv + idx];
                for (int c = 0; c < 6; ++c) {
                    D_copy[r][c] = D[r][c];
                }
            }
            solve_6x6(D_copy, rhs, sol);
            double corr = 0.0;
            for (int r = 0; r < 6; ++r) {
                corr += Y[r * nv + idx] * sol[r];
            }
            const double minv_c_diag = std::max(M_inv[idx * nv + idx] - corr, 1e-6);
            const double ic = std::min(1.0 / minv_c_diag, 1.5);
            out.kp[j] = 100.0 * ic;
            out.kd[j] = 20.0 * ic;
            const std::string& name = model.joint_info(2 + j).name;
            if (name == "left_ankle_pitch_joint" || name == "left_ankle_roll_joint") {
                out.kp[j] = 280.0;
                out.kd[j] = 26.0;
            } else if (name == "left_hip_pitch_joint" || name == "left_hip_roll_joint") {
                out.kp[j] = 160.0;
                out.kd[j] = 14.0;
            } else if (name == "left_knee_joint") {
                out.kp[j] = 140.0;
                out.kd[j] = 11.0;
            }
        }
        return out;
    }

    struct Policy
    {
        int in_dim { 0 }, hid_dim { 0 }, out_dim { 0 };
        Vec w1, b1, w2, b2;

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
                y[o] = std::tanh(s);
            }
        }

        void backward(const double* x, const double* h, const double* y, const double* y_bar,
            double* x_bar, Vec& dw1, Vec& db1, Vec& dw2, Vec& db2) const
        {
            Vec h_bar(hid_dim, 0.0);
            for (int o = 0; o < out_dim; ++o) {
                const double s_bar = y_bar[o] * (1.0 - y[o] * y[o]);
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
        const Vec& q_stand, const EquilibriumGains& eq, const std::vector<Vec3<double>>& target_com,
        int steps, double dt, double mu, double f_scale, double w_slip, bool compute_grad)
    {
        const int nq = model.nq();
        const int nv = model.nv();
        const int nj = nv - 6;
        const int nc = contacts.force_dimension(); // 6 for 1x WRENCH contact
        const double act_scale = 0.35;

        std::vector<StepCache> tape(steps);
        Vec q = q0, v = v0, q_next(nq), v_next(nv), lam(nc);
        double com_loss = 0.0, cone_loss = 0.0, slip_rate = 0.0;

        for (int t = 0; t < steps; ++t) {
            StepCache& c = tape[t];
            c.q = q;
            c.v = v;
            Vec3<double> com;
            center_of_mass(model, ws, q.data(), &com);
            const Vec3<double> com_err = com - target_com[t];

            c.x.resize(policy.in_dim);
            for (int j = 0; j < nj; ++j) {
                c.x[j] = q[7 + j] - q_stand[7 + j];
            }
            for (int j = 0; j < nv; ++j) {
                c.x[nj + j] = 0.25 * v[j];
            }
            c.x[nj + nv + 0] = 8.0 * com_err.x;
            c.x[nj + nv + 1] = 8.0 * com_err.y;
            c.x[nj + nv + 2] = 8.0 * com_err.z;

            c.h.resize(policy.hid_dim);
            c.y.resize(policy.out_dim);
            policy.forward(c.x.data(), c.h.data(), c.y.data());

            c.tau.assign(nv, 0.0);
            for (int j = 0; j < nj; ++j) {
                const double q_target = q_stand[7 + j] + act_scale * c.y[j];
                c.tau[6 + j]
                    = eq.tau_eq[j] + eq.kp[j] * (q_target - q[7 + j]) - eq.kd[j] * v[6 + j];
            }

            constrained_step<double>(model, ws, contacts, q.data(), v.data(), c.tau.data(), dt,
                settings, q_next.data(), v_next.data(), lam.data());
            c.v_next = v_next;
            c.lam = lam;

            Vec3<double> com_next;
            center_of_mass(model, ws, q_next.data(), &com_next);
            const Vec3<double> dc = com_next - target_com[t];
            com_loss += (dc.x * dc.x + dc.y * dc.y + dc.z * dc.z) / 3.0;

            // 6-D foot wrench lambda = [mx, my, mz, fx, fy, fz] in LOCAL_WORLD_ALIGNED
            const double mx = lam[0] / (0.15 * f_scale), my = lam[1] / (0.15 * f_scale),
                         mz = lam[2] / (0.15 * f_scale);
            const double fx = lam[3] / f_scale, fy = lam[4] / f_scale, fz = lam[5] / f_scale;
            const double f_tan = std::sqrt(fx * fx + fy * fy + 1e-6);
            const double f_n = std::max(fz, 0.0);
            const double slip_ex = std::max(0.0, f_tan - 0.72 * mu * f_n);
            const double tens_ex = std::max(0.0, -fz);
            cone_loss += slip_ex * slip_ex + 2.0 * tens_ex * tens_ex
                + 0.05 * (mx * mx + my * my + mz * mz);
            if (f_tan > mu * f_n || fz < 0.0) {
                slip_rate += 1.0 / static_cast<double>(steps);
            }

            q = q_next;
            v = v_next;
        }

        RolloutStats out;
        out.loss = 500.0 * (com_loss / steps) + w_slip * (cone_loss / steps);
        out.com_rmse = std::sqrt(com_loss / steps);
        out.slip_rate = slip_rate;
        if (!compute_grad) {
            return out;
        }

        Vec dw1(policy.w1.size(), 0.0), db1(policy.b1.size(), 0.0);
        Vec dw2(policy.w2.size(), 0.0), db2(policy.b2.size(), 0.0);
        Vec q_bar_next(nv, 0.0), v_bar_next(nv, 0.0);
        Vec q_bar(nv, 0.0), v_bar(nv, 0.0), tau_bar(nv, 0.0), lam_bar(nc, 0.0), lam_tmp(nc, 0.0);
        Vec com_q_bar(nv, 0.0), x_bar(policy.in_dim, 0.0), y_bar(nj, 0.0);

        for (int t = steps - 1; t >= 0; --t) {
            const StepCache& c = tape[t];
            const Vec& q_after = (t + 1 < steps) ? tape[t + 1].q : q;

            Vec3<double> com_next;
            center_of_mass(model, ws, q_after.data(), &com_next);
            const Vec3<double> dc = com_next - target_com[t];
            const double com_scale = 500.0 * 2.0 / (3.0 * static_cast<double>(steps));
            const double com_bar_next[3] = { com_scale * dc.x, com_scale * dc.y, com_scale * dc.z };
            center_of_mass_vjp(model, ws, q_after.data(), com_bar_next, com_q_bar.data());
            for (int i = 0; i < nv; ++i) {
                q_bar_next[i] += com_q_bar[i];
            }

            // --8<-- [start:friction]
            // Exact cotangent lambda_bar for the 6-D foot wrench [mx, my, mz, fx, fy, fz]
            std::fill(lam_bar.begin(), lam_bar.end(), 0.0);
            const double s_cone = w_slip / static_cast<double>(steps);
            const double m_inv = 1.0 / (0.15 * f_scale);
            const double f_inv = 1.0 / f_scale;
            for (int i = 0; i < 3; ++i) {
                lam_bar[i] = s_cone * 0.10 * (c.lam[i] * m_inv) * m_inv;
            }
            const double fx = c.lam[3] * f_inv, fy = c.lam[4] * f_inv, fz = c.lam[5] * f_inv;
            const double f_tan = std::sqrt(fx * fx + fy * fy + 1e-6);
            const double f_n = std::max(fz, 0.0);
            const double slip_ex = f_tan - 0.72 * mu * f_n;
            if (slip_ex > 0.0) {
                const double g = s_cone * 2.0 * slip_ex * f_inv;
                lam_bar[3] += g * (fx / f_tan);
                lam_bar[4] += g * (fy / f_tan);
                if (fz > 0.0) {
                    lam_bar[5] -= g * (0.72 * mu);
                }
            }
            if (fz < 0.0) {
                lam_bar[5] += s_cone * 4.0 * fz * f_inv;
            }
            // --8<-- [end:friction]

            // --8<-- [start:vjp]
            // Matrix-free constrained-step VJP: pulls (q_bar_next, v_bar_next, lambda_bar) back
            constrained_step_vjp(model, ws, vjp, contacts, c.q.data(), c.v.data(), c.tau.data(), dt,
                c.v_next.data(), q_bar_next.data(), v_bar_next.data(), lam_bar.data(), settings,
                lam_tmp.data(), q_bar.data(), v_bar.data(), tau_bar.data());
            // --8<-- [end:vjp]

            for (int j = 0; j < nj; ++j) {
                y_bar[j] = tau_bar[6 + j] * (eq.kp[j] * act_scale);
            }
            policy.backward(
                c.x.data(), c.h.data(), c.y.data(), y_bar.data(), x_bar.data(), dw1, db1, dw2, db2);
            for (int j = 0; j < nj; ++j) {
                q_bar[6 + j] += -eq.kp[j] * tau_bar[6 + j] + x_bar[j];
                v_bar[6 + j] += -eq.kd[j] * tau_bar[6 + j];
            }
            for (int j = 0; j < nv; ++j) {
                v_bar[j] += 0.25 * x_bar[nj + j];
            }
            const double com_bar_cur[3]
                = { 8.0 * x_bar[nj + nv + 0], 8.0 * x_bar[nj + nv + 1], 8.0 * x_bar[nj + nv + 2] };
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
        const EquilibriumGains& eq, const std::vector<Vec3<double>>& target_com, int steps,
        double dt, double mu, double f_scale, double w_slip, bool compute_grad, int num_threads)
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
                    q0, v0, q_stand, eq, target_com, steps, dt, mu, f_scale, w_slip, compute_grad);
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
            "Usage: 07_vjp_contact_policy_friction [--batch 8] [--threads 0] [--steps 35] "
            "[--epochs 35] [--dt 0.005] [--mu 0.25] [--seed 0]");
        const int batch = std::max(1, args.integer("batch", 8));
        const int req_threads = args.integer("threads", 0);
        const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        const int num_threads = req_threads > 0 ? req_threads : std::min(hw, batch);
        const int steps = args.integer("steps", 35);
        const int epochs = args.integer("epochs", 35);
        const double dt = args.number("dt", 0.005);
        const double mu = args.number("mu", 0.25);
        const int seed = args.integer("seed", 0);
        args.finish();

        // --8<-- [start:setup]
        Robot robot = load_robot("g1", true);
        Model<double> model = robot.model;
        const int sole_frame
            = model.add_frame("left_sole", model.body_index("left_ankle_roll_link"),
                SE3<double>(SO3<double>(), Vec3<double> { 0.035, 0.0, -0.03 }));
        const ContactSet<double> contacts(
            model, { { sole_frame, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned } });
        ConstraintSettings<double> settings;
        settings.solver = ConstraintSolver::Direct;
        settings.Kp = 0.0;
        settings.Kd = 20.0;
        // --8<-- [end:setup]

        const int nv = model.nv();
        const int nj = nv - 6;
        const double f_scale = total_mass(model) * (-model.gravity().z);

        // Per-robot gravity domain randomization
        std::mt19937_64 dr_rng(static_cast<std::uint64_t>(seed));
        std::uniform_real_distribution<double> g_dist(-0.2, 0.2);
        std::vector<Model<double>> models;
        models.reserve(batch);
        for (int b = 0; b < batch; ++b) {
            models.push_back(model.with_gravity(
                Vec3<double> { g_dist(dr_rng), g_dist(dr_rng), -9.81 + g_dist(dr_rng) }));
        }

        const Vec q0 = g1_single_leg_stance(model, sole_frame);
        const Vec v0(nv, 0.0);
        const EquilibriumGains eq = static_equilibrium_and_gains(model, q0, sole_frame);
        Workspace<double> ws(model);
        Vec3<double> com0;
        center_of_mass(model, ws, q0.data(), &com0);

        // Lateral + vertical CoM sway target above the left stance foot
        std::vector<Vec3<double>> target_com(steps);
        for (int t = 0; t < steps; ++t) {
            const double s = static_cast<double>(t) / std::max(steps - 1, 1);
            const double wave = std::sin(3.14159265358979323846 * s);
            target_com[t] = Vec3<double> { com0.x, com0.y + 0.03 * wave, com0.z - 0.015 * wave };
        }

        std::printf(
            "07. VJP G1 single-leg balancing + friction cone (C++, B=%d, %dT, T=%d, mu=%.2f)\n",
            batch, num_threads, steps, mu);
        Report report;

        // 1. Directional BPTT gradient check (including 6-D wrench dL/dlambda!) vs FD
        {
            std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
            Policy pol(nj + nv + 3, 24, nj, rng);
            std::uniform_real_distribution<double> init_d(-0.05, 0.05);
            Vec theta(pol.num_params());
            for (double& x : theta) {
                x = init_d(rng);
            }
            pol.load(theta);

            const int fd_steps = std::min(6, steps);
            const RolloutStats st = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0,
                eq, target_com, fd_steps, dt, mu, f_scale, 1.0, true, num_threads);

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
            const double lp = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0, eq,
                target_com, fd_steps, dt, mu, f_scale, 1.0, false, num_threads)
                                  .loss;
            pol.load(tm);
            const double lm = rollout_bptt_batch(models, contacts, settings, pol, q0, v0, q0, eq,
                target_com, fd_steps, dt, mu, f_scale, 1.0, false, num_threads)
                                  .loss;
            const double fd = (lp - lm) / (2.0 * eps);
            const double rel_err = std::abs(analytic - fd) / std::max(std::abs(fd), 1e-12);
            report.check(rel_err < 1e-4,
                "BPTT gradient w/ 6-D wrench friction-cone penalty matches FD (rel err = "
                    + std::to_string(rel_err) + ")");
        }

        // 2. Train G1 balancing policy with Adam
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        Policy policy(nj + nv + 3, 24, nj, rng);
        Vec theta = policy.flatten();
        Vec m_adam(theta.size(), 0.0), v_adam(theta.size(), 0.0);
        const double lr = 2e-2, beta1 = 0.9, beta2 = 0.999, eps_a = 1e-8;

        const auto wall0 = std::chrono::steady_clock::now();
        const RolloutStats init = rollout_bptt_batch(models, contacts, settings, policy, q0, v0, q0,
            eq, target_com, steps, dt, mu, f_scale, 40.0, false, num_threads);
        std::printf("epoch  0: loss = %.5f, com_rmse = %.2f cm, slip = %.1f%%\n", init.loss,
            init.com_rmse * 100.0, init.slip_rate * 100.0);

        double final_loss = init.loss;
        double final_slip = init.slip_rate;
        for (int ep = 1; ep <= epochs; ++ep) {
            const RolloutStats st = rollout_bptt_batch(models, contacts, settings, policy, q0, v0,
                q0, eq, target_com, steps, dt, mu, f_scale, 40.0, true, num_threads);
            final_loss = st.loss;
            final_slip = st.slip_rate;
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
            "BPTT reduced G1 balance loss " + std::to_string(init.loss) + " -> "
                + std::to_string(final_loss) + " in " + std::to_string(elapsed_ms) + " ms");
        report.check(final_slip < 0.02,
            "friction-cone penalty kept foot slip near zero (" + std::to_string(final_slip * 100.0)
                + "%)");

        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
