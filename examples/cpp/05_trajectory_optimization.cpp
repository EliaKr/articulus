// 05. Direct shooting trajectory optimization with dense `step_derivatives`.
//
// Optimizes a T-step torque trajectory on a fixed-base Panda arm to track a smooth 3-D sinusoidal
// end-effector path (`panda_ee`) while closing the gripper from 0.04 m to 0.005 m. At each
// iteration, `step_derivatives` computes the exact per-step Jacobians
// (dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau) and propagates
// reverse-mode adjoints along the trajectory for Adam updates.
#include "common.hpp"

#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace articulus;
using namespace articulus::examples;

namespace
{

    constexpr double kPi = 3.14159265358979323846;

    struct StepJac
    {
        Vec dq_dq, dq_dv, dq_dtau;
        Vec dv_dq, dv_dv, dv_dtau;
    };

    struct EvalResult
    {
        double cost { 0.0 };
        double mean_ee_err { 0.0 };
        double max_ee_err { 0.0 };
        double v_norm { 0.0 };
        Vec grad;
        std::vector<Vec> q_traj;
    };

    // y += A^T x, where A is row-major (n x n)
    void add_matT_vec(const Vec& A, const Vec& x, int n, Vec& y)
    {
        for (int i = 0; i < n; ++i) {
            const double xi = x[i];
            const double* row = A.data() + i * n;
            for (int j = 0; j < n; ++j) {
                y[j] += row[j] * xi;
            }
        }
    }

    EvalResult eval_shooting(const Model<double>& model, Workspace<double>& ws,
        DerivativeWorkspace<double>& dws, int ee_frame, const Vec& q0, const Vec& v0,
        const std::vector<Vec3<double>>& p_traj, const Vec& grip_traj, const Vec& U, int steps,
        double dt, double w_u, double w_v, bool with_grad)
    {
        const int nq = model.nq(), nv = model.nv();
        const double w_p = 1000.0 / static_cast<double>(steps);
        const double w_g = 1200.0 / static_cast<double>(steps);
        std::vector<StepJac> jacs(with_grad ? steps : 0);
        EvalResult out;
        out.q_traj.reserve(steps + 1);
        out.q_traj.push_back(q0);

        Vec q = q0, v = v0, q_next(nq), v_next(nv);
        std::vector<SE3<double>> frames(model.num_frames());
        std::vector<Vec3<double>> dp_list(steps);
        double u_cost = 0.0, track_cost = 0.0, err_sum = 0.0;

        for (int t = 0; t < steps; ++t) {
            const double* tau = U.data() + t * nv;
            for (int j = 0; j < nv; ++j) {
                u_cost += 0.5 * w_u * tau[j] * tau[j];
            }
            // --8<-- [start:forward]
            if (!with_grad) {
                step(model, ws, q.data(), v.data(), tau, dt, q_next.data(), v_next.data());
            } else {
                StepJac& J = jacs[t];
                J.dq_dq.resize(nv * nv);
                J.dq_dv.resize(nv * nv);
                J.dq_dtau.resize(nv * nv);
                J.dv_dq.resize(nv * nv);
                J.dv_dv.resize(nv * nv);
                J.dv_dtau.resize(nv * nv);
                step_derivatives(model, ws, dws, q.data(), v.data(), tau, dt, q_next.data(),
                    v_next.data(), J.dq_dq.data(), J.dq_dv.data(), J.dq_dtau.data(), J.dv_dq.data(),
                    J.dv_dv.data(), J.dv_dtau.data());
            }
            // --8<-- [end:forward]
            q.swap(q_next);
            v.swap(v_next);
            out.q_traj.push_back(q);

            forward_frame_kinematics(
                model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
            dp_list[t] = frames[ee_frame].translation - p_traj[t];
            const double err = dp_list[t].norm();
            err_sum += err;
            out.max_ee_err = std::max(out.max_ee_err, err);
            const double dg = q[7] - grip_traj[t];
            track_cost += 0.5 * w_p * dp_list[t].squared_norm() + 0.5 * w_g * dg * dg;
        }

        double v2 = 0.0;
        for (double vi : v) {
            v2 += vi * vi;
        }
        out.mean_ee_err = err_sum / static_cast<double>(steps);
        out.v_norm = std::sqrt(v2);
        out.cost = u_cost + track_cost + 0.5 * w_v * v2;

        if (!with_grad) {
            return out;
        }

        // --8<-- [start:backward]
        Vec J_ee(6 * nv, 0.0);
        Vec q_bar(nv, 0.0), v_bar(nv, 0.0);
        for (int j = 0; j < nv; ++j) {
            v_bar[j] = w_v * v[j];
        }

        out.grad.assign(steps * nv, 0.0);
        for (int t = steps - 1; t >= 0; --t) {
            const Vec& qt = out.q_traj[t + 1];
            frame_jacobian(
                model, ws, qt.data(), ee_frame, J_ee.data(), ReferenceFrame::LocalWorldAligned);
            const Vec3<double>& dp = dp_list[t];
            for (int j = 0; j < nv; ++j) {
                q_bar[j] += w_p
                    * (J_ee[j * 6 + 3] * dp.x + J_ee[j * 6 + 4] * dp.y + J_ee[j * 6 + 5] * dp.z);
            }
            q_bar[7] += w_g * (qt[7] - grip_traj[t]);

            const StepJac& J = jacs[t];
            const double* tau = U.data() + t * nv;
            Vec tau_bar(nv, 0.0);
            add_matT_vec(J.dq_dtau, q_bar, nv, tau_bar);
            add_matT_vec(J.dv_dtau, v_bar, nv, tau_bar);
            for (int j = 0; j < nv; ++j) {
                out.grad[t * nv + j] = w_u * tau[j] + tau_bar[j];
            }
            Vec next_q_bar(nv, 0.0), next_v_bar(nv, 0.0);
            add_matT_vec(J.dq_dq, q_bar, nv, next_q_bar);
            add_matT_vec(J.dv_dq, v_bar, nv, next_q_bar);
            add_matT_vec(J.dq_dv, q_bar, nv, next_v_bar);
            add_matT_vec(J.dv_dv, v_bar, nv, next_v_bar);
            q_bar.swap(next_q_bar);
            v_bar.swap(next_v_bar);
        }
        // --8<-- [end:backward]
        return out;
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 05_trajectory_optimization [--steps 50] [--iters 250] [--dt 0.025] [--viewer]");
        const int steps = args.integer("steps", 50);
        const int iters = args.integer("iters", 250);
        const double dt = args.number("dt", 0.025);
        Robot robot = load_robot("panda", false);
        Display display(robot, args);
        args.finish();

        const Model<double> model
            = robot.model.with_damping({ 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.5 });
        const int nq = model.nq(), nv = model.nv();
        const int ee = model.frame_index("panda_ee");

        Workspace<double> ws(model);
        DerivativeWorkspace<double> dws(model);

        Vec q0(nq, 0.0), v0(nv, 0.0);
        neutral(model, q0.data());
        q0[1] = -0.3;
        q0[3] = -1.8;
        q0[5] = 1.5;
        q0[7] = 0.04; // start with gripper open

        // Smooth zero-initial-velocity 3-D sinusoidal EE reference + gripper open -> close
        std::vector<SE3<double>> frames(model.num_frames());
        forward_frame_kinematics(
            model, ws, q0.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        const Vec3<double> p0 = frames[ee].translation;
        std::vector<Vec3<double>> p_traj(steps);
        Vec grip_traj(steps);
        for (int t = 0; t < steps; ++t) {
            const double s
                = steps > 1 ? static_cast<double>(t) / static_cast<double>(steps - 1) : 1.0;
            const double env = std::sin(kPi * s);
            p_traj[t] = p0
                + Vec3<double> { 0.08 * env * env, 0.18 * std::sin(2.0 * kPi * s) * env,
                      0.11 * env * env };
            grip_traj[t] = 0.04 - 0.035 * s;
        }

        // Warm-start torques with initial gravity compensation
        Vec g0(nv, 0.0);
        rnea(model, ws, q0.data(), v0.data(), v0.data(), g0.data());
        Vec U(steps * nv, 0.0);
        for (int t = 0; t < steps; ++t) {
            std::copy(g0.begin(), g0.end(), U.begin() + t * nv);
        }

        const double w_u = 1e-5;
        const double w_v = 0.02;

        std::printf(
            "05. Trajectory optimization with step_derivatives (C++, panda, T=%d)\n", steps);
        Report report;

        // 1. Verify dense-derivative adjoint gradient against finite difference
        const EvalResult ev0 = eval_shooting(
            model, ws, dws, ee, q0, v0, p_traj, grip_traj, U, steps, dt, w_u, w_v, true);
        double max_rel = 0.0;
        const double eps = 1e-6;
        for (int idx : { 0, 3, (steps / 2) * nv + 1, (steps - 1) * nv + 2 }) {
            Vec Up = U, Um = U;
            Up[idx] += eps;
            Um[idx] -= eps;
            const double cp = eval_shooting(
                model, ws, dws, ee, q0, v0, p_traj, grip_traj, Up, steps, dt, w_u, w_v, false)
                                  .cost;
            const double cm = eval_shooting(
                model, ws, dws, ee, q0, v0, p_traj, grip_traj, Um, steps, dt, w_u, w_v, false)
                                  .cost;
            const double fd = (cp - cm) / (2.0 * eps);
            max_rel
                = std::max(max_rel, std::abs(ev0.grad[idx] - fd) / std::max(std::abs(fd), 1e-12));
        }
        report.check(max_rel < 1e-4,
            "step_derivatives adjoint gradient matches FD (max rel err = " + std::to_string(max_rel)
                + ")");

        // 2. Optimize torque sequence with Adam + cosine learning-rate schedule
        const auto wall0 = std::chrono::steady_clock::now();
        Vec m_adam(U.size(), 0.0), v_adam(U.size(), 0.0);
        const double beta1 = 0.9, beta2 = 0.999, eps_a = 1e-8;
        std::printf("iter   0: cost = %.5f, mean_ee_err = %.2f cm, max_ee_err = %.2f cm\n",
            ev0.cost, ev0.mean_ee_err * 100.0, ev0.max_ee_err * 100.0);

        EvalResult last = ev0;
        for (int it = 1; it <= iters; ++it) {
            last = eval_shooting(
                model, ws, dws, ee, q0, v0, p_traj, grip_traj, U, steps, dt, w_u, w_v, true);
            const double bc1 = 1.0 - std::pow(beta1, it);
            const double bc2 = 1.0 - std::pow(beta2, it);
            const double cos_s = 0.5 * (1.0 + std::cos(kPi * static_cast<double>(it) / iters));
            const double lr_arm = 0.04 + 0.65 * cos_s;
            const double lr_grip = 0.002 + 0.015 * cos_s;
            for (std::size_t i = 0; i < U.size(); ++i) {
                const double gi = std::clamp(last.grad[i], -200.0, 200.0);
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * gi;
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * gi * gi;
                const double lr = (static_cast<int>(i) % nv == 7) ? lr_grip : lr_arm;
                U[i] -= lr * (m_adam[i] / bc1) / (std::sqrt(v_adam[i] / bc2) + eps_a);
            }
            if (it == iters / 2 || it == iters) {
                std::printf("iter %3d: cost = %.5f, mean_ee_err = %.2f cm, max_ee_err = %.2f cm\n",
                    it, last.cost, last.mean_ee_err * 100.0, last.max_ee_err * 100.0);
            }
        }
        const double elapsed_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();

        for (int t = 0; t <= steps; ++t) {
            Vec q_vis = last.q_traj[t];
            for (int i = 0; i < nq; ++i) {
                q_vis[i]
                    = std::clamp(q_vis[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
            }
            display.show(t * dt, q_vis.data());
        }

        report.small(last.mean_ee_err, 1.5e-2, "mean sinusoidal end-effector tracking error [m]");
        report.check(last.cost < 0.05 * ev0.cost,
            "reduced trajectory cost " + std::to_string(ev0.cost) + " -> "
                + std::to_string(last.cost) + " in " + std::to_string(elapsed_ms) + " ms");
        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
