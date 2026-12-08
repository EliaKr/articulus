// 05. Direct shooting trajectory optimization with dense `step_derivatives`.
//
// Optimizes a T-step torque trajectory on a fixed-base Panda arm to drive the end effector
// (`panda_ee`) to a target 3-D position with near-zero terminal velocity and low control effort.
// At each iteration, `step_derivatives` computes the exact per-step Jacobians
// (dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau) and propagates
// reverse-mode adjoints along the trajectory for damped gradient / L-BFGS-like updates.
#include "common.hpp"

#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>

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

    struct StepJac
    {
        Vec dq_dq, dq_dv, dq_dtau;
        Vec dv_dq, dv_dv, dv_dtau;
    };

    struct EvalResult
    {
        double cost { 0.0 };
        double ee_err { 0.0 };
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
        const Vec3<double>& p_target, const Vec& U, int steps, double dt, double w_u, double w_v,
        bool with_grad)
    {
        const int nq = model.nq(), nv = model.nv();
        std::vector<StepJac> jacs(with_grad ? steps : 0);
        EvalResult out;
        out.q_traj.reserve(steps + 1);
        out.q_traj.push_back(q0);

        Vec q = q0, v = v0, q_next(nq), v_next(nv);
        double u_cost = 0.0;

        for (int t = 0; t < steps; ++t) {
            const double* tau = U.data() + t * nv;
            for (int j = 0; j < nv; ++j) {
                u_cost += 0.5 * w_u * tau[j] * tau[j];
            }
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
            q.swap(q_next);
            v.swap(v_next);
            out.q_traj.push_back(q);
        }

        // Terminal cost: 0.5 * 50 * ||p_ee(q_T) - p_target||^2 + 0.5 * w_v * ||v_T||^2
        std::vector<SE3<double>> frames(model.num_frames());
        forward_frame_kinematics(
            model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        const Vec3<double> dp = frames[ee_frame].translation - p_target;
        const double w_p = 200.0;
        double v2 = 0.0;
        for (double vi : v) {
            v2 += vi * vi;
        }
        out.ee_err = dp.norm();
        out.v_norm = std::sqrt(v2);
        out.cost = u_cost + 0.5 * w_p * dp.squared_norm() + 0.5 * w_v * v2;

        if (!with_grad) {
            return out;
        }

        // Terminal cotangent via frame_jacobian (LOCAL_WORLD_ALIGNED linear rows 3..5)
        Vec J_ee(6 * nv, 0.0);
        frame_jacobian(
            model, ws, q.data(), ee_frame, J_ee.data(), ReferenceFrame::LocalWorldAligned);
        Vec q_bar(nv, 0.0), v_bar(nv, 0.0);
        for (int j = 0; j < nv; ++j) {
            q_bar[j]
                = w_p * (J_ee[j * 6 + 3] * dp.x + J_ee[j * 6 + 4] * dp.y + J_ee[j * 6 + 5] * dp.z);
            v_bar[j] = w_v * v[j];
        }

        out.grad.assign(steps * nv, 0.0);
        for (int t = steps - 1; t >= 0; --t) {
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
        return out;
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 05_trajectory_optimization [--steps 25] [--iters 80] [--dt 0.02] [--viewer]");
        const int steps = args.integer("steps", 25);
        const int iters = args.integer("iters", 100);
        const double dt = args.number("dt", 0.02);
        Robot robot = load_robot("panda", false);
        Display display(robot, args);
        args.finish();

        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        const int ee = model.frame_index("panda_ee");

        Workspace<double> ws(model);
        DerivativeWorkspace<double> dws(model);

        Vec q0(nq, 0.0), v0(nv, 0.0);
        neutral(model, q0.data());
        q0[1] = -0.3;
        q0[3] = -1.8;
        q0[5] = 1.5;

        // Target end-effector position shifted by (+0.15, +0.18, -0.08) m from start
        std::vector<SE3<double>> frames(model.num_frames());
        forward_frame_kinematics(
            model, ws, q0.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        const Vec3<double> p_target = frames[ee].translation + Vec3<double> { 0.10, 0.12, -0.05 };

        // Warm-start torques with initial gravity compensation
        Vec g0(nv, 0.0);
        rnea(model, ws, q0.data(), v0.data(), v0.data(), g0.data());
        Vec U(steps * nv, 0.0);
        for (int t = 0; t < steps; ++t) {
            std::copy(g0.begin(), g0.end(), U.begin() + t * nv);
        }

        const double w_u = 1e-4;
        const double w_v = 0.2;

        std::printf(
            "05. Trajectory optimization with step_derivatives (C++, panda, T=%d)\n", steps);
        Report report;

        // 1. Verify dense-derivative adjoint gradient against finite difference
        const EvalResult ev0
            = eval_shooting(model, ws, dws, ee, q0, v0, p_target, U, steps, dt, w_u, w_v, true);
        double max_rel = 0.0;
        const double eps = 1e-6;
        for (int idx : { 0, 3, (steps / 2) * nv + 1, (steps - 1) * nv + 2 }) {
            Vec Up = U, Um = U;
            Up[idx] += eps;
            Um[idx] -= eps;
            const double cp = eval_shooting(
                model, ws, dws, ee, q0, v0, p_target, Up, steps, dt, w_u, w_v, false)
                                  .cost;
            const double cm = eval_shooting(
                model, ws, dws, ee, q0, v0, p_target, Um, steps, dt, w_u, w_v, false)
                                  .cost;
            const double fd = (cp - cm) / (2.0 * eps);
            max_rel
                = std::max(max_rel, std::abs(ev0.grad[idx] - fd) / std::max(std::abs(fd), 1e-12));
        }
        report.check(max_rel < 1e-4,
            "step_derivatives adjoint gradient matches FD (max rel err = " + std::to_string(max_rel)
                + ")");

        // 2. Optimize torque sequence with Adam
        const auto wall0 = std::chrono::steady_clock::now();
        Vec m_adam(U.size(), 0.0), v_adam(U.size(), 0.0);
        const double lr = 1.5, beta1 = 0.9, beta2 = 0.999, eps_a = 1e-8;
        std::printf("iter  0: cost = %.5f, ee_err = %.2f cm, ||v_T|| = %.3f\n", ev0.cost,
            ev0.ee_err * 100.0, ev0.v_norm);

        EvalResult last = ev0;
        for (int it = 1; it <= iters; ++it) {
            last
                = eval_shooting(model, ws, dws, ee, q0, v0, p_target, U, steps, dt, w_u, w_v, true);
            const double bc1 = 1.0 - std::pow(beta1, it);
            const double bc2 = 1.0 - std::pow(beta2, it);
            for (std::size_t i = 0; i < U.size(); ++i) {
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * last.grad[i];
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * last.grad[i] * last.grad[i];
                U[i] -= lr * (m_adam[i] / bc1) / (std::sqrt(v_adam[i] / bc2) + eps_a);
            }
            if (it == iters / 2 || it == iters) {
                std::printf("iter %2d: cost = %.5f, ee_err = %.2f cm, ||v_T|| = %.3f\n", it,
                    last.cost, last.ee_err * 100.0, last.v_norm);
            }
        }
        const double elapsed_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();

        for (int t = 0; t <= steps; ++t) {
            display.show(t * dt, last.q_traj[t].data());
        }

        report.small(last.ee_err, 1e-2, "terminal end-effector position error [m]");
        report.check(last.cost < 0.25 * ev0.cost,
            "reduced trajectory cost " + std::to_string(ev0.cost) + " -> "
                + std::to_string(last.cost) + " in " + std::to_string(elapsed_ms) + " ms");
        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
