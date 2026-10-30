// Analytical derivatives used for something, not just checked against finite differences in
// isolation. Three phases, all at the SAME found configuration:
//   1. Newton-Raphson, using rnea_derivatives' dtau_dq as the Jacobian, solves for the
//      configuration q* at which gravity exactly balances a constant commanded torque
//      (g(q*) = tau_cmd, g(q) = RNEA(q, 0, 0)) -- no simulation, no finite differences.
//   2. aba_derivatives' (ddq_dq, ddq_dv, ddq_dtau) linearize the forward dynamics about
//      (q*, 0, tau_cmd); the linear model's predicted acceleration after a small
//      (dq, dv, dtau) is checked against nonlinear ABA at two step sizes, showing the O(h^2)
//      error of dropping the linearization's own higher-order terms.
//   3. ddq_dtau (from aba_derivatives) and inverse_mass_matrix' Minv are the same quantity by two
//      different fused recursions; M Minv = I closes the loop back to CRBA's own dense M.
#include "common.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <random>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv, "Usage: 12_dynamics_derivatives [--robot panda] [--seed 1]");
        const std::string name = args.robot({ "panda" });
        const int seed = args.integer("seed", 1);
        Robot robot = load_robot(name, false);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();

        Workspace<double> workspace(model);
        DerivativeWorkspace<double> derivatives(model);
        const Vec zero(nv, 0.0);

        // ---- 1. Newton-Raphson for the gravity/torque equilibrium
        // -------------------------------
        Vec q(nq);
        neutral(model, q.data());
        q[1] = -0.5; // start away from the equilibrium
        q[3] = -2.0;
        Vec tau_cmd(nv, 0.0);
        tau_cmd[1] = 0.5; // a constant commanded shoulder torque, not just zero gravity hold

        Vec g(nv), dtau_dq(nv * nv), dtau_dv(nv * nv), residual(nv);
        int iterations = 0;
        const int max_iterations = 50;
        const double tolerance = 1e-12;
        for (; iterations < max_iterations; ++iterations) {
            rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data());
            for (int i = 0; i < nv; ++i) {
                residual[i] = tau_cmd[i] - g[i];
            }
            if (norm(residual) < tolerance) {
                break;
            }
            // dtau_dq at v = a = 0 is exactly d(g)/dq; damped Gauss-Newton normal equations
            // (same pattern as 04_inverse_kinematics) keep the step well posed even though
            // dtau_dq is not symmetric.
            rnea_derivatives(model, workspace, derivatives, q.data(), zero.data(), zero.data(),
                dtau_dq.data(), dtau_dv.data());
            // Square Gauss-Newton normal equations (J^T J + damping^2 I) delta = J^T residual,
            // J = dtau_dq: for invertible J this delta is exactly J^-1 residual, the plain
            // Newton step, computed without a general (non-SPD) linear solve.
            Vec A(nv * nv, 0.0), rhs(nv, 0.0);
            const double damping = 1e-6;
            for (int r = 0; r < nv; ++r) {
                for (int c = 0; c < nv; ++c) {
                    double sum = 0;
                    for (int k = 0; k < nv; ++k) {
                        sum += dtau_dq[k * nv + r] * dtau_dq[k * nv + c];
                    }
                    A[r * nv + c] = sum;
                }
                A[r * nv + r] += damping * damping;
                for (int k = 0; k < nv; ++k) {
                    rhs[r] += dtau_dq[k * nv + r] * residual[k];
                }
            }
            const Vec delta = solve_spd(A, rhs);
            integrate(model, q.data(), delta.data(), 1.0, q.data());
            display.show(static_cast<double>(iterations), q.data());
        }
        rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data());
        for (int i = 0; i < nv; ++i) {
            residual[i] = tau_cmd[i] - g[i];
        }
        const double equilibrium_residual = norm(residual);
        std::printf("%s: equilibrium found in %d Newton iterations, residual %.3e\n", name.c_str(),
            iterations, equilibrium_residual);

        Report report;
        report.small(equilibrium_residual, 1e-9,
            "g(q*) = tau_cmd  [Newton-Raphson on dtau_dq, quadratic convergence]");
        report.check(
            iterations < 15, "converged in fewer than 15 iterations (quadratic convergence)");

        // ---- 2. aba_derivatives: linearize the forward dynamics about (q*, 0, tau_cmd)
        // ------
        Vec ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv), a_star(nv);
        aba_derivatives(model, workspace, derivatives, q.data(), zero.data(), tau_cmd.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(), a_star.data());
        report.small(
            norm(a_star), 1e-9, "ABA(q*, 0, tau_cmd) = 0  [that is what 'equilibrium' means]");

        std::mt19937_64 rng(static_cast<unsigned>(seed));
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vec dq(nv), dv(nv), dtau(nv);
        for (int i = 0; i < nv; ++i) {
            dq[i] = uniform(rng);
            dv[i] = uniform(rng);
            dtau[i] = uniform(rng);
        }
        const auto linearized_prediction_error = [&](double h) {
            Vec predicted(nv, 0.0);
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    predicted[i] += h
                        * (ddq_dq[i * nv + j] * dq[j] + ddq_dv[i * nv + j] * dv[j]
                            + ddq_dtau[i * nv + j] * dtau[j]);
                }
            }
            Vec q_perturbed(nq), v_perturbed(nv), tau_perturbed(nv), actual(nv);
            integrate(model, q.data(), dq.data(), h, q_perturbed.data());
            for (int i = 0; i < nv; ++i) {
                v_perturbed[i] = h * dv[i];
                tau_perturbed[i] = tau_cmd[i] + h * dtau[i];
            }
            aba(model, workspace, q_perturbed.data(), v_perturbed.data(), tau_perturbed.data(),
                actual.data());
            Vec error(nv);
            for (int i = 0; i < nv; ++i) {
                error[i] = actual[i] - predicted[i];
            }
            return norm(error);
        };
        const double h = 5e-3;
        const double error_h = linearized_prediction_error(h);
        const double error_2h = linearized_prediction_error(2 * h);
        std::printf("linearized prediction error: h=%.3g -> %.3e, h=%.3g -> %.3e (ratio %.2f, "
                    "expect ~4 for a quadratic error term)\n",
            h, error_h, 2 * h, error_2h, error_2h / error_h);
        report.small(error_h, 1e-3, "linearized a prediction error at h");
        report.check(error_2h / error_h > 2.5 && error_2h / error_h < 6.0,
            "doubling the step roughly quadruples the error (O(h^2), not O(h))");

        // ---- 3. ddq_dtau and inverse_mass_matrix agree; both invert CRBA's own M
        // --------------
        Vec Minv(nv * nv), M(nv * nv);
        inverse_mass_matrix(model, workspace, q.data(), Minv.data());
        Vec Minv_difference(nv * nv);
        for (int i = 0; i < nv * nv; ++i) {
            Minv_difference[i] = ddq_dtau[i] - Minv[i];
        }
        report.small(norm(Minv_difference), 1e-9,
            "aba_derivatives' ddq_dtau = inverse_mass_matrix' Minv  [same quantity, two "
            "recursions]");

        crba(model, workspace, q.data(), M.data());
        double identity_error = 0;
        for (int i = 0; i < nv; ++i) {
            for (int j = 0; j < nv; ++j) {
                double entry = 0;
                for (int k = 0; k < nv; ++k) {
                    entry += M[i * nv + k] * Minv[k * nv + j];
                }
                identity_error = std::max(identity_error, std::abs(entry - (i == j ? 1.0 : 0.0)));
            }
        }
        report.small(identity_error, 1e-8, "M M^-1 = I  [CRBA vs inverse_mass_matrix]");

        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
