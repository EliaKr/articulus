// Reverse-mode VJPs: given a cotangent on a dynamics output, get the cotangent on every input in
// one O(N_b) pass, without ever assembling a Jacobian -- the building block of differentiable
// simulation / trajectory optimization, where a scalar loss's gradient needs to flow back through
// RNEA/ABA/the mass matrix. Each one is checked the way a machine-learning gradient check works:
// against a central finite difference of the loss itself (or, for
// mass_matvec_vjp/inverse_mass_matvec_vjp, which have no natural scalar loss, against the adjoint
// identity ybar.dy = qbar.dq + xbar.dx with a finite-differenced dy).
#include "common.hpp"

#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

#include <random>

using namespace articulus;
using namespace articulus::examples;

namespace
{
    double dot(const Vec& x, const Vec& y)
    {
        double sum = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            sum += x[i] * y[i];
        }
        return sum;
    }
} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv, "Usage: 14_cotangents_vjp [--robot panda] [--seed 1]");
        const std::string name = args.robot({ "panda" });
        const int seed = args.integer("seed", 1);
        Robot robot = load_robot(name, false); // fixed base: nq == nv, plain vector perturbations
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();

        std::mt19937_64 rng(static_cast<unsigned>(seed));
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vec q(nq), v(nv), a(nv), x(nv), y_bar(nv), z_bar(nv);
        random_configuration(model, rng, q.data());
        for (int i = 0; i < nv; ++i) {
            v[i] = uniform(rng);
            a[i] = uniform(rng);
            x[i] = uniform(rng);
            y_bar[i] = uniform(rng);
            z_bar[i] = uniform(rng);
        }
        Workspace<double> workspace(model);
        VjpWorkspace<double> vjp(model);
        Report report;
        const double h = 1e-6;

        // ---- aba_vjp: backprop a tracking loss through the forward dynamics
        // -----------------
        Vec tau(nv);
        rnea(model, workspace, q.data(), v.data(), a.data(),
            tau.data()); // a physically consistent tau
        Vec a_target(nv, 0.0); // the loss wants zero acceleration (a "come to rest" objective)
        const auto tracking_loss = [&](const Vec& qi, const Vec& vi, const Vec& taui) {
            Vec a(nv);
            aba(model, workspace, qi.data(), vi.data(), taui.data(), a.data());
            Vec error(nv);
            for (int i = 0; i < nv; ++i) {
                error[i] = a[i] - a_target[i];
            }
            return 0.5 * dot(error, error);
        };
        Vec aba_a(nv), a_bar(nv);
        aba(model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
        for (int i = 0; i < nv; ++i) {
            a_bar[i] = aba_a[i] - a_target[i]; // dL/da
        }
        Vec a_out(nv), tau_bar(nv), q_bar(nv), v_bar(nv);
        aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
            a_out.data(), tau_bar.data(), q_bar.data(), v_bar.data());

        Vec grad_tau_fd(nv), grad_v_fd(nv), grad_q_fd(nv);
        for (int i = 0; i < nv; ++i) {
            Vec tau_plus = tau, tau_minus = tau;
            tau_plus[i] += h;
            tau_minus[i] -= h;
            grad_tau_fd[i]
                = (tracking_loss(q, v, tau_plus) - tracking_loss(q, v, tau_minus)) / (2 * h);
            Vec v_plus = v, v_minus = v;
            v_plus[i] += h;
            v_minus[i] -= h;
            grad_v_fd[i]
                = (tracking_loss(q, v_plus, tau) - tracking_loss(q, v_minus, tau)) / (2 * h);
            Vec e(nv, 0.0), q_plus(nq), q_minus(nq);
            e[i] = 1.0;
            integrate(model, q.data(), e.data(), h, q_plus.data());
            integrate(model, q.data(), e.data(), -h, q_minus.data());
            grad_q_fd[i]
                = (tracking_loss(q_plus, v, tau) - tracking_loss(q_minus, v, tau)) / (2 * h);
        }
        Vec diff_tau(nv), diff_v(nv), diff_q(nv);
        for (int i = 0; i < nv; ++i) {
            diff_tau[i] = tau_bar[i] - grad_tau_fd[i];
            diff_v[i] = v_bar[i] - grad_v_fd[i];
            diff_q[i] = q_bar[i] - grad_q_fd[i];
        }
        report.small(norm(diff_tau), 1e-5,
            "aba_vjp's tau_bar = dL/dtau  [finite-difference gradient check]");
        report.small(
            norm(diff_v), 1e-5, "aba_vjp's v_bar = dL/dv  [finite-difference gradient check]");
        report.small(
            norm(diff_q), 1e-4, "aba_vjp's q_bar = dL/dq  [finite-difference gradient check]");

        // ---- rnea_vjp: backprop an effort-regularization loss through inverse dynamics
        // -----
        const auto effort_loss = [&](const Vec& qi, const Vec& vi, const Vec& ai) {
            Vec taui(nv);
            rnea(model, workspace, qi.data(), vi.data(), ai.data(), taui.data());
            return 0.5 * dot(taui, taui);
        };
        const Vec tau_bar_seed = tau; // dL/dtau = tau for L = 1/2 |tau|^2
        Vec tau_out(nv), q_bar2(nv), v_bar2(nv), a_bar2(nv);
        rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar_seed.data(),
            tau_out.data(), q_bar2.data(), v_bar2.data(), a_bar2.data());

        Vec grad_a_fd(nv), grad_v2_fd(nv), grad_q2_fd(nv);
        for (int i = 0; i < nv; ++i) {
            Vec a_plus = a, a_minus = a;
            a_plus[i] += h;
            a_minus[i] -= h;
            grad_a_fd[i] = (effort_loss(q, v, a_plus) - effort_loss(q, v, a_minus)) / (2 * h);
            Vec v_plus = v, v_minus = v;
            v_plus[i] += h;
            v_minus[i] -= h;
            grad_v2_fd[i] = (effort_loss(q, v_plus, a) - effort_loss(q, v_minus, a)) / (2 * h);
            Vec e(nv, 0.0), q_plus(nq), q_minus(nq);
            e[i] = 1.0;
            integrate(model, q.data(), e.data(), h, q_plus.data());
            integrate(model, q.data(), e.data(), -h, q_minus.data());
            grad_q2_fd[i] = (effort_loss(q_plus, v, a) - effort_loss(q_minus, v, a)) / (2 * h);
        }
        Vec diff_a2(nv), diff_v2(nv), diff_q2(nv);
        for (int i = 0; i < nv; ++i) {
            diff_a2[i] = a_bar2[i] - grad_a_fd[i];
            diff_v2[i] = v_bar2[i] - grad_v2_fd[i];
            diff_q2[i] = q_bar2[i] - grad_q2_fd[i];
        }
        report.small(
            norm(diff_a2), 1e-5, "rnea_vjp's a_bar = dL/da  [finite-difference gradient check]");
        report.small(
            norm(diff_v2), 1e-5, "rnea_vjp's v_bar = dL/dv  [finite-difference gradient check]");
        report.small(
            norm(diff_q2), 1e-4, "rnea_vjp's q_bar = dL/dq  [finite-difference gradient check]");

        // ---- mass_matvec_vjp / inverse_mass_matvec_vjp: no scalar loss to check against, so
        // verify the adjoint identity ybar.dy = qbar.dq + xbar.dx directly, with dy from a finite
        // difference.
        Vec dq(nv), dx(nv);
        for (int i = 0; i < nv; ++i) {
            dq[i] = uniform(rng);
            dx[i] = uniform(rng);
        }
        Vec q_plus(nq), q_minus(nq), x_plus(nv), x_minus(nv);
        integrate(model, q.data(), dq.data(), h, q_plus.data());
        integrate(model, q.data(), dq.data(), -h, q_minus.data());
        for (int i = 0; i < nv; ++i) {
            x_plus[i] = x[i] + h * dx[i];
            x_minus[i] = x[i] - h * dx[i];
        }

        const auto apply_mass_matrix = [&](const Vec& qi, const Vec& xi) {
            Vec Mi(nv * nv), result(nv, 0.0);
            crba(model, workspace, qi.data(), Mi.data());
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    result[i] += Mi[i * nv + j] * xi[j];
                }
            }
            return result;
        };
        Vec y(nv), q_bar3(nv), x_bar3(nv);
        mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(), y.data(),
            q_bar3.data(), x_bar3.data());
        const Vec y_plus = apply_mass_matrix(q_plus, x_plus);
        const Vec y_minus = apply_mass_matrix(q_minus, x_minus);
        Vec dy_fd(nv);
        for (int i = 0; i < nv; ++i) {
            dy_fd[i] = (y_plus[i] - y_minus[i]) / (2 * h);
        }
        const double mvp_lhs = dot(y_bar, dy_fd);
        const double mvp_rhs = dot(q_bar3, dq) + dot(x_bar3, dx);
        report.small(mvp_lhs - mvp_rhs, 1e-4,
            "mass_matvec_vjp adjoint identity: ybar.dy = qbar.dq + xbar.dx  [finite-differenced "
            "dy]");

        const auto apply_inverse_mass_matrix = [&](const Vec& qi, const Vec& xi) {
            Vec Minvi(nv * nv), result(nv, 0.0);
            inverse_mass_matrix(model, workspace, qi.data(), Minvi.data());
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    result[i] += Minvi[i * nv + j] * xi[j];
                }
            }
            return result;
        };
        Vec z(nv), q_bar4(nv), x_bar4(nv);
        inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(), z_bar.data(), z.data(),
            q_bar4.data(), x_bar4.data());
        const Vec z_plus = apply_inverse_mass_matrix(q_plus, x_plus);
        const Vec z_minus = apply_inverse_mass_matrix(q_minus, x_minus);
        Vec dz_fd(nv);
        for (int i = 0; i < nv; ++i) {
            dz_fd[i] = (z_plus[i] - z_minus[i]) / (2 * h);
        }
        const double vjp_lhs = dot(z_bar, dz_fd);
        const double vjp_rhs = dot(q_bar4, dq) + dot(x_bar4, dx);
        report.small(vjp_lhs - vjp_rhs, 1e-4,
            "inverse_mass_matvec_vjp adjoint identity: zbar.dz = qbar.dq + xbar.dx  "
            "[finite-differenced dz]");

        display.show(0.0, q.data());
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
