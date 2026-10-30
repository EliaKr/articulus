// Forward-mode JVPs: one directional derivative, computed directly in O(N_b), without ever
// assembling the dense nv x nv Jacobian/mass-matrix the dense derivatives would need. A single
// random direction dx plays three different roles below -- JVPs don't care what you call the
// direction, only that it is a vector in the tangent space:
//   rnea_jvp:  dx is the acceleration tangent da
//   mass_matvec:  dx is the input vector x of y = M(q) x
//   aba_jvp:   dx is the torque tangent dtau
//   inverse_mass_matvec:  dx is the input vector x of y = M(q)^-1 x
// A floating base (go2/a1) is used on purpose: dq uses the same right, body-local tangent layout
// as v, so it has length nv even though nq != nv for the floating joint.
#include "common.hpp"

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>

#include <random>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv, "Usage: 13_directional_derivatives_jvp [--robot go2|a1] [--seed 1]");
        const std::string name = args.robot({ "go2", "a1" });
        const int seed = args.integer("seed", 1);
        Robot robot = load_robot(name, true); // floating base: nq = nv + 1
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        std::printf("%s: nq=%d, nv=%d (floating base: nq = nv + 1)\n", name.c_str(), nq, nv);

        std::mt19937_64 rng(static_cast<unsigned>(seed));
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vec q(nq), v(nv), a(nv), dq(nv), dv(nv), dx(nv);
        random_configuration(model, rng, q.data());
        for (int i = 0; i < nv; ++i) {
            v[i] = uniform(rng);
            a[i] = uniform(rng);
            dq[i] = uniform(rng);
            dv[i] = uniform(rng);
            dx[i] = uniform(rng);
        }

        Workspace<double> workspace(model);
        JvpWorkspace<double> jvp(model);
        Report report;
        const double h = 1e-6;

        // ---- rnea_jvp: tau and its directional derivative along (dq, dv, da = dx)
        // -------------
        Vec tau(nv), dtau(nv);
        rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(), dv.data(),
            dx.data(), tau.data(), dtau.data());
        Vec tau_reference(nv);
        rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
        Vec tau_diff(nv);
        for (int i = 0; i < nv; ++i) {
            tau_diff[i] = tau[i] - tau_reference[i];
        }
        report.small(norm(tau_diff), 1e-12, "rnea_jvp's tau = RNEA(q, v, a)");

        Vec q_plus(nq), q_minus(nq), v_plus(nv), v_minus(nv), a_plus(nv), a_minus(nv);
        integrate(model, q.data(), dq.data(), h, q_plus.data());
        integrate(model, q.data(), dq.data(), -h, q_minus.data());
        for (int i = 0; i < nv; ++i) {
            v_plus[i] = v[i] + h * dv[i];
            v_minus[i] = v[i] - h * dv[i];
            a_plus[i] = a[i] + h * dx[i];
            a_minus[i] = a[i] - h * dx[i];
        }
        Vec tau_plus(nv), tau_minus(nv), dtau_fd(nv);
        rnea(model, workspace, q_plus.data(), v_plus.data(), a_plus.data(), tau_plus.data());
        rnea(model, workspace, q_minus.data(), v_minus.data(), a_minus.data(), tau_minus.data());
        for (int i = 0; i < nv; ++i) {
            dtau_fd[i] = (tau_plus[i] - tau_minus[i]) / (2 * h);
        }
        Vec dtau_diff(nv);
        for (int i = 0; i < nv; ++i) {
            dtau_diff[i] = dtau[i] - dtau_fd[i];
        }
        report.small(norm(dtau_diff), 1e-5,
            "rnea_jvp's dtau along (dq, dv, da)  [vs. finite differences of RNEA]");

        // ---- mass_matvec: M(q) . x, with x = dx, never assembling M
        // -----------------------------
        Vec Mx(nv);
        mass_matvec(model, workspace, jvp, q.data(), dx.data(), Mx.data());
        Vec M(nv * nv), Mx_dense(nv, 0.0);
        crba(model, workspace, q.data(), M.data());
        for (int i = 0; i < nv; ++i) {
            for (int j = 0; j < nv; ++j) {
                Mx_dense[i] += M[i * nv + j] * dx[j];
            }
        }
        Vec Mx_diff(nv);
        for (int i = 0; i < nv; ++i) {
            Mx_diff[i] = Mx[i] - Mx_dense[i];
        }
        report.small(
            norm(Mx_diff), 1e-9, "mass_matvec(q, x) = M(q) @ x  [vs. dense CRBA + matvec]");

        // ---- aba_jvp: a and its directional derivative along (dq, dv, dtau = dx)
        // ---------
        Vec tau_consistent(nv); // make tau physically consistent with a, like 01_basics
        rnea(model, workspace, q.data(), v.data(), a.data(), tau_consistent.data());
        Vec aba_a(nv), da(nv);
        aba_jvp(model, workspace, jvp, q.data(), v.data(), tau_consistent.data(), dq.data(),
            dv.data(), dx.data(), aba_a.data(), da.data());
        Vec a_diff(nv);
        for (int i = 0; i < nv; ++i) {
            a_diff[i] = aba_a[i] - a[i]; // ABA(RNEA(a)) = a
        }
        report.small(norm(a_diff), 1e-8, "aba_jvp's a = ABA(q, v, RNEA(q, v, a)) = a");

        Vec tau_plus2(nv), tau_minus2(nv);
        for (int i = 0; i < nv; ++i) {
            tau_plus2[i] = tau_consistent[i] + h * dx[i];
            tau_minus2[i] = tau_consistent[i] - h * dx[i];
        }
        Vec aba_a_plus(nv), aba_a_minus(nv), da_fd(nv);
        aba(model, workspace, q_plus.data(), v_plus.data(), tau_plus2.data(), aba_a_plus.data());
        aba(model, workspace, q_minus.data(), v_minus.data(), tau_minus2.data(),
            aba_a_minus.data());
        for (int i = 0; i < nv; ++i) {
            da_fd[i] = (aba_a_plus[i] - aba_a_minus[i]) / (2 * h);
        }
        Vec da_diff(nv);
        for (int i = 0; i < nv; ++i) {
            da_diff[i] = da[i] - da_fd[i];
        }
        report.small(norm(da_diff), 1e-4,
            "aba_jvp's da along (dq, dv, dtau)  [vs. finite differences of ABA]");

        // ---- inverse_mass_matvec: M(q)^-1 . x, with x = dx, never assembling Minv
        // --------------------
        Vec Minv_x(nv);
        inverse_mass_matvec(model, workspace, jvp, q.data(), dx.data(), Minv_x.data());
        Vec Minv(nv * nv), Minv_x_dense(nv, 0.0);
        inverse_mass_matrix(model, workspace, q.data(), Minv.data());
        for (int i = 0; i < nv; ++i) {
            for (int j = 0; j < nv; ++j) {
                Minv_x_dense[i] += Minv[i * nv + j] * dx[j];
            }
        }
        Vec Minv_x_diff(nv);
        for (int i = 0; i < nv; ++i) {
            Minv_x_diff[i] = Minv_x[i] - Minv_x_dense[i];
        }
        report.small(norm(Minv_x_diff), 1e-8,
            "inverse_mass_matvec(q, x) = M(q)^-1 @ x  [vs. inverse_mass_matrix + matvec]");

        display.show(0.0, q.data());
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
