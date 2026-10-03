// Forward-mode JVPs: one directional derivative, computed directly in O(N_b), without ever
// assembling the dense nv x nv Jacobian/mass-matrix the dense derivatives would need. A single
// random direction dx plays three different roles below -- JVPs don't care what you call the
// direction, only that it is a vector in the tangent space:
//   rnea_jvp:  dx is the acceleration tangent da
//   crba_mvp:  dx is the input vector x of y = M(q) x
//   aba_jvp:   dx is the torque tangent dtau
//   crba_jvp:  dx is the input vector x of y = M(q)^-1 x
// A floating base (go2/a1) is used on purpose: dq uses the same right, body-local tangent layout
// as v, so it has length nv even though nq != nv for the floating joint.
#include "common.hpp"

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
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

        // ---- crba_mvp: M(q) . x, with x = dx, never assembling M
        // -----------------------------
        Vec Mx(nv);
        crba_mvp(model, workspace, jvp, q.data(), dx.data(), Mx.data());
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
        report.small(norm(Mx_diff), 1e-9, "crba_mvp(q, x) = M(q) @ x  [vs. dense CRBA + matvec]");

        // ---- aba_jvp: qddot and its directional derivative along (dq, dv, dtau = dx)
        // ---------
        Vec tau_consistent(nv); // make tau physically consistent with a, like 01_basics
        rnea(model, workspace, q.data(), v.data(), a.data(), tau_consistent.data());
        Vec qddot(nv), dqddot(nv);
        aba_jvp(model, workspace, jvp, q.data(), v.data(), tau_consistent.data(), dq.data(),
            dv.data(), dx.data(), qddot.data(), dqddot.data());
        Vec qddot_diff(nv);
        for (int i = 0; i < nv; ++i) {
            qddot_diff[i] = qddot[i] - a[i]; // ABA(RNEA(a)) = a
        }
        report.small(norm(qddot_diff), 1e-8, "aba_jvp's qddot = ABA(q, v, RNEA(q, v, a)) = a");

        Vec tau_plus2(nv), tau_minus2(nv);
        for (int i = 0; i < nv; ++i) {
            tau_plus2[i] = tau_consistent[i] + h * dx[i];
            tau_minus2[i] = tau_consistent[i] - h * dx[i];
        }
        Vec qddot_plus(nv), qddot_minus(nv), dqddot_fd(nv);
        aba(model, workspace, q_plus.data(), v_plus.data(), tau_plus2.data(), qddot_plus.data());
        aba(model, workspace, q_minus.data(), v_minus.data(), tau_minus2.data(),
            qddot_minus.data());
        for (int i = 0; i < nv; ++i) {
            dqddot_fd[i] = (qddot_plus[i] - qddot_minus[i]) / (2 * h);
        }
        Vec dqddot_diff(nv);
        for (int i = 0; i < nv; ++i) {
            dqddot_diff[i] = dqddot[i] - dqddot_fd[i];
        }
        report.small(norm(dqddot_diff), 1e-4,
            "aba_jvp's dqddot along (dq, dv, dtau)  [vs. finite differences of ABA]");

        // ---- crba_jvp: M(q)^-1 . x, with x = dx, never assembling Minv
        // --------------------
        Vec Minv_x(nv);
        crba_jvp(model, workspace, jvp, q.data(), dx.data(), Minv_x.data());
        Vec Minv(nv * nv), Minv_x_dense(nv, 0.0);
        crba_derivatives(model, workspace, q.data(), Minv.data());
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
            "crba_jvp(q, x) = M(q)^-1 @ x  [vs. crba_derivatives + matvec]");

        display.show(0.0, q.data());
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
