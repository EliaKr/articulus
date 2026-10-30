// Basic operations: load a robot, then compute kinematics, Jacobians, center of mass and dynamics,
// and check the results against each other (no reference library needed: the identities that must
// hold are the tests).
#include "common.hpp"

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <random>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 01_basics [--robot go2|a1|g1|talos|panda] [--frame NAME] [--seed N]");
        const std::string name = args.robot({ "go2", "a1", "g1", "talos", "panda" });
        const int seed = args.integer("seed", 1);
        const std::string frame_name = args.text("frame", default_frame(name));
        args.finish();

        // Floating base: 7 configuration coordinates (quaternion w,x,y,z + position) and 6 velocity
        // ones.
        Robot robot = load_robot(name, true);
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        std::printf("%s: %d bodies, %d frames, nq=%d, nv=%d, total mass %.3f kg\n", name.c_str(),
            model.num_bodies(), model.num_frames(), nq, nv, total_mass(model));

        std::mt19937_64 rng(static_cast<unsigned>(seed));
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vec q(nq), v(nv), a(nv), tau(nv);
        random_configuration(model, rng, q.data());
        for (int i = 0; i < nv; ++i) {
            v[i] = uniform(rng);
            a[i] = uniform(rng);
        }

        Workspace<double> workspace(model);
        Report report;

        // ---- kinematics
        // -----------------------------------------------------------------------------
        const int frame = model.frame_index(frame_name);
        std::vector<SE3<double>> body_poses(model.num_bodies()), frame_poses(model.num_frames());
        forward_frame_kinematics(model, workspace, q.data(), body_poses.data(), frame_poses.data());
        const Vec3<double> p = frame_poses[frame].translation;
        std::printf("frame '%s' is at (%.3f, %.3f, %.3f) in the world\n",
            model.frame_name(frame).c_str(), p.x, p.y, p.z);

        // ---- dynamics: the three algorithms must agree
        // -----------------------------------------------
        Vec M(nv * nv), Minv(nv * nv), bias(nv), rebuilt(nv), a_forward(nv);
        crba(model, workspace, q.data(), M.data());
        inverse_mass_matrix(model, workspace, q.data(), Minv.data());
        rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        const Vec zero(nv, 0.0);
        rnea(model, workspace, q.data(), v.data(), zero.data(), bias.data()); // gravity + Coriolis
        for (int i = 0; i < nv; ++i) {
            double Ma = 0;
            for (int j = 0; j < nv; ++j) {
                Ma += M[i * nv + j] * a[j];
            }
            rebuilt[i] = Ma + bias[i];
        }
        Vec difference_vec(nv);
        for (int i = 0; i < nv; ++i) {
            difference_vec[i] = tau[i] - rebuilt[i];
        }
        report.small(norm(difference_vec), 1e-9, "RNEA(a) = M a + RNEA(0)  [CRBA vs RNEA]");

        aba(model, workspace, q.data(), v.data(), tau.data(), a_forward.data());
        for (int i = 0; i < nv; ++i) {
            difference_vec[i] = a_forward[i] - a[i];
        }
        report.small(
            norm(difference_vec), 1e-8, "ABA(RNEA(a)) = a       [forward vs inverse dynamics]");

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
        report.small(identity_error, 1e-8, "M M^-1 = I");

        // ---- Jacobians against finite differences of the kinematics
        // --------------------------------- Column-major (6 x nv): rows 0-2 angular, rows 3-5
        // linear; LOCAL_WORLD_ALIGNED = world axes at the frame origin, so J v is the world-frame
        // velocity of the frame origin.
        Vec J(6 * nv), Jdot(6 * nv);
        frame_jacobian(
            model, workspace, q.data(), frame, J.data(), ReferenceFrame::LocalWorldAligned);
        Vec3<double> linear { 0, 0, 0 };
        for (int k = 0; k < nv; ++k) {
            linear += Vec3<double> { J[6 * k + 3], J[6 * k + 4], J[6 * k + 5] } * v[k];
        }
        const double h = 1e-6;
        Vec q_plus(nq), q_minus(nq);
        integrate(model, q.data(), v.data(), h, q_plus.data());
        integrate(model, q.data(), v.data(), -h, q_minus.data());
        Workspace<double> other(model);
        SE3<double>* const no_bodies = nullptr; // only the frames are wanted
        std::vector<SE3<double>> fp(model.num_frames()), fm(model.num_frames());
        forward_frame_kinematics(model, other, q_plus.data(), no_bodies, fp.data());
        forward_frame_kinematics(model, other, q_minus.data(), no_bodies, fm.data());
        const Vec3<double> numeric = (fp[frame].translation - fm[frame].translation) / (2 * h);
        report.small(
            (linear - numeric).norm(), 1e-6, "J v = d(frame position)/dt  [finite differences]");

        // The Jacobian time derivative gives the frame acceleration: J a + Jdot v.
        frame_jacobian_time_derivative(model, workspace, q.data(), v.data(), frame, Jdot.data(),
            ReferenceFrame::LocalWorldAligned);
        Vec3<double> jdot_v { 0, 0, 0 };
        for (int k = 0; k < nv; ++k) {
            jdot_v += Vec3<double> { Jdot[6 * k + 3], Jdot[6 * k + 4], Jdot[6 * k + 5] } * v[k];
        }
        Vec J_plus(6 * nv), J_minus(6 * nv);
        frame_jacobian(
            model, other, q_plus.data(), frame, J_plus.data(), ReferenceFrame::LocalWorldAligned);
        frame_jacobian(
            model, other, q_minus.data(), frame, J_minus.data(), ReferenceFrame::LocalWorldAligned);
        Vec3<double> numeric_jdot_v { 0, 0, 0 };
        for (int k = 0; k < nv; ++k) {
            numeric_jdot_v += Vec3<double> { J_plus[6 * k + 3] - J_minus[6 * k + 3],
                J_plus[6 * k + 4] - J_minus[6 * k + 4], J_plus[6 * k + 5] - J_minus[6 * k + 5] }
                * (v[k] / (2 * h));
        }
        report.small(
            (jdot_v - numeric_jdot_v).norm(), 1e-5, "Jdot v = dJ/dt v  [finite differences]");

        // ---- center of mass
        // ----------------------------------------------------------------------------
        Vec3<double> com, vcom, acom;
        center_of_mass(model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
        Vec Jcom(3 * nv);
        center_of_mass_jacobian(model, workspace, q.data(), Jcom.data());
        Vec3<double> jcom_v { 0, 0, 0 };
        for (int k = 0; k < nv; ++k) {
            jcom_v += Vec3<double> { Jcom[3 * k], Jcom[3 * k + 1], Jcom[3 * k + 2] } * v[k];
        }
        std::printf("center of mass (%.3f, %.3f, %.3f), velocity (%.3f, %.3f, %.3f)\n", com.x,
            com.y, com.z, vcom.x, vcom.y, vcom.z);
        report.small((jcom_v - vcom).norm(), 1e-9, "Jcom v = COM velocity");

        // ---- analytical derivatives against finite differences
        // ------------------------------------------
        DerivativeWorkspace<double> derivatives(model);
        Vec dtau_dq(nv * nv), dtau_dv(nv * nv);
        rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
            dtau_dq.data(), dtau_dv.data());
        double worst = 0;
        for (int j = 0; j < nv; ++j) { // one velocity direction at a time
            Vec dv(nv, 0.0), vp = v, vm = v, tp(nv), tm(nv);
            vp[j] += h;
            vm[j] -= h;
            rnea(model, workspace, q.data(), vp.data(), a.data(), tp.data());
            rnea(model, workspace, q.data(), vm.data(), a.data(), tm.data());
            for (int i = 0; i < nv; ++i) {
                worst = std::max(worst, std::abs(dtau_dv[i * nv + j] - (tp[i] - tm[i]) / (2 * h)));
            }
        }
        report.small(worst, 1e-5, "d tau / d v  [analytical vs finite differences]");

        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
