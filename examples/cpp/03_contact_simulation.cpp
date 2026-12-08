// 03. Floating-base quadruped simulation with rigid point contacts (`constrained_step`).
//
// Simulates a floating-base Go2 standing and crouching on four rigid point contacts
// (LOCAL_WORLD_ALIGNED) using Articulus's constrained dynamics solver (`Direct` or `Recursive`)
// with Baumgarte stabilization, under a lateral base push. Verifies foot-drift bounds, static
// weight support (sum(lambda_z) ~ mg), and posture stability. Add `--viewer` to watch in a browser.
#include "common.hpp"

#include <articulus/algorithm/step.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 03_contact_simulation [--robot go2|a1] [--solver direct|recursive] "
            "[--seconds 2.0] [--dt 0.002] [--viewer]");
        const std::string name = args.robot({ "go2", "a1" });
        const std::string solver_name = args.text("solver", "direct");
        const double seconds = args.number("seconds", 2.0);
        const double dt = args.number("dt", 0.002);
        Robot robot = load_robot(name, true);
        Display display(robot, args);
        args.finish();

        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv(), nj = nv - 6;
        const double weight = total_mass(model) * (-model.gravity().z);

        // Standing configuration with flexed legs
        Vec q(nq, 0.0);
        neutral(model, q.data());
        for (const char* leg : { "FL", "FR", "RL", "RR" }) {
            q[coordinate_of(model, std::string(leg) + "_thigh")] = 0.75;
            q[coordinate_of(model, std::string(leg) + "_calf")] = -1.50;
        }
        Workspace<double> ws(model);
        std::vector<SE3<double>> frames(model.num_frames());
        std::vector<int> foot_frames;
        std::vector<Contact> foot_contacts;
        for (const char* leg : { "FL", "FR", "RL", "RR" }) {
            const int fid = model.frame_index(std::string(leg) + "_foot");
            foot_frames.push_back(fid);
            foot_contacts.push_back({ fid, ContactKind::Point, ReferenceFrame::LocalWorldAligned });
        }
        forward_frame_kinematics(
            model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
        q[6] = -frames[foot_frames[0]].translation.z;
        forward_frame_kinematics(
            model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());

        std::vector<Vec3<double>> foot_init(4);
        for (int i = 0; i < 4; ++i) {
            foot_init[i] = frames[foot_frames[i]].translation;
        }
        const Vec q_stand = q;

        const ContactSet<double> contacts(model, foot_contacts);
        ConstraintSettings<double> settings;
        settings.solver
            = (solver_name == "recursive") ? ConstraintSolver::Recursive : ConstraintSolver::Direct;
        settings.Kp = 100.0;
        settings.Kd = 20.0;

        Vec v(nv, 0.0), q_next(nq, 0.0), v_next(nv, 0.0), tau(nv, 0.0);
        Vec lam(contacts.force_dimension(), 0.0);
        std::vector<SpatialForce<double>> f_ext(model.num_bodies());
        const int base_body = model.body_index(name == "go2" ? "base" : "trunk");

        const int steps = static_cast<int>(std::round(seconds / dt));
        double max_foot_drift = 0.0;
        double sum_fz_quiet = 0.0;
        int quiet_samples = 0;
        double min_z = q[6];

        std::printf("03. Contact simulation (%s, solver=%s, T=%d, weight=%.1f N)\n", name.c_str(),
            solver_name.c_str(), steps, weight);

        for (int step = 0; step < steps; ++step) {
            const double t = step * dt;
            // Gentle crouch reference on thighs/calves after 0.5 s
            Vec q_ref = q_stand;
            if (t > 0.5) {
                const double c
                    = 0.12 * (1.0 - std::cos(2.0 * 3.14159265358979323846 * 0.5 * (t - 0.5)));
                for (const char* leg : { "FL", "FR", "RL", "RR" }) {
                    q_ref[coordinate_of(model, std::string(leg) + "_thigh")] += c;
                    q_ref[coordinate_of(model, std::string(leg) + "_calf")] -= 2.0 * c;
                }
            }
            std::fill(tau.begin(), tau.end(), 0.0);
            for (int j = 0; j < nj; ++j) {
                tau[6 + j] = 60.0 * (q_ref[7 + j] - q[7 + j]) - 3.0 * v[6 + j];
            }

            // Brief lateral push on base between 0.9 s and 1.1 s
            for (auto& f : f_ext) {
                f = SpatialForce<double> { };
            }
            if (t >= 0.9 && t <= 1.1) {
                f_ext[base_body].force = Vec3<double> { 15.0, -10.0, 0.0 };
            }

            constrained_step<double>(model, ws, contacts, q.data(), v.data(), tau.data(), dt,
                settings, q_next.data(), v_next.data(), lam.data(), nullptr, nullptr, f_ext.data());
            q.swap(q_next);
            v.swap(v_next);
            min_z = std::min(min_z, q[6]);

            if (step % 5 == 0) {
                forward_frame_kinematics(
                    model, ws, q.data(), static_cast<SE3<double>*>(nullptr), frames.data());
                for (int i = 0; i < 4; ++i) {
                    const Vec3<double> d = frames[foot_frames[i]].translation - foot_init[i];
                    max_foot_drift = std::max(max_foot_drift, d.norm());
                }
            }
            if (t >= 0.2 && t <= 0.45) {
                double fz = 0.0;
                for (int i = 0; i < 4; ++i) {
                    fz += lam[3 * i + 2];
                }
                sum_fz_quiet += fz;
                ++quiet_samples;
            }
            display.show(t, q.data());
        }

        const double avg_fz = sum_fz_quiet / std::max(quiet_samples, 1);
        const double weight_rel_err = std::abs(avg_fz - weight) / weight;
        std::printf("  max foot drift = %.4f mm, quiet sum(lambda_z) = %.2f N (weight %.2f N), "
                    "min base z = %.3f m\n",
            max_foot_drift * 1e3, avg_fz, weight, min_z);

        Report report;
        report.small(max_foot_drift, 5e-3, "feet stay pinned to ground [m]");
        report.small(weight_rel_err, 0.05, "quiet-standing vertical contact force matches weight");
        report.check(min_z > 0.15, "base remains above ground after lateral push");
        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
