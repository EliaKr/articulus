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

        // Exact static-equilibrium feedforward torques tau_eq = g_j - Jc_j^T lam0 (zero initial
        // sag)
        Vec z0(nv, 0.0), g0(nv, 0.0), Jf(6 * nv, 0.0), Jc(12 * nv, 0.0);
        rnea(model, ws, q_stand.data(), z0.data(), z0.data(), g0.data());
        for (int f = 0; f < 4; ++f) {
            frame_jacobian(model, ws, q_stand.data(), foot_frames[f], Jf.data(),
                ReferenceFrame::LocalWorldAligned);
            for (int c = 0; c < nv; ++c) {
                for (int r = 0; r < 3; ++r) {
                    Jc[(3 * f + r) * nv + c] = Jf[c * 6 + 3 + r];
                }
            }
        }
        std::vector<double> G(36, 0.0), gb(6, 0.0);
        for (int i = 0; i < 6; ++i) {
            gb[i] = g0[i];
            for (int j = 0; j < 6; ++j) {
                for (int r = 0; r < 12; ++r) {
                    G[i * 6 + j] += Jc[r * nv + i] * Jc[r * nv + j];
                }
            }
        }
        const Vec y0 = solve_spd(G, gb);
        Vec lam0(12, 0.0), tau_eq(nj, 0.0);
        for (int r = 0; r < 12; ++r) {
            for (int i = 0; i < 6; ++i) {
                lam0[r] += Jc[r * nv + i] * y0[i];
            }
        }
        for (int j = 0; j < nj; ++j) {
            double jt = 0.0;
            for (int r = 0; r < 12; ++r) {
                jt += Jc[r * nv + (6 + j)] * lam0[r];
            }
            tau_eq[j] = g0[6 + j] - jt;
        }

        // --8<-- [start:setup]
        const ContactSet<double> contacts(model, foot_contacts);
        ConstraintSettings<double> settings;
        settings.solver
            = (solver_name == "recursive") ? ConstraintSolver::Recursive : ConstraintSolver::Direct;
        settings.Kp = 100.0;
        settings.Kd = 20.0;
        // --8<-- [end:setup]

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
                    = 0.08 * (1.0 - std::cos(2.0 * 3.14159265358979323846 * 0.4 * (t - 0.5)));
                for (const char* leg : { "FL", "FR", "RL", "RR" }) {
                    q_ref[coordinate_of(model, std::string(leg) + "_thigh")] += c;
                    q_ref[coordinate_of(model, std::string(leg) + "_calf")] -= 2.0 * c;
                }
            }
            std::fill(tau.begin(), tau.end(), 0.0);
            for (int j = 0; j < nj; ++j) {
                tau[6 + j] = tau_eq[j] + 24.0 * (q_ref[7 + j] - q[7 + j]) - 2.2 * v[6 + j];
            }

            // --8<-- [start:step]
            // Smooth lateral push pulse on base between 0.9 s and 1.2 s
            for (auto& f : f_ext) {
                f = SpatialForce<double> { };
            }
            if (t >= 0.9 && t <= 1.2) {
                const double w = std::sin(3.14159265358979323846 * (t - 0.9) / 0.3);
                f_ext[base_body].force = Vec3<double> { 28.0 * w, -18.0 * w, 0.0 };
            }

            constrained_step<double>(model, ws, contacts, q.data(), v.data(), tau.data(), dt,
                settings, q_next.data(), v_next.data(), lam.data(), nullptr, nullptr, f_ext.data());
            q.swap(q_next);
            v.swap(v_next);
            // --8<-- [end:step]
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
