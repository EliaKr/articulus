// Computed-torque (inverse dynamics) control of a fixed-base arm. Every control step asks RNEA for
// the torques that produce the commanded acceleration,
//     a_cmd = a_ref + Kp (q_ref - q) + Kd (v_ref - v),      tau = RNEA(q, v, a_cmd),
// which cancels gravity, Coriolis and the inertia coupling, so each joint behaves like the same
// well-damped second-order system. The plant carries an unmodelled payload; a plain joint PD
// controller without a model is run beside it for comparison.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 02_inverse_dynamics_control [--robot panda] [--seconds 6] [--payload 1.0] "
            "[--kp 400]\n"
            "       [--dt 0.001] [--viewer]");
        const std::string name = args.robot({ "panda" });
        const double seconds = args.number("seconds", 6.0);
        const double payload = args.number("payload", 1.0); // kg, unknown to the controller
        const double kp = args.number("kp", 400.0);
        const double kd = 2.0 * std::sqrt(kp); // critical damping
        const double dt = args.number("dt", 1e-3);
        Robot robot = load_robot(name, false);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        const int carrier
            = model.num_bodies() - (name == "panda" ? 3 : 1); // panda_link7: holds the payload

        // Reference: every joint follows a sinusoid around the neutral configuration (all of the
        // panda's joints are scalar, so q and v are the same size and q_ref = q0 + offset).
        Vec q0(nq);
        neutral(model, q0.data());
        const double omega = 2.0;
        const auto amplitude = [&](int i) { return i < 7 ? 0.35 : 0.0; };
        const auto q_ref
            = [&](double t, int i) { return q0[i] + amplitude(i) * std::sin(omega * t + 0.5 * i); };
        const auto v_ref
            = [&](double t, int i) { return amplitude(i) * omega * std::cos(omega * t + 0.5 * i); };
        const auto a_ref = [&](double t, int i) {
            return -amplitude(i) * omega * omega * std::sin(omega * t + 0.5 * i);
        };

        struct Run
        {
            Vec q, v, tau;
            double squared_error { 0 };
            long samples { 0 };
            double max_torque_ratio { 0 };
        };
        Run runs[2]; // 0: inverse dynamics, 1: PD without a model
        for (Run& run : runs) {
            run.q = q0;
            run.q[0] += 0.1; // start away from the reference
            run.q[3] -= 0.1;
            run.v.assign(nv, 0.0);
            run.tau.assign(nv, 0.0);
        }
        Workspace<double> controller_workspace(model), plant_workspace(model),
            poses_workspace(model);
        std::vector<SpatialForce<double>> load(model.num_bodies());
        std::vector<SE3<double>> poses(model.num_bodies());
        Vec a_cmd(nv);

        std::printf("%s: tracking sinusoids (amplitude 0.35 rad, %.1f rad/s), payload %.1f kg not "
                    "modelled\n",
            name.c_str(), omega, payload);
        std::printf("%6s %18s %18s\n", "t [s]", "|e| inverse dyn.", "|e| plain PD");
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            display.show(t, runs[0].q.data());
            double error_norm[2] = { 0, 0 };
            for (int r = 0; r < 2; ++r) {
                Run& run = runs[r];
                Vec e(nv), ed(nv);
                for (int i = 0; i < nv; ++i) {
                    e[i] = q_ref(t, i) - run.q[i];
                    ed[i] = v_ref(t, i) - run.v[i];
                }
                // --8<-- [start:control_step]
                if (r == 0) {
                    for (int i = 0; i < nv; ++i) {
                        a_cmd[i] = a_ref(t, i) + kp * e[i] + kd * ed[i];
                    }
                    rnea(model, controller_workspace, run.q.data(), run.v.data(), a_cmd.data(),
                        run.tau.data());
                } else {
                    for (int i = 0; i < nv; ++i) {
                        run.tau[i] = kp * e[i] + kd * ed[i];
                    }
                }
                // Actuators saturate at the joint effort limits.
                for (int i = 0; i < nv; ++i) {
                    const double limit = model.effort_limits()[i];
                    if (t > 1.0) { // (the start-up transient may saturate)
                        run.max_torque_ratio
                            = std::max(run.max_torque_ratio, std::abs(run.tau[i]) / limit);
                    }
                    run.tau[i] = std::clamp(run.tau[i], -limit, limit);
                }
                // The payload's weight acts on the carrier link: a force in the world frame, given
                // to the dynamics as a wrench (moment, force) in that body's frame.
                forward_kinematics(model, poses_workspace, run.q.data(), poses.data());
                std::fill(load.begin(), load.end(), SpatialForce<double>());
                load[carrier].force
                    = poses[carrier].rotation.inverse().act(model.gravity() * payload);
                step_dynamics(model, plant_workspace, run.q, run.v, run.tau, dt, load.data());
                // --8<-- [end:control_step]

                error_norm[r] = norm(e);
                if (t > 1.0) { // after the initial transient
                    run.squared_error += error_norm[r] * error_norm[r];
                    run.samples += 1;
                }
            }
            if (step % std::max(1, steps / 6) == 0) {
                std::printf("%6.2f %18.2e %18.2e\n", t, error_norm[0], error_norm[1]);
            }
        }

        const double rms_id = std::sqrt(runs[0].squared_error / runs[0].samples);
        const double rms_pd = std::sqrt(runs[1].squared_error / runs[1].samples);
        std::printf("RMS tracking error after 1 s: inverse dynamics %.2e rad, plain PD %.2e rad\n",
            rms_id, rms_pd);
        std::printf("largest torque / effort limit after 1 s: %.2f (inverse dynamics)\n",
            runs[0].max_torque_ratio);
        Report report;
        report.small(rms_id, 2e-2, "inverse-dynamics RMS tracking error [rad]");
        report.check(rms_pd > 5.0 * rms_id, "plain PD is at least 5x worse than inverse dynamics");
        report.check(
            runs[0].max_torque_ratio < 1.0, "the commanded torques stay within the effort limits");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
