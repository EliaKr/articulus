// Gravity compensation of a fixed-base arm. RNEA with zero velocity and acceleration returns
// exactly the joint torques that hold the arm still against gravity, g(q) = RNEA(q, 0, 0). Three
// phases:
//   1. hold: tau = g(q) alone keeps the arm where it is (it floats: no stiffness, no drift);
//   2. push: a velocity kick moves the floating arm, joint damping lets it coast to a stop;
//   3. regulate: PD toward a target on top of the gravity term (tau = g(q) + Kp e - Kd v).
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 06_gravity_compensation [--robot panda] [--kp 150] [--damping 8] [--dt 0.001] "
            "[--viewer]");
        const std::string name = args.robot({ "panda" });
        const double kp = args.number("kp", 150.0);
        const double kd = 0.12 * kp; // damping ratio ~0.5 on the heavy joints, overdamped (and
                                     // stable) on the light ones
        const double damping = args.number("damping", 8.0);
        const double dt = args.number("dt", 1e-3);
        Robot robot = load_robot(name, false);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();

        Vec q(nq), v(nv, 0.0), tau(nv), zero(nv, 0.0), q_hold(nq), q_target(nq);
        neutral(model, q.data());
        q[1] = -0.5; // start away from the neutral pose so the gravity torques are not trivial
        q[3] = -2.0;
        q_hold = q;
        q_target = q;
        q_target[0] += 0.8;
        q_target[2] -= 0.6;
        q_target[5] += 0.5;

        Workspace<double> workspace(model), plant(model);
        Vec g(nv);
        const auto gravity_torque
            = [&] { rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data()); };
        gravity_torque();
        std::printf("%s: gravity torques at the start (N m):", name.c_str());
        for (int i = 0; i < 7; ++i) {
            std::printf(" %.2f", g[i]);
        }
        std::printf("\n");

        const double hold_end = 2.0, push_end = 5.0, total = 10.0;
        double drift = 0, speed_after_push = 0, speed_before_regulation = 0, error_end = 0;
        bool pushed = false;
        const int steps = static_cast<int>(total / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            display.show(t, q.data());
            gravity_torque();
            const char* phase = t < hold_end ? "hold" : (t < push_end ? "push" : "regulate");
            if (t < hold_end) {
                tau = g;
                Vec d(nv);
                difference(model, q_hold.data(), q.data(), d.data());
                drift = std::max(drift, norm(d));
            } else if (t < push_end) {
                if (!pushed) { // one velocity kick on the first three joints
                    v[0] = 0.6;
                    v[1] = -0.4;
                    v[2] = 0.5;
                    pushed = true;
                    speed_after_push = norm(v);
                }
                for (int i = 0; i < nv; ++i) {
                    tau[i] = g[i] - damping * v[i];
                }
                speed_before_regulation = norm(v);
            } else {
                Vec e(nv);
                difference(model, q.data(), q_target.data(), e.data());
                for (int i = 0; i < nv; ++i) {
                    tau[i] = g[i] + kp * e[i] - kd * v[i];
                }
                error_end = norm(e);
            }
            if (step % (steps / 9) == 0) {
                std::printf("t=%4.1f s  %-8s |v| = %.4f rad/s, |q - q_target| = %.4f\n", t, phase,
                    norm(v), [&] {
                        Vec e(nv);
                        difference(model, q.data(), q_target.data(), e.data());
                        return norm(e);
                    }());
            }
            step_dynamics(model, plant, q, v, tau, dt);
        }

        Report report;
        report.small(drift, 1e-9, "hold: drift of the floating arm under tau = g(q) [rad]");
        report.check(speed_before_regulation < 0.05 * speed_after_push,
            "push: damping brought the arm to rest (|v| below 5% of the kick)");
        report.small(error_end, 2e-3, "regulate: distance to the target [rad]");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
