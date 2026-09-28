// Whole-body inverse-dynamics control of a floating-base robot whose six base degrees of freedom
// are actuated (a free-flyer, like a hovering platform or a robot whose base is driven by a virtual
// actuator). One RNEA call over all nv coordinates gives the torques for the legs and the six base
// "torques" (a wrench on the base) that realize the commanded accelerations:
//     a_cmd = a_ref + Kp e + Kd (v_ref - v),   e = difference(q, q_ref)  (a tangent vector),   tau
//     = RNEA(q, v, a_cmd).
// The base follows a 6D trajectory (a circle with a sway in roll and yaw) while the legs swing; a
// sideways push, unknown to the controller, hits the base for one second.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

namespace
{
    constexpr double pi = 3.14159265358979323846;
    const char* const legs[4] = { "FL", "FR", "RL", "RR" };

    // Unit quaternion (w, x, y, z) of the rotation Rz(yaw) Ry(pitch) Rx(roll).
    void quaternion_from_rpy(double roll, double pitch, double yaw, double* q)
    {
        const double cr = std::cos(roll / 2), sr = std::sin(roll / 2), cp = std::cos(pitch / 2),
                     sp = std::sin(pitch / 2), cy = std::cos(yaw / 2), sy = std::sin(yaw / 2);
        q[0] = cr * cp * cy + sr * sp * sy;
        q[1] = sr * cp * cy - cr * sp * sy;
        q[2] = cr * sp * cy + sr * cp * sy;
        q[3] = cr * cp * sy - sr * sp * cy;
    }
} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 07_floating_base_control [--robot go2|a1] [--seconds 6] [--kp 900] [--push "
            "30]\n"
            "       [--dt 0.001] [--viewer]");
        const std::string name = args.robot({ "go2", "a1" });
        const double seconds = args.number("seconds", 6.0);
        const double kp = args.number("kp", 900.0);
        const double kd = 2.0 * std::sqrt(kp);
        const double push = args.number("push", 30.0); // N, sideways on the base during t in [2, 3)
        const double dt = args.number("dt", 1e-3);
        Robot robot = load_robot(name, true);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        const int base = 1; // the free-floating base: the first body after the universe ("base" on
                            // go2, "trunk" on a1)

        // Reference configuration at time t: a standing leg pose that swings, and a moving base.
        Vec q_stand(nq);
        neutral(model, q_stand.data());
        for (int i = 0; i < 4; ++i) {
            q_stand[coordinate_of(model, std::string(legs[i]) + "_hip")] = 0.0;
            q_stand[coordinate_of(model, std::string(legs[i]) + "_thigh")] = 0.8;
            q_stand[coordinate_of(model, std::string(legs[i]) + "_calf")] = -1.6;
        }
        const auto q_ref = [&](double t) {
            Vec q = q_stand;
            // A smooth (twice differentiable) ramp from 0 to 1 over the first second: the reference
            // must be smooth enough for its acceleration to exist.
            const double u = std::clamp(t, 0.0, 1.0);
            const double ramp = u * u * u * (10 - 15 * u + 6 * u * u);
            const double angle = 2 * pi * 0.5 * t;
            q[4] = 0.15 * ramp * std::cos(angle); // position: a circle at height 0.5 m
            q[5] = 0.15 * ramp * std::sin(angle);
            q[6] = 0.5 + 0.05 * ramp * std::sin(2 * angle);
            quaternion_from_rpy(0.12 * ramp * std::sin(2 * pi * 0.7 * t), 0.0,
                0.4 * ramp * std::sin(2 * pi * 0.3 * t), q.data());
            for (int i = 0; i < 4; ++i) {
                const double phase
                    = 2 * pi * t + ((i == 0 || i == 3) ? 0.0 : pi); // diagonal pairs in opposition
                q[coordinate_of(model, std::string(legs[i]) + "_thigh")]
                    += 0.3 * ramp * std::sin(phase);
                q[coordinate_of(model, std::string(legs[i]) + "_calf")]
                    -= 0.3 * ramp * (1 - std::cos(phase));
            }
            return q;
        };
        // Reference velocity and acceleration by central differences on the manifold: `difference`
        // returns the tangent vector (in the same layout as v) between two configurations.
        const double h = 1e-5;
        const auto v_ref = [&](double t) {
            const Vec a = q_ref(t - h), b = q_ref(t + h);
            Vec v(nv);
            difference(model, a.data(), b.data(), v.data());
            for (double& x : v) {
                x /= 2 * h;
            }
            return v;
        };
        const auto a_ref = [&](double t) {
            const Vec a = v_ref(t - h), b = v_ref(t + h);
            Vec acceleration(nv);
            for (int i = 0; i < nv; ++i) {
                acceleration[i] = (b[i] - a[i]) / (2 * h);
            }
            return acceleration;
        };

        Vec q = q_ref(0.0), v(nv, 0.0), tau(nv), a_cmd(nv), e(nv);
        q[6] -= 0.15; // start below the reference and move the yaw off, so there is something to
                      // correct
        {
            const Vec r = q_ref(0.0);
            quaternion_from_rpy(0.1, -0.1, 0.2, q.data());
            (void)r;
        }
        Workspace<double> controller(model), plant(model);
        std::vector<SpatialForce<double>> external(model.num_bodies());
        std::vector<SE3<double>> poses(model.num_bodies());

        double position_error_squared = 0, leg_error_squared = 0, orientation_error_squared = 0,
               weight_support = 0;
        long samples = 0;
        double worst_after_push = 0;
        std::printf("%s: base actuated through the first 6 coordinates, ID control over nv=%d, "
                    "push %.0f N\n",
            name.c_str(), nv, push);
        std::printf(
            "%6s %14s %14s %16s\n", "t [s]", "|base pos err|", "|base rot err|", "base force [N]");
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            display.show(t, q.data());

            const Vec qr = q_ref(t), vr = v_ref(t), ar = a_ref(t);
            difference(model, q.data(), qr.data(),
                e.data()); // [rotation error (body frame); position error (body frame)]
            for (int i = 0; i < nv; ++i) {
                a_cmd[i] = ar[i] + kp * e[i] + kd * (vr[i] - v[i]);
            }
            rnea(model, controller, q.data(), v.data(), a_cmd.data(), tau.data());
            // tau[0..5] is the wrench the base actuator must deliver; tau[6..] are the leg joint
            // torques.

            // Plant: the same dynamics plus the push (unknown to the controller).
            forward_kinematics(model, plant, q.data(), poses.data());
            std::fill(external.begin(), external.end(), SpatialForce<double>());
            if (t >= 2.0 && t < 3.0) {
                external[base].force = poses[base].rotation.inverse().act({ 0, push, 0 });
            }
            step_dynamics(model, plant, q, v, tau, dt, external.data());

            const double position_error = norm({ e[3], e[4], e[5] });
            const double orientation_error = norm({ e[0], e[1], e[2] });
            const double leg_error = norm(Vec(e.begin() + 6, e.end()));
            if (t > 1.0) {
                position_error_squared += position_error * position_error;
                orientation_error_squared += orientation_error * orientation_error;
                leg_error_squared += leg_error * leg_error;
                samples += 1;
            }
            if (t >= 2.0 && t < 3.5) {
                worst_after_push = std::max(worst_after_push, position_error);
            }
            weight_support = norm({ tau[3], tau[4], tau[5] });
            if (step % std::max(1, steps / 6) == 0) {
                std::printf("%6.2f %14.2e %14.2e %16.1f\n", t, position_error, orientation_error,
                    weight_support);
            }
        }

        const double rms_position = std::sqrt(position_error_squared / samples);
        const double rms_orientation = std::sqrt(orientation_error_squared / samples);
        const double rms_legs = std::sqrt(leg_error_squared / samples);
        Vec e_end(nv);
        const Vec q_end_ref = q_ref((steps + 1) * dt); // the state after the last step
        difference(model, q.data(), q_end_ref.data(), e_end.data());
        std::printf(
            "RMS error after 1 s: base position %.2e m, base orientation %.2e rad, legs %.2e rad\n",
            rms_position, rms_orientation, rms_legs);
        std::printf("largest position error during the push: %.2e m\n", worst_after_push);
        Report report;
        report.small(rms_position, 2e-2, "base position RMS error [m] (includes the push)");
        report.small(rms_orientation, 2e-2, "base orientation RMS error [rad]");
        report.small(rms_legs, 2e-2, "leg joints RMS error [rad]");
        report.small(norm(e_end), 5e-3, "final tracking error, all coordinates");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
