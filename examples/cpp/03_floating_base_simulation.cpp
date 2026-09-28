// Simulating a floating-base robot (a quadruped) with forward dynamics. The free base has 6
// unactuated degrees of freedom, so something must hold the robot up. Two ways, chosen with
// --support:
//
//   gantry  an external wrench on the base body (a virtual crane: gravity support at the center of
//   mass
//           plus a soft spring-damper to a hover pose) while the legs swing freely under joint PD
//           control;
//   ground  spring-damper contacts at the four feet on the plane z = 0 (applied through the foot
//           Jacobians as generalized forces) while the legs crouch and stand under joint PD
//           control.
//
// Either way the joints are driven by PD + gravity feed-forward, and ABA integrates the whole
// system.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

namespace
{
    constexpr double pi = 3.14159265358979323846;
    const char* const legs[4] = { "FL", "FR", "RL", "RR" };
} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 03_floating_base_simulation [--robot go2|a1] [--support gantry|ground] "
            "[--seconds 6]\n"
            "       [--dt 0.001] [--viewer]");
        const std::string name = args.robot({ "go2", "a1" });
        const std::string support = args.text("support", "gantry");
        const double seconds = args.number("seconds", 6.0);
        const double dt = args.number("dt", 1e-3);
        if (support != "gantry" && support != "ground") {
            throw std::invalid_argument("--support must be gantry or ground");
        }
        Robot robot = load_robot(name, true);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        const int base = 1; // the free-floating base: the first body after the universe ("base" on
                            // go2, "trunk" on a1)
        const double weight = total_mass(model) * -model.gravity().z;

        // A standing pose (hips straight, thighs and calves flexed like a dog's); the feet are put
        // on the ground (z = 0) for the ground mode, or the robot is lifted to hover for the
        // gantry.
        Vec q_stand(nq);
        neutral(model, q_stand.data());
        for (int i = 0; i < 4; ++i) {
            q_stand[coordinate_of(model, std::string(legs[i]) + "_hip")] = 0.0;
            q_stand[coordinate_of(model, std::string(legs[i]) + "_thigh")] = 0.8;
            q_stand[coordinate_of(model, std::string(legs[i]) + "_calf")] = -1.6;
        }
        Workspace<double> workspace(model), scratch(model);
        std::vector<SE3<double>> frame_poses(model.num_frames());
        SE3<double>* const no_bodies = nullptr;
        int feet[4];
        for (int i = 0; i < 4; ++i) {
            feet[i] = model.frame_index(std::string(legs[i]) + "_foot");
        }
        forward_frame_kinematics(model, scratch, q_stand.data(), no_bodies, frame_poses.data());
        const double stand_height = -frame_poses[feet[0]].translation.z;
        q_stand[6] = support == "ground" ? stand_height : 0.6;
        const Vec3<double> hold { q_stand[4], q_stand[5], q_stand[6] };

        // Joint references: the gantry lets the legs swing (diagonal pairs in opposition); the
        // ground mode bobs the body by flexing all thighs and calves together.
        const auto reference = [&](double t) {
            Vec q_ref = q_stand;
            for (int i = 0; i < 4; ++i) {
                const int thigh = coordinate_of(model, std::string(legs[i]) + "_thigh");
                const int calf = coordinate_of(model, std::string(legs[i]) + "_calf");
                if (support == "gantry") {
                    const double phase = (i == 0 || i == 3) ? 0.0 : pi;
                    const double swing = std::sin(2 * pi * t + phase);
                    q_ref[thigh] += 0.3 * swing;
                    q_ref[calf]
                        -= 0.6 * std::max(0.0, swing); // flex the knee while the leg moves forward
                } else {
                    const double crouch = 0.5 * (1 - std::cos(2 * pi * 0.5 * t));
                    q_ref[thigh] += 0.2 * crouch;
                    q_ref[calf] -= 0.4 * crouch;
                }
            }
            return q_ref;
        };
        Vec tau_gravity(nv), zero_v(nv, 0.0), zero_a(nv, 0.0);
        rnea(model, scratch, q_stand.data(), zero_v.data(), zero_a.data(), tau_gravity.data());

        Vec q = q_stand, v(nv, 0.0), tau(nv, 0.0);
        std::vector<SpatialForce<double>> external(model.num_bodies());
        std::vector<SE3<double>> body_poses(model.num_bodies());
        const double kp = 200.0, kd = 5.0; // leg joint PD
        const double contact_k = 8000.0, contact_d = 500.0, contact_friction = 0.8,
                     contact_stiction = 8000.0, contact_sticking_damping = 80.0;
        // Friction is a spring anchored where each foot last stuck to the ground (bristle model):
        // it holds the foot still, and when the spring force exceeds the friction cone the anchor
        // slides with the foot.
        double anchor[4][2] = { };
        bool touching[4] = { false, false, false, false };
        int airborne_steps[4]
            = { 0, 0, 0, 0 }; // a foot must stay off the ground for 20 ms to lose its anchor
        Vec J(6 * nv);

        double mean_force = 0, mean_samples = 0, min_height = 1e9, min_uprightness = 1;
        double max_drift = 0;
        std::printf("%s, support: %s, %.1f kg (weight %.1f N)\n", name.c_str(), support.c_str(),
            weight / -model.gravity().z, weight);
        std::printf(
            "%6s %22s %10s %14s\n", "t [s]", "base position [m]", "upright", "contact fz [N]");
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            display.show(t, q.data());

            forward_frame_kinematics(
                model, workspace, q.data(), body_poses.data(), frame_poses.data());
            const SE3<double>& base_pose = body_poses[base];
            const Vec q_ref = reference(t);
            Vec q_error(nv);
            difference(model, q.data(), q_ref.data(), q_error.data());
            for (int i = 6; i < nv; ++i) { // legs: PD + gravity feed-forward
                tau[i] = kp * q_error[i] - kd * v[i] + tau_gravity[i];
            }
            std::fill(tau.begin(), tau.begin() + 6, 0.0); // the base is not actuated
            std::fill(external.begin(), external.end(), SpatialForce<double>());

            double contact_fz = 0;
            if (support == "gantry") {
                // Support force at the center of mass + spring-damper of the base to the hover
                // pose, expressed as one wrench on the base body (moment, force in the body frame).
                Vec3<double> com;
                center_of_mass(model, workspace, q.data(), &com);
                const Vec3<double> velocity = base_pose.rotation.act({ v[3], v[4], v[5] });
                const Vec3<double> force = Vec3<double> { 0, 0, weight }
                    + (hold - base_pose.translation) * 1000.0 - velocity * 100.0;
                const Vec3<double> tilt
                    = base_pose.rotation.inverse().log(); // body -> upright, in the body frame
                const Vec3<double> moment_body
                    = base_pose.rotation.inverse().act((com - base_pose.translation).cross(force))
                    + tilt * 40.0 - Vec3<double> { v[0], v[1], v[2] } * 4.0;
                external[base]
                    = SpatialForce<double>(moment_body, base_pose.rotation.inverse().act(force));
            } else {
                // Ground contacts: normal spring-damper (never pulling), regularized Coulomb
                // friction.
                for (int i = 0; i < 4; ++i) {
                    const Vec3<double>& p = frame_poses[feet[i]].translation;
                    frame_jacobian(
                        model, workspace, feet[i], J.data(), ReferenceFrame::LocalWorldAligned);
                    Vec3<double> velocity { 0, 0, 0 };
                    for (int k = 0; k < nv; ++k) {
                        velocity
                            += Vec3<double> { J[6 * k + 3], J[6 * k + 4], J[6 * k + 5] } * v[k];
                    }
                    if (p.z >= 0) {
                        touching[i] = touching[i] && ++airborne_steps[i] < 20;
                        continue;
                    }
                    airborne_steps[i] = 0;
                    if (!touching[i]) {
                        touching[i] = true;
                        anchor[i][0] = p.x;
                        anchor[i][1] = p.y;
                    }
                    const double normal = std::max(0.0, contact_k * -p.z - contact_d * velocity.z);
                    double tx = -contact_stiction * (p.x - anchor[i][0])
                        - contact_sticking_damping * velocity.x;
                    double ty = -contact_stiction * (p.y - anchor[i][1])
                        - contact_sticking_damping * velocity.y;
                    const double limit = contact_friction * normal, magnitude = std::hypot(tx, ty);
                    if (magnitude > limit
                        && magnitude > 0) { // slipping: clamp and drag the anchor along
                        tx *= limit / magnitude;
                        ty *= limit / magnitude;
                        anchor[i][0] = p.x + tx / contact_stiction;
                        anchor[i][1] = p.y + ty / contact_stiction;
                    }
                    for (int k = 0; k < nv; ++k) { // tau += J_linear^T f
                        tau[k] += J[6 * k + 3] * tx + J[6 * k + 4] * ty + J[6 * k + 5] * normal;
                    }
                    contact_fz += normal;
                }
            }
            if (step % std::max(1, steps / 6) == 0) {
                const double upright = base_pose.rotation.act({ 0, 0, 1 }).z;
                std::printf("%6.2f  (%6.3f %6.3f %6.3f) %10.3f %14.1f\n", t,
                    base_pose.translation.x, base_pose.translation.y, base_pose.translation.z,
                    upright, contact_fz);
            }
            min_height = std::min(min_height, base_pose.translation.z);
            min_uprightness = std::min(min_uprightness, base_pose.rotation.act({ 0, 0, 1 }).z);
            max_drift = std::max(max_drift, (base_pose.translation - hold).norm());
            if (t >= seconds - 2.0) { // one full crouch period
                mean_force += contact_fz;
                mean_samples += 1;
            }
            step_dynamics(model, workspace, q, v, tau, dt, external.data());
        }

        Report report;
        report.check(std::all_of(q.begin(), q.end(), [](double x) { return std::isfinite(x); }),
            "the state stayed finite");
        report.check(min_uprightness > 0.9,
            "the robot stayed upright (body z axis within 25 degrees of vertical)");
        if (support == "gantry") {
            report.small(max_drift, 0.08, "base stayed within reach of the hover point [m]");
        } else {
            report.check(min_height > 0.12, "the body never collapsed onto the ground");
            report.small((mean_force / mean_samples - weight) / weight, 0.1,
                "mean contact force = weight over the last 2 s (relative)");
        }
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
