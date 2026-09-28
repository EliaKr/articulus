// Simulating a fixed-base robot: forward dynamics with the articulated-body algorithm (ABA) and
// semi-implicit Euler integration. The arm is released from a raised pose and swings under gravity
// with viscous joint damping; the mechanical energy balance (kinetic + potential + dissipated) is
// checked.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 02_fixed_base_simulation [--robot panda] [--seconds 6] [--dt 0.001] [--damping "
            "0.3] "
            "[--viewer]");
        const std::string name = args.robot({ "panda" });
        const double seconds = args.number("seconds", 6.0);
        const double dt = args.number("dt", 1e-3);
        const double damping = args.number("damping", 0.3); // N m s / rad on every joint
        Robot robot = load_robot(name, false);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nv = model.nv();

        // Start from the neutral configuration, with the first joints raised so the arm swings.
        Vec q(model.nq()), v(nv, 0.0), tau(nv, 0.0);
        neutral(model, q.data());
        q[0] += 0.8;
        q[1] += 0.6;
        q[3] += 0.4;

        Workspace<double> workspace(model), energy_workspace(model);
        Vec M(nv * nv);
        const double mass = total_mass(model);
        const auto energy = [&] {
            crba(model, energy_workspace, q.data(), M.data());
            double kinetic = 0;
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    kinetic += 0.5 * v[i] * M[i * nv + j] * v[j];
                }
            }
            Vec3<double> com;
            center_of_mass(model, energy_workspace, q.data(), &com);
            return kinetic - mass * model.gravity().dot(com); // + potential energy m g h
        };

        const double initial_energy = energy();
        double dissipated = 0;
        double peak_speed = 0;
        std::printf(
            "%s (%d DoF, %.2f kg), dt=%g s, damping %g\n", name.c_str(), nv, mass, dt, damping);
        std::printf("%6s %12s %12s\n", "t [s]", "energy [J]", "|v|max [rad/s]");
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            display.show(t, q.data());
            if (step % (steps / 6 == 0 ? 1 : steps / 6) == 0) {
                std::printf(
                    "%6.2f %12.4f %12.3f\n", t, energy(), *std::max_element(v.begin(), v.end()));
            }
            for (int i = 0; i < nv; ++i) {
                tau[i] = -damping * v[i];
                dissipated += damping * v[i] * v[i] * dt;
                peak_speed = std::max(peak_speed, std::abs(v[i]));
            }
            step_dynamics(model, workspace, q, v, tau, dt);
        }

        Report report;
        std::printf("energy: initial %.4f J, final %.4f J, dissipated by damping %.4f J\n",
            initial_energy, energy(), dissipated);
        report.small(
            (energy() + dissipated - initial_energy) / std::max(1.0, std::abs(initial_energy)),
            2e-2, "energy balance  E(T) + dissipated - E(0)  (relative)");
        report.check(peak_speed > 0.1, "the arm actually moved");
        report.check(std::all_of(q.begin(), q.end(), [](double x) { return std::isfinite(x); }),
            "the state stayed finite (joint limits are not enforced by the dynamics)");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
