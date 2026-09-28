// Looking at a robot: animate every joint with a smooth velocity profile and show it in the browser
// (--viewer). Use it to check that a URDF loads as intended: the kinematic tree, joint axes and
// limits, and (with --collision) the collision geometry instead of the visual meshes. Headless it
// runs the same animation and checks that the configuration stays valid and inside the joint
// limits.
//
// The animation integrates velocities with `integrate` instead of writing sines into q: several
// joint types (SO(3), SE(3), ...) store q in a form that is not a plain angle (a unit quaternion),
// and `integrate` keeps such a configuration on its manifold. `integrate` does not clamp, so the
// joint limits are applied here.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 10_visualize_robot [--robot a1|g1|go2|panda|talos] [--floating] [--seconds 10] "
            "[--viewer]\n"
            "       [--collision] [--port 8765]");
        const std::string name = args.robot({ "go2", "a1", "g1", "panda", "talos" });
        const bool floating = args.flag("floating");
        const double seconds = args.number("seconds", 10.0);
        Robot robot = load_robot(name, floating);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int nq = model.nq(), nv = model.nv();
        std::printf("%s: %d bodies, %d frames, nq=%d, nv=%d\n", name.c_str(), model.num_bodies(),
            model.num_frames(), nq, nv);

        Vec q(nq), v(nv);
        neutral(model, q.data());
        const double dt = 1.0 / 60.0;
        double worst_violation = 0;
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            for (int i = 0; i < nv; ++i) {
                v[i] = 0.5 * std::cos(t * 0.6 + 0.7 * i);
            }
            integrate(model, q.data(), v.data(), dt, q.data());
            for (int i = 0; i < nq;
                ++i) { // pin the coordinates that have finite limits back inside them
                const double clamped
                    = std::clamp(q[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
                worst_violation = std::max(worst_violation, std::abs(q[i] - clamped));
                q[i] = clamped;
            }
            display.show(t, q.data());
        }

        Report report;
        report.check(
            is_configuration_valid(model, q.data(), 1e-9), "the animated configuration is valid");
        report.check(std::all_of(q.begin(), q.end(), [](double x) { return std::isfinite(x); }),
            "the state stayed finite");
        std::printf("largest limit correction in one step: %.3g\n", worst_violation);
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
