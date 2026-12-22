// Inverse kinematics by Newton-Raphson. To reach a target pose, repeat: measure the pose error e of
// a frame, solve  J dq = e  with the frame Jacobian in a damped least-squares sense, and move the
// configuration along dq on the manifold (integrate). The Jacobian comes straight from Articulus;
// the error uses the SO(3) logarithm, so orientation errors are proper rotation vectors.
#include "common.hpp"

#include <random>

using namespace articulus;
using namespace articulus::examples;

namespace
{
    struct Result
    {
        int iterations { 0 };
        double error { 0 };
        bool converged { false };
    };

    // Moves `q` so that `frame` reaches `target`. Returns the iterations used and the final error
    // norm. `on_iteration(q, error)` is called after every update (used for printing and for the
    // viewer).
    template <class Callback>
    Result solve_ik(const Model<double>& model, Workspace<double>& workspace, int frame,
        const SE3<double>& target, bool position_only, Vec& q, double tolerance, int max_iterations,
        Callback&& on_iteration)
    {
        const int nv = model.nv();
        const int rows = position_only ? 3 : 6;
        const double damping
            = 1e-2; // Levenberg-Marquardt: keeps the step bounded near singularities
        std::vector<SE3<double>> frames(model.num_frames());
        SE3<double>* const no_bodies = nullptr;
        Vec J(6 * nv), dq(nv);
        Result result;
        // --8<-- [start:ik_step]
        for (; result.iterations < max_iterations; ++result.iterations) {
            forward_frame_kinematics(model, workspace, q.data(), no_bodies, frames.data());
            const SE3<double>& pose = frames[frame];

            // Error in the world frame: position difference and the rotation that takes the current
            // orientation to the target one (as a rotation vector).
            const Vec3<double> e_position = target.translation - pose.translation;
            const Vec3<double> e_rotation = (target.rotation * pose.rotation.inverse()).log();
            Vec e = position_only ? Vec { e_position.x, e_position.y, e_position.z }
                                  : Vec { e_rotation.x, e_rotation.y, e_rotation.z, e_position.x,
                                        e_position.y, e_position.z };
            result.error = norm(e);
            on_iteration(q, result.error);
            if (result.error < tolerance) {
                result.converged = true;
                return result;
            }

            // World-axes Jacobian of the frame origin, rows: angular 0-2, linear 3-5
            // (column-major). The poses are already in the workspace, so this only builds the
            // support path.
            frame_jacobian(model, workspace, frame, J.data(), ReferenceFrame::LocalWorldAligned);
            const int first_row = position_only ? 3 : 0;
            const auto entry = [&](int row, int column) { return J[6 * column + first_row + row]; };

            // dq = J^T (J J^T + damping^2 I)^-1 e
            std::vector<double> A(rows * rows, 0.0);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < rows; ++c) {
                    for (int k = 0; k < nv; ++k) {
                        A[r * rows + c] += entry(r, k) * entry(c, k);
                    }
                }
                A[r * rows + r] += damping * damping;
            }
            const Vec y = solve_spd(A, e);
            for (int k = 0; k < nv; ++k) {
                dq[k] = 0;
                for (int r = 0; r < rows; ++r) {
                    dq[k] += entry(r, k) * y[r];
                }
            }
            // Bound the step (a far target would otherwise overshoot the linearization).
            double largest = 0;
            for (const double x : dq) {
                largest = std::max(largest, std::abs(x));
            }
            const double scale = largest > 0.5 ? 0.5 / largest : 1.0;
            for (double& x : dq) {
                x *= scale;
            }
            integrate(model, q.data(), dq.data(), 1.0, q.data());
            // Joint limits: clamp the coordinates that have finite ones (others are unbounded).
            for (int i = 0; i < model.nq(); ++i) {
                q[i] = std::clamp(q[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
            }
        }
        // --8<-- [end:ik_step]
        return result;
    }
} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 01_inverse_kinematics [--robot panda] [--frame NAME] [--targets 5] "
            "[--position-only]\n"
            "       [--seed 3] [--viewer]");
        const std::string name = args.robot({ "panda" });
        const std::string frame_name = args.text("frame", default_frame(name));
        const int targets = args.integer("targets", 5);
        const bool position_only = args.flag("position-only");
        const int seed = args.integer("seed", 3);
        Robot robot = load_robot(name, false);
        Display display(robot, args);
        args.finish();
        const Model<double>& model = robot.model;
        const int frame = model.frame_index(frame_name);

        Workspace<double> workspace(model), scratch(model);
        std::mt19937_64 rng(static_cast<unsigned>(seed));
        Vec q_start(model.nq()), q_random(model.nq()), q_goal(model.nq()), q(model.nq());
        neutral(model, q_start.data());
        std::vector<SE3<double>> frames(model.num_frames());
        SE3<double>* const no_bodies = nullptr;

        Report report;
        int converged = 0, total_iterations = 0;
        double display_time = 0;
        std::printf("%s, frame '%s', %s target, damped least squares (lambda = 1e-2)\n",
            name.c_str(), frame_name.c_str(), position_only ? "position" : "pose");
        for (int target = 0; target < targets; ++target) {
            // A reachable target: the pose of the frame at a random configuration (kept near the
            // neutral one so that plain Newton-Raphson from the neutral configuration is a fair
            // test).
            random_configuration(model, rng, q_random.data());
            interpolate(model, q_start.data(), q_random.data(), 0.7, q_goal.data());
            forward_frame_kinematics(model, scratch, q_goal.data(), no_bodies, frames.data());
            const SE3<double> goal = frames[frame];

            q = q_start;
            std::printf("target %d: (%.3f, %.3f, %.3f)\n", target, goal.translation.x,
                goal.translation.y, goal.translation.z);
            const Result result = solve_ik(model, workspace, frame, goal, position_only, q, 1e-9,
                100, [&](const Vec& current, double error) {
                    if (target == 0) {
                        std::printf("    error %.3e\n", error);
                    }
                    display.show(display_time, current.data());
                    display_time += 1.0 / 20.0; // 20 iterations per second when watching
                });
            converged += result.converged ? 1 : 0;
            total_iterations += result.iterations;
            std::printf("  -> %s after %d iterations, error %.2e\n",
                result.converged ? "converged" : "did NOT converge", result.iterations,
                result.error);
        }
        report.check(converged == targets,
            std::to_string(converged) + "/" + std::to_string(targets)
                + " targets reached (tolerance 1e-9)");
        report.check(static_cast<double>(total_iterations) / std::max(1, targets) < 30.0,
            "quadratic convergence: fewer than 30 iterations per target on average");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
