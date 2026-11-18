// Many robots at once on the CPU with packed SIMD. A batch stores N robots robot-major (robot r's q
// at q + r * nq, each block what the single-robot call reads), and the library packs several robots
// into one SIMD register internally so the same algorithm runs on all of them. Here: RNEA, CRBA, a
// frame Jacobian and an ABA round trip on N random states, checked against the scalar algorithms
// and timed against a scalar loop.
#include "batch_workload.hpp"

#include <articulus/simd.hpp>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 08_simd_batch [--robot go2|a1|g1|talos|panda] [--robots 1024] [--threads 1] "
            "[--frame NAME]\n"
            "       [--repetitions 20]");
        const std::string name = args.robot({ "go2", "a1", "g1", "talos", "panda" });
        const int robots = args.integer("robots", 1024);
        const int threads = args.integer("threads", 1); // 0 = hardware concurrency
        const std::string frame_name = args.text("frame", default_frame(name));
        const int repetitions = args.integer("repetitions", 20);
        args.finish();
        Robot robot = load_robot(name, name != "panda");
        const Model<double>& model = robot.model;
        const int nv = model.nv();
        const int frame = model.frame_index(frame_name);

        // The batch owns the packed state; upload_state() copies a host BatchState into it.
        const BatchState<double> state = random_states(model, robots, 1);
        simd::Batch<double> batch(model, robots, threads);
        batch.upload_state(state);
        std::printf("%s: %d robots, nv=%d, SIMD width %d doubles, %d thread(s)\n", name.c_str(),
            robots, nv, simd::native_width_v<double>, threads);

        // ---- results, checked against the scalar algorithms
        // ---------------------------------------------
        BatchState<double> result(model, robots);
        Vec M(static_cast<std::size_t>(nv) * nv * robots),
            J(static_cast<std::size_t>(6) * nv * robots);
        simd::rnea(model, batch); // tau = RNEA(q, v, a) for every robot
        batch.download_tau(result);
        simd::crba(model, batch, M.data()); // mass matrices, row-major, one per robot
        simd::frame_jacobian(model, batch, frame); // Jacobians (in the local frame) of one frame
        batch.download_jacobian(J);

        Workspace<double> workspace(model);
        Report report;
        double worst = 0;
        for (const int sample : { 0, robots / 2, robots - 1 }) {
            const Reference reference = scalar_reference(model, workspace, state, sample, frame);
            worst = std::max(worst, worst_error(reference, result.tau, M, J, sample));
        }
        report.small(
            worst, 1e-9, "RNEA, CRBA and Jacobian of 3 sample robots match the scalar algorithms");

        // ABA is the inverse of RNEA: feeding the torques back must give the accelerations we
        // started from.
        simd::aba(model, batch); // reads the batch's q, v and the tau just computed
        batch.download_accelerations(result);
        double roundtrip = 0;
        for (int c = 0; c < nv; ++c) {
            for (int r = 0; r < robots; ++r) {
                roundtrip = std::max(roundtrip, std::abs(result.a_of(r)[c] - state.a_of(r)[c]));
            }
        }
        report.small(roundtrip, 1e-7, "ABA(RNEA(a)) = a for every robot");

        // ---- speed: the batch against a loop of scalar calls
        // ---------------------------------------------
        const int scalar_robots = std::min(robots, 256);
        Vec q(model.nq()), v(nv), a(nv), tau(nv);
        const auto scalar_loop = [&] {
            for (int robot_index = 0; robot_index < scalar_robots; ++robot_index) {
                for (int c = 0; c < model.nq(); ++c) {
                    q[c] = state.q_of(robot_index)[c];
                }
                for (int c = 0; c < nv; ++c) {
                    v[c] = state.v_of(robot_index)[c];
                    a[c] = state.a_of(robot_index)[c];
                }
                rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
            }
        };
        const double scalar_us = microseconds(repetitions, scalar_loop) / scalar_robots;
        const double batch_us
            = microseconds(repetitions, [&] { simd::rnea(model, batch); }) / robots;
        const double aba_us = microseconds(repetitions, [&] { simd::aba(model, batch); }) / robots;
        std::printf(
            "RNEA per robot: scalar %.3f us, SIMD batch %.3f us (%.1fx); ABA per robot: %.3f us\n",
            scalar_us, batch_us, scalar_us / batch_us, aba_us);
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
