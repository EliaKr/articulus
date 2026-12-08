// A control loop on many robots at once, on the CPU, four ways: from copying the state into and out
// of a SIMD batch at every step to not copying anything. Every step, the application computes the
// torques (a damping controller, tau = -kd v), the library computes the accelerations (ABA), and
// the state advances by one semi-implicit Euler step. The four ways give the same trajectories;
// they differ in how many times the state is copied.
#include "batch_workload.hpp"

#include <articulus/algorithm/simd/step.hpp>
#include <articulus/simd.hpp>

using namespace articulus;
using namespace articulus::examples;

namespace
{
    // The application's own work: tau = -kd v for every robot, on robot-major arrays.
    void damping_controller(const double* v, double* tau, std::size_t size, double kd)
    {
        for (std::size_t i = 0; i < size; ++i) {
            tau[i] = -kd * v[i];
        }
    }

    // v += dt a, the velocity half of the semi-implicit Euler step.
    void update_velocity(double* v, const double* a, std::size_t size, double dt)
    {
        for (std::size_t i = 0; i < size; ++i) {
            v[i] += dt * a[i];
        }
    }

    double largest_difference(const Vec& x, const Vec& y)
    {
        double worst = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            worst = std::max(worst, std::abs(x[i] - y[i]));
        }
        return worst;
    }
}

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 04_zero_copy_batched_rollouts [--robot go2|a1|g1|talos|panda] [--robots 1024] "
            "[--threads "
            "0]\n"
            "       [--steps 50] [--repetitions 5]");
        const std::string name = args.robot({ "go2", "a1", "g1", "talos", "panda" });
        const int robots = args.integer("robots", 1024);
        const int threads = args.integer("threads", 0); // 0: one per physical core
        const int steps = args.integer("steps", 50);
        const int repetitions = args.integer("repetitions", 5);
        args.finish();
        Robot robot = load_robot(name, name != "panda");
        const Model<double>& model = robot.model;
        const std::size_t nv_all = static_cast<std::size_t>(model.nv()) * robots;
        const double dt = 1e-3, kd = 2.0;
        const BatchState<double> start = random_states(model, robots, 1);
        std::printf("%s: %d robots, %d steps per run, threads %d (0: one per core)\n", name.c_str(),
            robots, steps, threads);

        // ---- 1. simd::Batch with copies: the application keeps its own state, and copies it into
        // the batch and back around every library call (upload_* and download_* are memory copies).
        BatchState<double> app = start;
        simd::Batch<double> batch(model, robots, threads);
        const auto copies = [&] {
            for (int step = 0; step < steps; ++step) {
                damping_controller(app.v.data(), app.tau.data(), nv_all, kd);
                batch.upload_state(app); // q, v, a: copy in
                batch.upload_tau(app); // tau: copy in
                simd::aba(model, batch);
                batch.download_accelerations(app); // a: copy out
                update_velocity(app.v.data(), app.a.data(), nv_all, dt);
                batch.upload_state(app); // q, v, a: copy in again
                simd::integrate(model, batch, dt); // q <- integrate(q, v, dt), in the batch
                batch.download_state(app); // q, v, a: copy out
            }
        };

        // ---- 2. simd::Batch as the application's state: read and write its arrays in place.
        simd::Batch<double> resident(model, robots, threads);
        const auto in_batch = [&] {
            for (int step = 0; step < steps; ++step) {
                damping_controller(resident.v_data(), resident.tau_data(), nv_all, kd);
                simd::aba(model, resident); // reads q, v, tau and writes a, all in the batch
                update_velocity(resident.v_data(), resident.a_data(), nv_all, dt);
                simd::integrate(model, resident, dt);
            }
        };

        // --8<-- [start:zero_copy]
        // ---- 3. simd::BatchView over the application's own state: borrowed, never copied.
        BatchState<double> app_view = start;
        simd::Workspace<double> workspace(model, robots, threads);
        simd::BatchView<double> view(model, workspace, app_view);
        const auto borrowed = [&] {
            for (int step = 0; step < steps; ++step) {
                damping_controller(app_view.v.data(), app_view.tau.data(), nv_all, kd);
                simd::aba(model, view); // reads app_view.q, .v, .tau and writes app_view.a
                update_velocity(app_view.v.data(), app_view.a.data(), nv_all, dt);
                simd::integrate(model, view, dt);
            }
        };

        // ---- 4. The Workspace overloads on the application's pointers, with the whole step fused:
        // simd::step computes ABA and the Euler step in one pass, writing q and v in place.
        BatchState<double> app_fused = start;
        const auto fused = [&] {
            for (int step = 0; step < steps; ++step) {
                damping_controller(app_fused.v.data(), app_fused.tau.data(), nv_all, kd);
                simd::step(model, workspace, app_fused.q.data(), app_fused.v.data(),
                    app_fused.tau.data(), dt, app_fused.q.data(), app_fused.v.data());
            }
        };
        // --8<-- [end:zero_copy]

        // ---- the same trajectories, whichever way
        // ---------------------------------------------
        resident.upload_state(start); // the only copy of way 2: its initial state
        copies();
        in_batch();
        borrowed();
        fused();
        BatchState<double> from_batch(model, robots);
        resident.download_state(from_batch); // to compare it; not part of the loop
        Report report;
        report.small(std::max(largest_difference(app.q, from_batch.q),
                         largest_difference(app.v, from_batch.v)),
            1e-12, "the batch's own arrays give the trajectory of the copies");
        report.small(
            std::max(largest_difference(app.q, app_view.q), largest_difference(app.v, app_view.v)),
            1e-12, "a BatchView over the application's state gives the same trajectory");
        report.small(std::max(largest_difference(app.q, app_fused.q),
                         largest_difference(app.v, app_fused.v)),
            1e-10, "the fused in-place step gives the same trajectory");

        // ---- speed: microseconds per step for the whole batch
        // ---------------------------------------------
        const double copies_us = microseconds(repetitions, copies) / steps;
        const double in_batch_us = microseconds(repetitions, in_batch) / steps;
        const double borrowed_us = microseconds(repetitions, borrowed) / steps;
        const double fused_us = microseconds(repetitions, fused) / steps;
        std::printf("per step, %d robots:\n", robots);
        std::printf(
            "  1. Batch, upload/download     %9.1f us  (4 state copies per step)\n", copies_us);
        std::printf("  2. Batch's own arrays         %9.1f us  (no copy)\n", in_batch_us);
        std::printf("  3. BatchView, your arrays     %9.1f us  (no copy)\n", borrowed_us);
        std::printf("  4. Workspace, fused step      %9.1f us  (no copy, one pass)\n", fused_us);
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
