#pragma once

// The rows every per-robot dense algorithm (RNEA, ABA, CRBA and their derivatives) gets:
//
//   CPU           one robot, scalar; "compute" and "end-to-end" (inputs copied in first)
//   SIMD          every robot, batched on --threads workers (SIMD-<N>T with several);
//                 "compute" and "end-to-end" (upload, compute, download)
//
// Every row's checksum is robot 0's whole output, so all of them report the same value.

#include "../support/models.hpp"
#include "../support/report.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    // Which of (q, v, a, tau) an algorithm reads: copied in by the CPU end-to-end row and
    // uploaded by the SIMD end-to-end row.
    enum InputMask : unsigned
    {
        uses_q = 1,
        uses_v = 2,
        uses_a = 4,
        uses_tau = 8,
    };

    template <class T> struct ScalarWorker
    {
        explicit ScalarWorker(const Model<T>& model) : workspace(model), derivatives(model) { }

        Workspace<T> workspace;
        DerivativeWorkspace<T> derivatives;
    };

    // `scalar(worker, q, v, a, tau, out)` runs the algorithm for one robot, writing
    // `output_size` entries to `out`.
    template <class T, class Scalar>
    void scalar_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, unsigned inputs, std::size_t output_size, Scalar&& scalar)
    {
        if (!report().wants(algorithm) || !report().wants_backend("CPU")) {
            return;
        }
        ScalarWorker<T> worker(model);
        const RobotInputs<T> input = first_robot(model, state);
        RobotInputs<T> work = input;
        std::vector<T> out(output_size);
        const auto call = [&] {
            scalar(worker, work.q.data(), work.v.data(), work.a.data(), work.tau.data(),
                out.data());
        };
        host_rows(
            options, "CPU", 1, algorithm, call,
            [&] {
                if (inputs & uses_q) {
                    std::copy(input.q.begin(), input.q.end(), work.q.begin());
                }
                if (inputs & uses_v) {
                    std::copy(input.v.begin(), input.v.end(), work.v.begin());
                }
                if (inputs & uses_a) {
                    std::copy(input.a.begin(), input.a.end(), work.a.begin());
                }
                if (inputs & uses_tau) {
                    std::copy(input.tau.begin(), input.tau.end(), work.tau.begin());
                }
                call();
            },
            [&] { return checksum_all(out); });
    }

    // `compute(view, workspace, work)` runs the batched algorithm on the robot-fastest
    // state `work` (a copy of `state`, so an algorithm that writes its output into the
    // state does not change the next algorithm's inputs) and returns its robot-fastest
    // output. `end_to_end(batch, destination)` runs it on a Batch whose state was just
    // uploaded and returns the downloaded output.
    template <class T, int Width, class Compute, class EndToEnd>
    void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, unsigned inputs, std::size_t output_size, Compute&& compute,
        EndToEnd&& end_to_end)
    {
        if (!report().wants(algorithm) || !report().wants_backend("SIMD")) {
            return;
        }
        const int robots = options.robots;
        const std::size_t stride = static_cast<std::size_t>(robots);
        BatchState<T> work = state;
        articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
        apply_parameter_mode(options, model, robots, workspace);
        articulus::simd::BatchView<T, Width> view(model, workspace, work);
        const T* output = nullptr;
        host_row(
            options, "SIMD", robots, "compute", algorithm,
            [&] { output = compute(view, workspace, work); },
            [&] { return checksum_entries(output, output_size, stride); });

        BatchState<T> destination(model, robots);
        articulus::simd::Batch<T, Width> batch(model, robots, options.threads);
        apply_parameter_mode(options, model, robots, batch.workspace());
        host_row(
            options, "SIMD", robots, "end-to-end", algorithm,
            [&] {
                batch.upload_state(state);
                if (inputs & uses_tau) {
                    batch.upload_tau(state);
                }
                output = end_to_end(batch, destination);
            },
            [&] { return checksum_entries(output, output_size, stride); });
    }

} // namespace articulus::benchmarks
