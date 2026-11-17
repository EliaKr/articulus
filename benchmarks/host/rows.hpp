#pragma once

// The rows every per-robot dense algorithm (RNEA, ABA, CRBA and their derivatives) gets:
//
//   CPU           one robot, scalar; "compute" and "end-to-end" (inputs copied in first)
//   SIMD          every robot, batched on --threads workers (SIMD-<N>T with several);
//                 "compute" and "end-to-end" (upload, compute, download)
//   CPU-<N>T      with several --threads: every robot through the scalar algorithm on that many
//                 workers, each with its own workspace; "compute" only
//
// Every row's checksum is robot 0's whole output, so all of them report the same value.

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/report.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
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
            scalar(
                worker, work.q.data(), work.v.data(), work.a.data(), work.tau.data(), out.data());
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

    // Robots per job of the loops over a batch: a SIMD pack's worth, so that the workers take
    // work as often as the SIMD backend's do.
    inline constexpr int loop_chunk = 4;

    // `job(robot, worker)` for every robot of the batch on `pool`, loop_chunk robots per job.
    template <class Job>
    void for_each_loop_robot(articulus::simd::detail::ThreadPool& pool, int robots, Job&& job)
    {
        pool.parallel_for((robots + loop_chunk - 1) / loop_chunk, [&](int chunk, int worker) {
            const int last = std::min(robots, (chunk + 1) * loop_chunk);
            for (int robot = chunk * loop_chunk; robot < last; ++robot) {
                job(robot, worker);
            }
        });
    }

    // The CPU-<N>T row: `scalar` (as for scalar_rows) for every robot of the batch, each with its
    // own inputs, writing `output_size` entries to its own slot of a robot-major output.
    template <class T, class Scalar>
    void scalar_loop_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, std::size_t output_size, Scalar&& scalar)
    {
        if (!report().wants(algorithm) || !report().wants_backend("CPU-loop")) {
            return;
        }
        const int robots = options.robots;
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const RobotInputs<T> in = pack_robots(model, state, robots);
        std::vector<T> out(output_size * static_cast<std::size_t>(robots));
        articulus::simd::detail::ThreadPool pool(report().threads());
        std::vector<std::unique_ptr<ScalarWorker<T>>> workers;
        for (int worker = 0; worker < pool.thread_count(); ++worker) {
            workers.push_back(std::make_unique<ScalarWorker<T>>(model));
        }
        host_row(
            options, "CPU-loop", robots, "compute", algorithm,
            [&] {
                for_each_loop_robot(pool, robots, [&](int robot, int worker) {
                    const std::size_t r = static_cast<std::size_t>(robot);
                    scalar(*workers[static_cast<std::size_t>(worker)], in.q.data() + r * nq,
                        in.v.data() + r * nv, in.a.data() + r * nv, in.tau.data() + r * nv,
                        out.data() + r * output_size);
                });
            },
            [&] { return checksum_entries(out.data(), output_size); });
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    // The Pinocchio-<N>T row: `compute(data, inputs)` for every robot of the batch, each with
    // its own inputs, on --threads workers that each own a pinocchio::Data; `store(data, out)`
    // then copies the robot's `output_size` results to its own slot of a robot-major batch
    // array, as the CPU-<N>T row writes them. The checksum is `checksum(data)` after robot 0.
    template <class Compute, class Store, class Checksum>
    void pinocchio_loop_row(const Options& options, const Model<double>& model,
        const pinocchio::Model& pin_model, const BatchState<double>& state,
        std::string_view algorithm, std::size_t output_size, Compute&& compute, Store&& store,
        Checksum&& checksum)
    {
        if (!report().wants(algorithm) || !report().wants_backend("Pinocchio-loop")) {
            return;
        }
        const int robots = options.robots;
        std::vector<PinocchioInputs> inputs;
        inputs.reserve(static_cast<std::size_t>(robots));
        for (int robot = 0; robot < robots; ++robot) {
            inputs.push_back(pinocchio_inputs(model, pin_model, state, robot));
        }
        std::vector<double> out(output_size * static_cast<std::size_t>(robots));
        articulus::simd::detail::ThreadPool pool(report().threads());
        std::vector<pinocchio::Data, Eigen::aligned_allocator<pinocchio::Data>> data(
            static_cast<std::size_t>(pool.thread_count()), pinocchio::Data(pin_model));
        host_row(
            options, "Pinocchio-loop", robots, "compute", algorithm,
            [&] {
                for_each_loop_robot(pool, robots, [&](int robot, int worker) {
                    pinocchio::Data& d = data[static_cast<std::size_t>(worker)];
                    compute(d, inputs[static_cast<std::size_t>(robot)]);
                    store(d, out.data() + static_cast<std::size_t>(robot) * output_size);
                });
            },
            [&] {
                compute(data[0], inputs[0]);
                return checksum(data[0]);
            });
    }
#endif

    // `compute(view, workspace, work)` runs the batched algorithm on the robot-major
    // state `work` (a copy of `state`, so an algorithm that writes its output into the
    // state does not change the next algorithm's inputs) and returns its robot-major
    // output. `end_to_end(batch, destination)` runs it on a Batch whose state was just
    // uploaded and returns the downloaded output. An output of `parts` arrays one after the
    // other (each `output_size / parts` values per robot) checks robot 0's block of each.
    template <class T, int Width, class Compute, class EndToEnd>
    void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, unsigned inputs, std::size_t output_size, Compute&& compute,
        EndToEnd&& end_to_end, std::size_t parts = 1)
    {
        if (!report().wants(algorithm) || !report().wants_backend("SIMD")) {
            return;
        }
        const int robots = options.robots;
        const std::size_t part = output_size / parts;
        BatchState<T> work = state;
        const T* output = nullptr;
        const auto checksum = [&] {
            double sum = 0.0;
            for (std::size_t index = 0; index < parts; ++index) {
                sum += checksum_entries(output + index * part * robots, part);
            }
            return sum;
        };
        articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
        apply_parameter_mode(options, model, robots, workspace);
        articulus::simd::BatchView<T, Width> view(model, workspace, work);
        host_row(
            options, "SIMD", robots, "compute", algorithm,
            [&] { output = compute(view, workspace, work); },
            checksum);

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
            checksum);
    }

} // namespace articulus::benchmarks
