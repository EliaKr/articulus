#pragma once

// The rows every per-robot dense algorithm (RNEA, ABA, CRBA and their derivatives) gets:
//
//   CPU           one robot, scalar
//   SIMD          every robot, batched on --threads workers (SIMD-<N>T with several), on a
//                 BatchView of the robot-major state (no copies)
//   CPU-<N>T      with several --threads: every robot through the scalar algorithm on that many
//                 workers, each with its own workspace
//
// Every host row is "compute" only: the inputs and outputs already live in host memory, so an
// "end-to-end" row would only time the copies of the simd::Batch API (CUDA has end-to-end rows).
//
// loop_row() is the CPU-<N>T / Pinocchio-<N>T timing every family uses, with whatever state its
// workers need (kinematics, Jacobians, COM, contacts and centroidal rows call it directly).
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
#include <initializer_list>
#include <memory>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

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
        std::string_view algorithm, std::size_t output_size, Scalar&& scalar)
    {
        if (!report().wants(algorithm) || !report().wants_backend("CPU")) {
            return;
        }
        ScalarWorker<T> worker(model);
        RobotInputs<T> work = first_robot(model, state);
        std::vector<T> out(output_size);
        host_row(
            options, "CPU", 1, "compute", algorithm,
            [&] {
                scalar(worker, work.q.data(), work.v.data(), work.a.data(), work.tau.data(),
                    out.data());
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

    // Whether the batched loop rows of `backend` ("CPU-loop" or "Pinocchio-loop") run in this
    // process: families check it before allocating a whole batch's worth of loop state.
    inline bool wants_loops(std::string_view backend) { return report().wants_backend(backend); }

    // Whether the --filter selects any of `algorithms` (to skip building state only they use).
    inline bool wants_any(std::initializer_list<std::string_view> algorithms)
    {
        return std::any_of(algorithms.begin(), algorithms.end(),
            [](std::string_view algorithm) { return report().wants(algorithm); });
    }

    // The batched loop row of `backend` ("CPU-loop", reported as CPU-<N>T, or "Pinocchio-loop",
    // Pinocchio-<N>T): `job(worker, robot)` for every robot of the batch on --threads workers,
    // each owning the state `make_worker()` returns (a std::unique_ptr). The job writes robot
    // `robot`'s result to its own slot of a batch array (or, for a query on cached state, leaves
    // it in that robot's own cache), so nothing a worker computes is overwritten before the
    // call returns, as with the SIMD rows. "compute" only; `checksum()` reads robot 0's result
    // after timing.
    template <class MakeWorker, class Job, class Checksum>
    void loop_row(const Options& options, std::string_view backend, std::string_view algorithm,
        MakeWorker&& make_worker, Job&& job, Checksum&& checksum)
    {
        if (!report().wants(algorithm) || !report().wants_backend(backend)) {
            return;
        }
        const int robots = options.robots;
        articulus::simd::detail::ThreadPool pool(report().threads());
        std::vector<decltype(make_worker())> workers;
        for (int worker = 0; worker < pool.thread_count(); ++worker) {
            workers.push_back(make_worker());
        }
        host_row(
            options, backend, robots, "compute", algorithm,
            [&] {
                for_each_loop_robot(pool, robots, [&](int robot, int worker) {
                    job(*workers[static_cast<std::size_t>(worker)], robot);
                });
            },
            checksum);
    }

    // The CPU-<N>T row: `scalar` (as for scalar_rows) for every robot of the batch, each with its
    // own inputs, writing `output_size` entries to its own slot of a robot-major output.
    template <class T, class Scalar>
    void scalar_loop_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, std::size_t output_size, Scalar&& scalar)
    {
        if (!report().wants(algorithm) || !wants_loops("CPU-loop")) {
            return;
        }
        const int robots = options.robots;
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const RobotInputs<T> in = pack_robots(model, state, robots);
        std::vector<T> out(output_size * static_cast<std::size_t>(robots));
        loop_row(
            options, "CPU-loop", algorithm,
            [&] { return std::make_unique<ScalarWorker<T>>(model); },
            [&](ScalarWorker<T>& worker, int robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                scalar(worker, in.q.data() + r * nq, in.v.data() + r * nv, in.a.data() + r * nv,
                    in.tau.data() + r * nv, out.data() + r * output_size);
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
        if (!report().wants(algorithm) || !wants_loops("Pinocchio-loop")) {
            return;
        }
        const std::vector<PinocchioInputs> inputs
            = pinocchio_batch_inputs(model, pin_model, state, options.robots);
        std::vector<double> out(output_size * static_cast<std::size_t>(options.robots));
        loop_row(
            options, "Pinocchio-loop", algorithm,
            [&] { return std::make_unique<pinocchio::Data>(pin_model); },
            [&](pinocchio::Data& d, int robot) {
                compute(d, inputs[static_cast<std::size_t>(robot)]);
                store(d, out.data() + static_cast<std::size_t>(robot) * output_size);
            },
            [&] {
                pinocchio::Data d(pin_model);
                compute(d, inputs[0]);
                return checksum(d);
            });
    }
#endif

    // `compute(view, workspace, work)` runs the batched algorithm on the robot-major
    // state `work` (a copy of `state`, so an algorithm that writes its output into the
    // state does not change the next algorithm's inputs) and returns its robot-major
    // output. An output of `parts` arrays one after the other (each `output_size / parts`
    // values per robot) checks robot 0's block of each.
    template <class T, int Width, class Compute>
    void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
        std::string_view algorithm, std::size_t output_size, Compute&& compute,
        std::size_t parts = 1)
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
            [&] { output = compute(view, workspace, work); }, checksum);
    }

} // namespace articulus::benchmarks
