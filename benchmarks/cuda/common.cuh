#pragma once

// Shared pieces of the CUDA benchmark families: device timing, rows, and the per-model
// device state (model, batch and the uploaded inputs).
//
// "compute" rows time the kernels alone with CUDA events (inputs resident on the device);
// "end-to-end" rows time upload + kernels + download on the host clock. Every checksum
// downloads robot 0's output after timing, matching the host rows of the same algorithm.

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/report.hpp"
#include "../support/state.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <vector>

namespace articulus::benchmarks
{

    template <class T> constexpr std::string_view cuda_backend()
    {
        return std::is_same_v<T, float> ? "CUDA-f32" : "CUDA-f64";
    }

    inline void synchronize(const char* label)
    {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), label);
    }

    // Nanoseconds per call of `function` on the device clock: CUDA events around every sample
    // (see time_samples).
    template <class Function> double time_cuda(const Options& options, Function&& function)
    {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        articulus::cuda::detail::check(cudaEventCreate(&start), "cudaEventCreate start");
        articulus::cuda::detail::check(cudaEventCreate(&stop), "cudaEventCreate stop");
        const double ns = time_samples(options, [&](long long calls) {
            articulus::cuda::detail::check(cudaEventRecord(start), "cudaEventRecord start");
            for (long long call = 0; call < calls; ++call) {
                function();
            }
            articulus::cuda::detail::check(cudaEventRecord(stop), "cudaEventRecord stop");
            articulus::cuda::detail::check(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
            float milliseconds = 0.0F;
            articulus::cuda::detail::check(
                cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
            return static_cast<double>(milliseconds) * 1e-3;
        });
        articulus::cuda::detail::check(cudaEventDestroy(start), "cudaEventDestroy start");
        articulus::cuda::detail::check(cudaEventDestroy(stop), "cudaEventDestroy stop");
        return ns;
    }

    // time_cuda with an untimed `prepare()` enqueued before every call: CUDA events around each
    // call alone, read after the sample.
    template <class Prepare, class Function>
    double time_cuda_prepared(const Options& options, Prepare&& prepare, Function&& function)
    {
        std::vector<cudaEvent_t> events;
        const double ns = time_samples(options, [&](long long calls) {
            const std::size_t needed = 2 * static_cast<std::size_t>(calls);
            while (events.size() < needed) {
                cudaEvent_t event = nullptr;
                articulus::cuda::detail::check(cudaEventCreate(&event), "cudaEventCreate");
                events.push_back(event);
            }
            for (std::size_t call = 0; call < needed; call += 2) {
                prepare();
                articulus::cuda::detail::check(cudaEventRecord(events[call]), "cudaEventRecord");
                function();
                articulus::cuda::detail::check(
                    cudaEventRecord(events[call + 1]), "cudaEventRecord");
            }
            articulus::cuda::detail::check(
                cudaEventSynchronize(events[needed - 1]), "cudaEventSynchronize");
            double seconds = 0.0;
            for (std::size_t call = 0; call < needed; call += 2) {
                float milliseconds = 0.0F;
                articulus::cuda::detail::check(
                    cudaEventElapsedTime(&milliseconds, events[call], events[call + 1]),
                    "cudaEventElapsedTime");
                seconds += static_cast<double>(milliseconds) * 1e-3;
            }
            return seconds;
        });
        for (cudaEvent_t event : events) {
            articulus::cuda::detail::check(cudaEventDestroy(event), "cudaEventDestroy");
        }
        return ns;
    }

    // Nanoseconds per call on the host clock, synchronized after every sample; `function` must
    // end with a synchronizing download.
    template <class Function> double time_end_to_end(const Options& options, Function&& function)
    {
        synchronize("CUDA benchmark end-to-end");
        return time_samples(options, [&](long long calls) {
            const auto start = std::chrono::steady_clock::now();
            for (long long call = 0; call < calls; ++call) {
                function();
            }
            synchronize("CUDA benchmark end-to-end");
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        });
    }

    // time_end_to_end with an untimed `prepare()` before every call, finished before the clock
    // starts.
    template <class Prepare, class Function>
    double time_end_to_end_prepared(const Options& options, Prepare&& prepare, Function&& function)
    {
        synchronize("CUDA benchmark end-to-end");
        return time_samples(options, [&](long long calls) {
            std::chrono::steady_clock::duration total { };
            for (long long call = 0; call < calls; ++call) {
                prepare();
                synchronize("CUDA benchmark end-to-end prepare");
                const auto start = std::chrono::steady_clock::now();
                function();
                synchronize("CUDA benchmark end-to-end");
                total += std::chrono::steady_clock::now() - start;
            }
            return std::chrono::duration<double>(total).count();
        });
    }

    template <class T, class Compute, class Checksum>
    void cuda_compute_row(
        const Options& options, std::string_view algorithm, Compute&& compute, Checksum&& checksum)
    {
        if (!report().wants(algorithm)) {
            return;
        }
        const double ns = time_cuda(options, compute);
        report().row(cuda_backend<T>(), options.robots, "compute", algorithm, ns, checksum());
    }

    template <class T, class EndToEnd, class Checksum>
    void cuda_end_to_end_row(const Options& options, std::string_view algorithm,
        EndToEnd&& end_to_end, Checksum&& checksum)
    {
        if (!report().wants(algorithm)) {
            return;
        }
        const double ns = time_end_to_end(options, end_to_end);
        report().row(cuda_backend<T>(), options.robots, "end-to-end", algorithm, ns, checksum());
    }

    template <class T, class Compute, class EndToEnd, class Checksum>
    void cuda_rows(const Options& options, std::string_view algorithm, Compute&& compute,
        EndToEnd&& end_to_end, Checksum&& checksum)
    {
        cuda_compute_row<T>(options, algorithm, compute, checksum);
        cuda_end_to_end_row<T>(options, algorithm, end_to_end, checksum);
    }

    // cuda_rows with an untimed `prepare()` before every call of either row.
    template <class T, class Prepare, class Compute, class EndToEnd, class Checksum>
    void cuda_rows_prepared(const Options& options, std::string_view algorithm, Prepare&& prepare,
        Compute&& compute, EndToEnd&& end_to_end, Checksum&& checksum)
    {
        if (!report().wants(algorithm)) {
            return;
        }
        double ns = time_cuda_prepared(options, prepare, compute);
        report().row(cuda_backend<T>(), options.robots, "compute", algorithm, ns, checksum());
        ns = time_end_to_end_prepared(options, prepare, end_to_end);
        report().row(cuda_backend<T>(), options.robots, "end-to-end", algorithm, ns, checksum());
    }

    inline articulus::cuda::LaunchConfig launch_config(const Options& options)
    {
        return options.threads_per_block == 0
            ? articulus::cuda::LaunchConfig::automatic_config()
            : articulus::cuda::LaunchConfig { options.threads_per_block };
    }

    // One model in precision T on the device, with the benchmark state uploaded.
    template <class T> struct DeviceSetup
    {
        DeviceSetup(
            const Options& options, const Model<double>& model_double, std::string_view pose) :
            model(model_double.template cast<T>()),
            device_model(model),
            batch(device_model, options.robots, launch_config(options)),
            state(make_state(model, options.robots, pose)),
            robots(options.robots),
            nv(static_cast<std::size_t>(model.nv()))
        {
            apply_parameter_mode(options, model, robots, batch);
            upload();
        }

        // Restores (q, v, a, tau) on the device: rnea() overwrites tau and aba() a.
        void upload()
        {
            batch.upload_state(state);
            batch.upload_tau(state);
            synchronize("CUDA benchmark state upload");
        }

        // Robot 0's `count` entries of a robot-major array.
        double robot0(const std::vector<T>& values, std::size_t count) const
        {
            return checksum_entries(values.data(), count);
        }

        Model<T> model;
        articulus::cuda::DeviceModel<T> device_model;
        articulus::cuda::Batch<T> batch;
        BatchState<T> state;
        int robots;
        std::size_t nv;
    };

    // Runs function(PrecisionTag, spec, model, targets, pose) for every precision, model and pose.
    template <class Function> void for_each_cuda_case(const Options& options, Function&& function)
    {
        for_each_precision(options, [&](auto tag) {
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model,
                    const KinematicsTargets& targets,
                    std::string_view pose) { function(tag, spec, model, targets, pose); });
        });
    }

} // namespace articulus::benchmarks
