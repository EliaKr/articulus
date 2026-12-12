// A control loop on many robots at once, on the GPU, three ways: with the state copied between host
// and device at every step, with the state kept in the batch's own device arrays, and with the
// state in device arrays of the application's own, bound to the batch. Every step, the controller
// computes the torques (a damping controller, tau = -kd v), and cuda::step computes ABA and one
// semi-implicit Euler step. The three ways give the same trajectories; they differ in what crosses
// the PCIe bus, and in who owns the memory.
#include "batch_workload.hpp"

#include <articulus/algorithm/cuda/step.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

using namespace articulus;
using namespace articulus::examples;

namespace
{
    // The application's own work, on the device: tau = -kd v.
    __global__ void damping_controller(const double* v, double* tau, std::size_t size, double kd)
    {
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < size) {
            tau[i] = -kd * v[i];
        }
    }

    void launch_controller(const double* v, double* tau, std::size_t size, double kd)
    {
        const unsigned blocks = static_cast<unsigned>((size + 255) / 256);
        damping_controller<<<blocks, 256>>>(v, tau, size, kd);
    }

    void check(cudaError_t status)
    {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA failed: ") + cudaGetErrorString(status));
        }
    }

    template <class T> struct DeviceBuffer
    {
        T* data { nullptr };

        explicit DeviceBuffer(std::size_t count)
        {
            if (count > 0) {
                check(cudaMalloc(&data, sizeof(T) * count));
            }
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        ~DeviceBuffer()
        {
            if (data != nullptr) {
                cudaFree(data);
            }
        }

        T* get() const { return data; }
    };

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
            "Usage: 04_zero_copy_batched_rollouts_cuda [--robot go2|a1|g1|talos|panda] [--robots "
            "4096] [--steps 50] "
            "[--repetitions 5]");
        const std::string name = args.robot({ "go2", "a1", "g1", "talos", "panda" });
        const int robots = args.integer("robots", 4096);
        const int steps = args.integer("steps", 50);
        const int repetitions = args.integer("repetitions", 5);
        args.finish();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("no CUDA device available: skipping\n");
            return EXIT_SUCCESS;
        }
        Robot robot = load_robot(name, name != "panda");
        const Model<double>& model = robot.model;
        const std::size_t nq_all = static_cast<std::size_t>(model.nq()) * robots;
        const std::size_t nv_all = static_cast<std::size_t>(model.nv()) * robots;
        const double dt = 1e-3, kd = 2.0;
        const BatchState<double> start = random_states(model, robots, 1);
        cuda::DeviceModel<double> device_model(model);
        std::printf("%s: %d robots, %d steps per run, on the GPU\n", name.c_str(), robots, steps);

        // ---- 1. The state on the host: copy it to the device and back at every step.
        BatchState<double> app = start;
        cuda::Batch<double> host_batch(
            device_model, robots, cuda::LaunchConfig::automatic_config());
        const auto round_trips = [&] {
            for (int step = 0; step < steps; ++step) {
                for (std::size_t i = 0; i < nv_all; ++i) {
                    app.tau[i] = -kd * app.v[i]; // the controller, on the host
                }
                host_batch.upload_state(app); // host -> device: q, v, a
                host_batch.upload_tau(app); // host -> device: tau
                cuda::step(device_model, host_batch, dt, host_batch.q_data(), host_batch.v_data());
                host_batch.download_state(app); // device -> host: q, v, a (synchronizes)
            }
        };

        // ---- 2. The state in the batch's own device arrays: q_data(), v_data(), tau_data(). The
        // controller is a kernel of yours that reads and writes them; nothing crosses the bus.
        cuda::Batch<double> resident(device_model, robots, cuda::LaunchConfig::automatic_config());
        const auto on_device = [&] {
            for (int step = 0; step < steps; ++step) {
                launch_controller(resident.v_data(), resident.tau_data(), nv_all, kd);
                cuda::step(device_model, resident, dt, resident.q_data(), resident.v_data());
            }
            check(cudaDeviceSynchronize());
        };

        // --8<-- [start:zero_copy]
        // ---- 3. The state in device arrays of the application (a simulator's, say), bound to the
        // batch: it reads and writes them in place.
        DeviceBuffer<double> q_device(nq_all), v_device(nv_all), tau_device(nv_all);
        cuda::Batch<double> bound(device_model, robots, cuda::LaunchConfig::automatic_config());
        bound.bind(cuda::BatchArray::q, q_device.get());
        bound.bind(cuda::BatchArray::v, v_device.get());
        bound.bind(cuda::BatchArray::tau, tau_device.get());
        const auto bound_arrays = [&] {
            for (int step = 0; step < steps; ++step) {
                launch_controller(v_device.get(), tau_device.get(), nv_all, kd);
                bound.invalidate_body_state(); // the batch cannot see writes made by your kernels
                cuda::step(device_model, bound, dt, q_device.get(), v_device.get());
            }
            check(cudaDeviceSynchronize());
        };
        // --8<-- [end:zero_copy]

        // ---- the same trajectories, whichever way
        // ---------------------------------------------
        const auto reset = [&] {
            app = start;
            resident.upload_state(start); // the initial state: not part of the loop
            check(cudaMemcpy(
                q_device.get(), start.q.data(), sizeof(double) * nq_all, cudaMemcpyHostToDevice));
            check(cudaMemcpy(
                v_device.get(), start.v.data(), sizeof(double) * nv_all, cudaMemcpyHostToDevice));
        };
        reset();
        round_trips();
        on_device();
        bound_arrays();
        BatchState<double> from_resident(model, robots);
        resident.download_state(from_resident);
        Vec q_bound(nq_all), v_bound(nv_all);
        check(cudaMemcpy(
            q_bound.data(), q_device.get(), sizeof(double) * nq_all, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(
            v_bound.data(), v_device.get(), sizeof(double) * nv_all, cudaMemcpyDeviceToHost));
        Report report;
        report.small(std::max(largest_difference(app.q, from_resident.q),
                         largest_difference(app.v, from_resident.v)),
            1e-12, "the batch's own device arrays give the trajectory of the round trips");
        report.small(
            std::max(largest_difference(app.q, q_bound), largest_difference(app.v, v_bound)), 1e-12,
            "bound device arrays give the same trajectory");

        // ---- speed: microseconds per step for the whole batch
        // ---------------------------------------------
        const double round_trips_us = microseconds(repetitions, round_trips) / steps;
        const double on_device_us = microseconds(repetitions, on_device) / steps;
        const double bound_us = microseconds(repetitions, bound_arrays) / steps;
        std::printf("per step, %d robots:\n", robots);
        std::printf(
            "  1. host state, round trips    %9.1f us  (q, v, a, tau over the bus, a sync)\n",
            round_trips_us);
        std::printf("  2. the batch's device arrays  %9.1f us  (no copy)\n", on_device_us);
        std::printf("  3. your device arrays, bound  %9.1f us  (no copy)\n", bound_us);
        bound.unbind_all();
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
