#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

    struct Options
    {
        int robots { 4096 };
        int warmup { 100 };
        int iterations { 1000 };
        std::string model { "all" };
        std::string pose { "standing" };
        bool merge_fixed_joints { true };
        bool free_floating_base { false };
        int threads_per_block { articulus::cuda::LaunchConfig::automatic };
    };

    int parse_positive(const char* value, const char* name)
    {
        const int result = std::atoi(value);
        if (result <= 0) {
            throw std::invalid_argument(std::string(name) + " must be positive");
        }
        return result;
    }

    bool parse_bool(const char* value, const char* name)
    {
        const std::string result(value);
        if (result == "on" || result == "true" || result == "1") {
            return true;
        }
        if (result == "off" || result == "false" || result == "0") {
            return false;
        }
        throw std::invalid_argument(std::string(name) + " must be on or off");
    }

    Options parse_options(int argc, char** argv)
    {
        Options options;
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--robots" && index + 1 < argc) {
                options.robots = parse_positive(argv[++index], "--robots");
            } else if (argument == "--warmup" && index + 1 < argc) {
                options.warmup = parse_positive(argv[++index], "--warmup");
            } else if (argument == "--iterations" && index + 1 < argc) {
                options.iterations = parse_positive(argv[++index], "--iterations");
            } else if (argument == "--model" && index + 1 < argc) {
                options.model = argv[++index];
                if (options.model != "arm" && options.model != "chain" && options.model != "go2"
                    && options.model != "a1" && options.model != "g1" && options.model != "panda"
                    && options.model != "talos" && options.model != "all") {
                    throw std::invalid_argument(
                        "--model must be arm, a1, g1, go2, panda, talos, or all");
                }
            } else if (argument == "--pose" && index + 1 < argc) {
                options.pose = argv[++index];
                if (options.pose != "neutral" && options.pose != "standing"
                    && options.pose != "crouched" && options.pose != "all") {
                    throw std::invalid_argument(
                        "--pose must be neutral, standing, crouched, or all");
                }
            } else if (argument == "--merge-fixed" && index + 1 < argc) {
                options.merge_fixed_joints = parse_bool(argv[++index], "--merge-fixed");
            } else if (argument == "--free-floating-base" && index + 1 < argc) {
                options.free_floating_base = parse_bool(argv[++index], "--free-floating-base");
            } else if (argument == "--threads" && index + 1 < argc) {
                options.threads_per_block = parse_positive(argv[++index], "--threads");
            } else if (argument == "--help") {
                std::cout << "Options: --model arm|a1|g1|go2|panda|talos|all "
                             "--pose neutral|standing|crouched|all --robots N --warmup N "
                             "--iterations N --merge-fixed on|off "
                             "--free-floating-base on|off --threads N\n";
                std::exit(EXIT_SUCCESS);
            } else {
                throw std::invalid_argument("unknown or incomplete benchmark option");
            }
        }
        return options;
    }

    template <class Function> double time_cuda(Function&& function, int warmup, int iterations)
    {
        for (int iteration = 0; iteration < warmup; ++iteration) {
            function();
        }
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA benchmark warmup");
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        articulus::cuda::detail::check(cudaEventCreate(&start), "cudaEventCreate start");
        articulus::cuda::detail::check(cudaEventCreate(&stop), "cudaEventCreate stop");
        articulus::cuda::detail::check(cudaEventRecord(start), "cudaEventRecord start");
        for (int iteration = 0; iteration < iterations; ++iteration) {
            function();
        }
        articulus::cuda::detail::check(cudaEventRecord(stop), "cudaEventRecord stop");
        articulus::cuda::detail::check(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
        float milliseconds = 0.0F;
        articulus::cuda::detail::check(
            cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
        articulus::cuda::detail::check(cudaEventDestroy(start), "cudaEventDestroy start");
        articulus::cuda::detail::check(cudaEventDestroy(stop), "cudaEventDestroy stop");
        return static_cast<double>(milliseconds) * 1e6 / iterations;
    }

    template <class Function>
    double time_end_to_end(Function&& function, int warmup, int iterations)
    {
        for (int iteration = 0; iteration < warmup; ++iteration) {
            function();
        }
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < iterations; ++iteration) {
            function();
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e9
            / iterations;
    }

    void print_result(
        int robots, const char* mode, const char* algorithm, double ns_per_batch, double checksum)
    {
        std::cout << std::left << std::setw(8) << "CUDA" << std::right << std::setw(8) << robots
                  << "  " << std::setw(10) << algorithm << "  " << std::setw(13) << mode << "  "
                  << std::fixed << std::setprecision(2) << std::setw(14) << ns_per_batch
                  << " ns/batch  " << std::setw(14) << ns_per_batch / robots
                  << " ns/robot  checksum=" << checksum << '\n';
    }

    void benchmark_cuda_model(const Options& options, const char* label,
        const articulus::Model<double>& host_model, std::string_view pose)
    {
        articulus::cuda::DeviceModel<double> device_model(host_model);
        const articulus::cuda::LaunchConfig launch_config
            = options.threads_per_block == articulus::cuda::LaunchConfig::automatic
            ? articulus::cuda::LaunchConfig::automatic_config()
            : articulus::cuda::LaunchConfig { options.threads_per_block };
        articulus::cuda::Batch<double> batch(device_model, options.robots, launch_config);
        articulus::BatchState<double> source(host_model, options.robots);
        articulus::BatchState<double> destination(host_model, options.robots);
        articulus::benchmarks::fill_state(host_model, source, pose);
        batch.upload_state(source);
        batch.upload_tau(source);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA benchmark state upload");

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << host_model.nv() << " DoF, "
                  << host_model.num_bodies() << " bodies)\n"
                  << "runtime validation: " << (ARTICULUS_ENABLE_RUNTIME_VALIDATION ? "on" : "off")
                  << '\n'
                  << "backend   robots    algorithm           mode       time\n";

        double checksum = 0.0;
        const double rnea_compute = time_cuda([&] { articulus::cuda::rnea(device_model, batch); },
            options.warmup, options.iterations);
        batch.download_tau(destination);
        checksum = destination.tau.empty() ? 0.0 : destination.tau[0];
        print_result(options.robots, "compute", "RNEA", rnea_compute, checksum);

        const double rnea_end_to_end = time_end_to_end(
            [&] {
                batch.upload_state(source);
                articulus::cuda::rnea(device_model, batch);
                batch.download_tau(destination);
            },
            options.warmup, options.iterations);
        checksum = destination.tau.empty() ? 0.0 : destination.tau[0];
        print_result(options.robots, "end-to-end", "RNEA", rnea_end_to_end, checksum);

        const double aba_compute = time_cuda(
            [&] { articulus::cuda::aba(device_model, batch); }, options.warmup, options.iterations);
        batch.download_accelerations(destination);
        checksum = destination.a.empty() ? 0.0 : destination.a[0];
        print_result(options.robots, "compute", "ABA", aba_compute, checksum);

        const double aba_end_to_end = time_end_to_end(
            [&] {
                batch.upload_state(source);
                batch.upload_tau(source);
                articulus::cuda::aba(device_model, batch);
                batch.download_accelerations(destination);
            },
            options.warmup, options.iterations);
        checksum = destination.a.empty() ? 0.0 : destination.a[0];
        print_result(options.robots, "end-to-end", "ABA", aba_end_to_end, checksum);
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        using T = double;
        if (options.model == "arm" || options.model == "chain" || options.model == "all") {
            const auto host_model = articulus::benchmarks::make_arm_model<T>();
            for (const std::string_view pose :
                articulus::benchmarks::selected_poses(options.pose, false)) {
                benchmark_cuda_model(options, "Articulus 7-DoF arm", host_model, pose);
            }
        }

        for (const auto& asset : articulus::benchmarks::urdf_assets) {
            if (options.model != asset.name && options.model != "all") {
                continue;
            }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            const auto host_model = articulus::benchmarks::load_urdf_asset(
                asset, options.merge_fixed_joints, options.free_floating_base);
            const std::string label = "Articulus " + std::string(asset.name);
            for (const std::string_view pose :
                articulus::benchmarks::selected_poses(options.pose, asset.name == "go2")) {
                benchmark_cuda_model(options, label.c_str(), host_model, pose);
            }
#else
            if (options.model == asset.name) {
                throw std::runtime_error(
                    "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
            }
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
