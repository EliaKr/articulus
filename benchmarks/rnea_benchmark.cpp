#include "benchmark_model.hpp"

#include <articulus/simd.hpp>

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
#include <articulus/io/urdf.hpp>
#endif

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <Eigen/Core>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#endif

#include <algorithm>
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
        int robots { 32 };
        int warmup { 100 };
        int iterations { 2000 };
        std::string model { "all" };
        bool merge_fixed_joints { true };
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
                if (options.model != "chain" && options.model != "go2" && options.model != "all") {
                    throw std::invalid_argument("--model must be chain, go2, or all");
                }
            } else if (argument == "--merge-fixed" && index + 1 < argc) {
                options.merge_fixed_joints = parse_bool(argv[++index], "--merge-fixed");
            } else if (argument == "--help") {
                std::cout << "Options: --model chain|go2|all --robots N --warmup N "
                             "--iterations N --merge-fixed on|off\n";
                std::exit(EXIT_SUCCESS);
            } else {
                throw std::invalid_argument("unknown or incomplete benchmark option");
            }
        }
        return options;
    }

    template <class Function>
    double time_host(Function&& function, int warmup, int iterations, double& checksum)
    {
        for (int iteration = 0; iteration < warmup; ++iteration) {
            checksum += function();
        }
        checksum = 0.0;
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < iterations; ++iteration) {
            checksum += function();
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e9
            / iterations;
    }

    void print_result(const char* backend, int robots, const char* mode, const char* algorithm,
        double ns_per_batch, double checksum)
    {
        std::cout << std::left << std::setw(8) << backend << std::right << std::setw(8) << robots
                  << "  " << std::setw(10) << algorithm << "  " << std::setw(13) << mode << "  "
                  << std::fixed << std::setprecision(2) << std::setw(14) << ns_per_batch
                  << " ns/batch  " << std::setw(14) << ns_per_batch / robots
                  << " ns/robot  checksum=" << checksum << '\n';
    }

    template <class T> void benchmark_cpu(const Options& options, const articulus::Model<T>& model)
    {
        articulus::Workspace<T> workspace(model);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(model.nv()));
        std::vector<T> a(static_cast<std::size_t>(model.nv()));
        std::vector<T> tau(static_cast<std::size_t>(model.nv()));
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state);
        const std::vector<T> input_tau = state.tau;
        std::copy(state.q.begin(), state.q.end(), q.begin());
        std::copy(state.v.begin(), state.v.end(), v.begin());
        std::copy(state.a.begin(), state.a.end(), a.begin());
        std::copy(input_tau.begin(), input_tau.end(), tau.begin());

        double checksum = 0.0;
        const double rnea_compute = time_host(
            [&] {
                articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
                return static_cast<double>(tau.empty() ? T(0) : tau[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("CPU", 1, "compute", "RNEA", rnea_compute, checksum);

        const double rnea_end_to_end = time_host(
            [&] {
                std::copy(state.q.begin(), state.q.end(), q.begin());
                std::copy(state.v.begin(), state.v.end(), v.begin());
                std::copy(state.a.begin(), state.a.end(), a.begin());
                articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
                std::copy(tau.begin(), tau.end(), state.tau.begin());
                return static_cast<double>(state.tau.empty() ? T(0) : state.tau[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("CPU", 1, "end-to-end", "RNEA", rnea_end_to_end, checksum);

        std::copy(input_tau.begin(), input_tau.end(), tau.begin());
        const double aba_compute = time_host(
            [&] {
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
                return static_cast<double>(a.empty() ? T(0) : a[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("CPU", 1, "compute", "ABA", aba_compute, checksum);

        const double aba_end_to_end = time_host(
            [&] {
                std::copy(state.q.begin(), state.q.end(), q.begin());
                std::copy(state.v.begin(), state.v.end(), v.begin());
                std::copy(input_tau.begin(), input_tau.end(), tau.begin());
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
                std::copy(a.begin(), a.end(), state.a.begin());
                return static_cast<double>(state.a.empty() ? T(0) : state.a[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("CPU", 1, "end-to-end", "ABA", aba_end_to_end, checksum);
    }

    template <class T, int Width>
    void benchmark_simd(const Options& options, const articulus::Model<T>& model)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::BatchState<T> destination(model, options.robots);
        articulus::benchmarks::fill_state(model, source);
        articulus::simd::Batch<T, Width> batch(model, options.robots);
        batch.upload_state(source);

        double checksum = 0.0;
        const double rnea_compute = time_host(
            [&] {
                articulus::simd::rnea(model, batch);
                return static_cast<double>(batch.tau_data()[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("SIMD", options.robots, "compute", "RNEA", rnea_compute, checksum);

        const double rnea_end_to_end = time_host(
            [&] {
                batch.upload_state(source);
                articulus::simd::rnea(model, batch);
                batch.download_tau(destination);
                return static_cast<double>(destination.tau[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("SIMD", options.robots, "end-to-end", "RNEA", rnea_end_to_end, checksum);

        batch.upload_tau(source);
        const double aba_compute = time_host(
            [&] {
                articulus::simd::aba(model, batch);
                return static_cast<double>(batch.a_data()[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("SIMD", options.robots, "compute", "ABA", aba_compute, checksum);

        const double aba_end_to_end = time_host(
            [&] {
                batch.upload_state(source);
                batch.upload_tau(source);
                articulus::simd::aba(model, batch);
                batch.download_accelerations(destination);
                return static_cast<double>(destination.a[0]);
            },
            options.warmup, options.iterations, checksum);
        print_result("SIMD", options.robots, "end-to-end", "ABA", aba_end_to_end, checksum);
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    void benchmark_pinocchio(
        const Options& options, const articulus::Model<double>& articulus_model)
    {
        pinocchio::Model pinocchio_model;
        pinocchio::urdf::buildModel(
            std::string(ARTICULUS_BENCHMARK_GO2_URDF_PATH), pinocchio_model);
        pinocchio_model.gravity = Eigen::Vector3d(0.0, 0.0, -9.81);
        if (pinocchio_model.nq != articulus_model.nq()
            || pinocchio_model.nv != articulus_model.nv()) {
            throw std::runtime_error("Go2 Pinocchio and Articulus dimensions differ");
        }

        std::cout << "\nPinocchio Go2 (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend   robots    algorithm           mode       time\n";

        pinocchio::Data data(pinocchio_model);
        articulus::BatchState<double> source(articulus_model, 1);
        articulus::benchmarks::fill_state(articulus_model, source);
        Eigen::VectorXd q(pinocchio_model.nq);
        Eigen::VectorXd v(pinocchio_model.nv);
        Eigen::VectorXd a(pinocchio_model.nv);
        Eigen::VectorXd tau(pinocchio_model.nv);
        for (int coordinate = 0; coordinate < pinocchio_model.nq; ++coordinate) {
            q[coordinate] = source.q[coordinate];
        }
        for (int coordinate = 0; coordinate < pinocchio_model.nv; ++coordinate) {
            v[coordinate] = source.v[coordinate];
            a[coordinate] = source.a[coordinate];
            tau[coordinate] = source.tau[coordinate];
        }

        double checksum = 0.0;
        const double rnea_compute
            = time_host([&] { return pinocchio::rnea(pinocchio_model, data, q, v, a)[0]; },
                options.warmup, options.iterations, checksum);
        print_result("Pinocchio", 1, "compute", "RNEA", rnea_compute, checksum);

        const double aba_compute
            = time_host([&] { return pinocchio::aba(pinocchio_model, data, q, v, tau)[0]; },
                options.warmup, options.iterations, checksum);
        print_result("Pinocchio", 1, "compute", "ABA", aba_compute, checksum);
    }
#endif

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        const auto run_case = [&](const char* label, const articulus::Model<double>& model) {
            std::cout << "\n"
                      << label << " (" << model.nv() << " DoF, " << model.num_bodies()
                      << " bodies)\n"
                      << "backend   robots    algorithm           mode       time\n";
            benchmark_cpu(options, model);
            benchmark_simd<double, articulus::simd::native_width_v<double>>(options, model);
        };

        if (options.model == "chain" || options.model == "all") {
            const auto model = articulus::benchmarks::make_chain_model<double>();
            run_case("Articulus chain", model);
        }

        if (options.model == "go2" || options.model == "all") {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            articulus::urdf::UrdfOptions urdf_options;
            urdf_options.merge_fixed_joints = options.merge_fixed_joints;
            const auto model = articulus::urdf::load_file(
                std::string(ARTICULUS_BENCHMARK_GO2_URDF_PATH), urdf_options);
            run_case("Articulus Go2", model);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            benchmark_pinocchio(options, model);
#endif
#else
            if (options.model == "go2") {
                throw std::runtime_error(
                    "Go2 benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
            }
            std::cout << "\nGo2 benchmark unavailable (ARTICULUS_BUILD_URDF=OFF)\n";
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
