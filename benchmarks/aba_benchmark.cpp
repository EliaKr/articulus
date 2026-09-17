#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"
#endif

#include <articulus/simd.hpp>

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
#include <articulus/io/urdf.hpp>
#endif

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace
{

    using articulus::benchmarks::BenchmarkOptions;

    template <class T>
    void benchmark_cpu_aba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(model.nv()));
        std::vector<T> a(static_cast<std::size_t>(model.nv()));
        std::vector<T> tau(static_cast<std::size_t>(model.nv()));
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state, pose);
        const std::vector<T> input_q = state.q;
        const std::vector<T> input_v = state.v;
        const std::vector<T> input_tau = state.tau;
        std::copy(input_q.begin(), input_q.end(), q.begin());
        std::copy(input_v.begin(), input_v.end(), v.begin());
        std::copy(input_tau.begin(), input_tau.end(), tau.begin());

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
                return static_cast<double>(a.empty() ? T(0) : a[0]);
            },
            options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result("CPU", 1, "compute", "ABA", compute, checksum);

        const double end_to_end = articulus::benchmarks::time_host(
            [&] {
                std::copy(input_q.begin(), input_q.end(), q.begin());
                std::copy(input_v.begin(), input_v.end(), v.begin());
                std::copy(input_tau.begin(), input_tau.end(), tau.begin());
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
                return static_cast<double>(a.empty() ? T(0) : a[0]);
            },
            options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result("CPU", 1, "end-to-end", "ABA", end_to_end, checksum);
    }

    template <class T, int Width>
    void benchmark_simd_aba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots);
        articulus::simd::BatchView<T, Width> view(model, workspace, source);

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba(model, view);
                return static_cast<double>(source.a[0]);
            },
            options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "ABA", compute, checksum);

        {
            articulus::BatchState<T> destination(model, options.robots);
            articulus::simd::Batch<T, Width> batch(model, options.robots);
            batch.upload_state(source);
            batch.upload_tau(source);
            const double end_to_end = articulus::benchmarks::time_host(
                [&] {
                    batch.upload_state(source);
                    batch.upload_tau(source);
                    articulus::simd::aba(model, batch);
                    batch.download_accelerations(destination);
                    return static_cast<double>(destination.a[0]);
                },
                options.warmup, options.iterations, checksum);
            articulus::benchmarks::print_result(
                "SIMD", options.robots, "end-to-end", "ABA", end_to_end, checksum);
        }
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    void benchmark_pinocchio_aba(const BenchmarkOptions& options, const char* label,
        const articulus::Model<double>& articulus_model, const pinocchio::Model& pinocchio_model,
        std::string_view pose)
    {
        articulus::benchmarks::check_pinocchio_dimensions(articulus_model, pinocchio_model, label);
        pinocchio::Data data(pinocchio_model);
        articulus::BatchState<double> source(articulus_model, 1);
        articulus::benchmarks::fill_state(articulus_model, source, pose);
        Eigen::VectorXd q(pinocchio_model.nq);
        Eigen::VectorXd v(pinocchio_model.nv);
        Eigen::VectorXd a(pinocchio_model.nv);
        Eigen::VectorXd tau(pinocchio_model.nv);
        articulus::benchmarks::copy_state_to_pinocchio(source, q, v, a, tau);

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend      robots    algorithm           mode       time\n";
        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] { return pinocchio::aba(pinocchio_model, data, q, v, tau)[0]; }, options.warmup,
            options.iterations, checksum);
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", "ABA", compute, checksum);
    }
#endif

    void run_arm(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<double>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            articulus::benchmarks::print_model_header("Articulus 7-DoF arm", model, pose);
            benchmark_cpu_aba(options, model, pose);
            benchmark_simd_aba<double, articulus::simd::native_width_v<double>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            static const pinocchio::Model pinocchio_model
                = articulus::benchmarks::make_pinocchio_arm_model();
            benchmark_pinocchio_aba(options, "Pinocchio 7-DoF arm", model, pinocchio_model, pose);
#endif
        }
    }

    void run_go2(const BenchmarkOptions& options)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        articulus::urdf::UrdfOptions urdf_options;
        urdf_options.merge_fixed_joints = options.merge_fixed_joints;
        const auto model = articulus::urdf::load_file(
            std::string(ARTICULUS_BENCHMARK_GO2_URDF_PATH), urdf_options);
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, true)) {
            articulus::benchmarks::print_model_header("Articulus Go2", model, pose);
            benchmark_cpu_aba(options, model, pose);
            benchmark_simd_aba<double, articulus::simd::native_width_v<double>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            static const pinocchio::Model pinocchio_model
                = articulus::benchmarks::make_pinocchio_go2_model();
            benchmark_pinocchio_aba(options, "Pinocchio Go2", model, pinocchio_model, pose);
#endif
        }
#else
        throw std::runtime_error(
            "Go2 benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
#endif
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const BenchmarkOptions options = articulus::benchmarks::parse_options(argc, argv);
        if (articulus::benchmarks::requests_arm(options)) {
            run_arm(options);
        }
        if (articulus::benchmarks::requests_go2(options)) {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            run_go2(options);
#else
            if (options.model == "go2") {
                run_go2(options);
            }
            std::cout << "\nGo2 benchmark unavailable (ARTICULUS_BUILD_URDF=OFF)\n";
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
