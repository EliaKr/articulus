#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"
#endif

#include <articulus/simd.hpp>

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>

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
        // Use the same first-robot input as the batched benchmark. The state
        // generator intentionally varies inputs by batch size.
        articulus::BatchState<T> state(model, options.robots);
        articulus::benchmarks::fill_state(model, state, pose);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = state.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = state.v_at(coordinate)[0];
            tau[static_cast<std::size_t>(coordinate)] = state.tau_at(coordinate)[0];
        }
        const std::vector<T> input_q = q;
        const std::vector<T> input_v = v;
        const std::vector<T> input_tau = tau;

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
                return static_cast<double>(a.empty() ? T(0) : a[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(a);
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
        checksum = articulus::benchmarks::checksum_entries(a);
        articulus::benchmarks::print_result("CPU", 1, "end-to-end", "ABA", end_to_end, checksum);
    }

    template <class T>
    void benchmark_cpu_batch_aba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::Workspace<T> workspace(model);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> q(nq * options.robots);
        std::vector<T> v(nv * options.robots);
        std::vector<T> tau(nv * options.robots);
        std::vector<T> a(nv * options.robots);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[static_cast<std::size_t>(robot) * nq + coordinate]
                    = source.q_at(coordinate)[robot];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.v_at(coordinate)[robot];
                tau[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.tau_at(coordinate)[robot];
            }
        }

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                double result = 0.0;
                for (int robot = 0; robot < options.robots; ++robot) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    articulus::aba(model, workspace, q.data() + q_offset, v.data() + v_offset,
                        tau.data() + v_offset, a.data() + v_offset);
                    if (model.nv() > 0) {
                        result += a[v_offset];
                    }
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result(
            "CPU-loop", options.robots, "compute", "ABA", compute, checksum);
    }

    template <class T>
    void benchmark_cpu_parallel_aba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> q(nq * options.robots);
        std::vector<T> v(nv * options.robots);
        std::vector<T> tau(nv * options.robots);
        std::vector<T> a(nv * options.robots);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[static_cast<std::size_t>(robot) * nq + coordinate]
                    = source.q_at(coordinate)[robot];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.v_at(coordinate)[robot];
                tau[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.tau_at(coordinate)[robot];
            }
        }

        articulus::benchmarks::ScalarBatchPool<T> worker_pool(
            model, options.robots, options.threads);
        const int worker_count
            = articulus::benchmarks::benchmark_worker_count(options, options.robots);
        std::vector<double> worker_results(static_cast<std::size_t>(worker_count));

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                std::fill(worker_results.begin(), worker_results.end(), 0.0);
                worker_pool.parallel_for([&](int robot, int worker) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    articulus::aba(model, worker_pool.workspace(worker),
                        q.data() + q_offset, v.data() + v_offset, tau.data() + v_offset,
                        a.data() + v_offset);
                    if (model.nv() > 0) {
                        worker_results[static_cast<std::size_t>(worker)] += a[v_offset];
                    }
                });
                double result = 0.0;
                for (const double worker_result : worker_results) {
                    result += worker_result;
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(
            a.data(), static_cast<std::size_t>(model.nv()), static_cast<std::size_t>(options.robots));
        articulus::benchmarks::print_result(
            "CPU-parallel", options.robots, "compute", "ABA", compute, checksum);
    }

    template <class T, int Width>
    void benchmark_simd_aba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots, options.threads);
        articulus::simd::BatchView<T, Width> view(model, workspace, source);

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba(model, view);
                return static_cast<double>(source.a[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(source.a.data(),
            static_cast<std::size_t>(model.nv()), static_cast<std::size_t>(options.robots));
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "ABA", compute, checksum);

        {
            articulus::BatchState<T> destination(model, options.robots);
            articulus::simd::Batch<T, Width> batch(model, options.robots, options.threads);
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
            checksum = articulus::benchmarks::checksum_entries(destination.a.data(),
                static_cast<std::size_t>(model.nv()), static_cast<std::size_t>(options.robots));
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
        articulus::benchmarks::copy_state_to_pinocchio(
            articulus_model, pinocchio_model, source, q, v, a, tau);
        const int first_velocity
            = articulus::benchmarks::pinocchio_velocity_index(articulus_model, pinocchio_model, 0);

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend      robots    algorithm           mode       time\n";
        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] { return pinocchio::aba(pinocchio_model, data, q, v, tau)[first_velocity]; },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Eigen::MatrixXd(data.ddq));
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", "ABA", compute, checksum);
    }
#endif

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<T>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            articulus::benchmarks::print_model_header("Articulus 7-DoF arm", model, pose);
            benchmark_cpu_aba<T>(options, model, pose);
            benchmark_cpu_batch_aba<T>(options, model, pose);
            benchmark_cpu_parallel_aba<T>(options, model, pose);
            benchmark_simd_aba<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                static const pinocchio::Model pinocchio_model
                    = articulus::benchmarks::make_pinocchio_arm_model();
                benchmark_pinocchio_aba(
                    options, "Pinocchio 7-DoF arm", model, pinocchio_model, pose);
            }
#endif
        }
    }

    void run_arm(const BenchmarkOptions& options)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_arm_precision<T>(options);
        });
    }

    template <class T> void run_urdf_asset_precision(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        const auto model = articulus::benchmarks::load_urdf_asset_as<T>(
            asset, options.merge_fixed_joints, options.free_floating_base, options.constrain_mimic);
        const std::string label = "Articulus " + std::string(asset.name);
        for (const std::string_view pose :
            articulus::benchmarks::selected_poses(options, asset.name == "go2")) {
            articulus::benchmarks::print_model_header(label.c_str(), model, pose);
            benchmark_cpu_aba<T>(options, model, pose);
            if (options.constrain_mimic) {
                // The batch, SIMD, and Pinocchio rows do not support mimic joints.
                continue;
            }
            benchmark_cpu_batch_aba<T>(options, model, pose);
            benchmark_cpu_parallel_aba<T>(options, model, pose);
            benchmark_simd_aba<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                const auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                    articulus::benchmarks::urdf_asset_path(asset), options.free_floating_base);
                const std::string pinocchio_label = "Pinocchio " + std::string(asset.name);
                benchmark_pinocchio_aba(
                    options, pinocchio_label.c_str(), model, pinocchio_model, pose);
            }
#endif
        }
#else
        throw std::runtime_error(
            "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
#endif
    }

    void run_urdf_asset(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_urdf_asset_precision<T>(options, asset);
        });
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const BenchmarkOptions options = articulus::benchmarks::parse_options(argc, argv);
        if (articulus::benchmarks::requests_arm(options)) {
            run_arm(options);
        }
        for (const auto& asset : articulus::benchmarks::urdf_assets) {
            if (!articulus::benchmarks::requests_model(options, asset.name)) {
                continue;
            }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            run_urdf_asset(options, asset);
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
