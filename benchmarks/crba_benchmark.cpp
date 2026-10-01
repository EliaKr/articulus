#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"
#endif

#include <articulus/simd.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace
{

    using articulus::benchmarks::BenchmarkOptions;

    // CRBA is position-only (q, not v/a/tau), and its output is the dense
    // nv x nv mass matrix rather than an nv vector. The CPU measurement is the
    // optimized scalar single-robot implementation; the separate SIMD
    // measurement is the batched multi-robot backend.
    template <class T>
    void benchmark_cpu_crba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> M(static_cast<std::size_t>(model.nv()) * model.nv());
        // Use the same first-robot input as the batched benchmark. The state
        // generator intentionally varies inputs by batch size.
        articulus::BatchState<T> state(model, options.robots);
        articulus::benchmarks::fill_state(model, state, pose);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = state.q_at(coordinate)[0];
        }
        const std::vector<T> input_q = q;

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::crba(model, workspace, q.data(), M.data());
                return static_cast<double>(M.empty() ? T(0) : M[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(M);
        articulus::benchmarks::print_result("CPU", 1, "compute", "CRBA", compute, checksum);

        const double end_to_end = articulus::benchmarks::time_host(
            [&] {
                std::copy(input_q.begin(), input_q.end(), q.begin());
                articulus::crba(model, workspace, q.data(), M.data());
                return static_cast<double>(M.empty() ? T(0) : M[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(M);
        articulus::benchmarks::print_result("CPU", 1, "end-to-end", "CRBA", end_to_end, checksum);
    }

    template <class T, int Width>
    void benchmark_simd_crba(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots, options.threads);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> M(nv * nv * static_cast<std::size_t>(options.robots));

        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba(model, workspace, source.q.data(), M.data());
                return static_cast<double>(M.empty() ? T(0) : M[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(
            M.data(), nv * nv, static_cast<std::size_t>(options.robots));
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "CRBA", compute, checksum);

        {
            articulus::simd::Batch<T, Width> batch(model, options.robots, options.threads);
            batch.upload_state(source);
            const double end_to_end = articulus::benchmarks::time_host(
                [&] {
                    batch.upload_state(source);
                    articulus::simd::crba(model, batch, M.data());
                    return static_cast<double>(M.empty() ? T(0) : M[0]);
                },
                options.warmup, options.iterations, checksum);
            checksum = articulus::benchmarks::checksum_entries(
                M.data(), nv * nv, static_cast<std::size_t>(options.robots));
            articulus::benchmarks::print_result(
                "SIMD", options.robots, "end-to-end", "CRBA", end_to_end, checksum);
        }
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    void benchmark_pinocchio_crba(const BenchmarkOptions& options, const char* label,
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
        // A diagonal entry M(i, i) is each DOF's own effective inertia and is
        // invariant to how the *other* DOFs are ordered/labelled, unlike an
        // off-diagonal coupling term; mapping Articulus's DOF 0 to its
        // Pinocchio counterpart (their joint trees can differ in build order,
        // e.g. for Talos) is therefore enough to make the two checksums
        // comparable without reconciling the whole matrix layout.
        const int first_velocity
            = articulus::benchmarks::pinocchio_velocity_index(articulus_model, pinocchio_model, 0);

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend      robots    algorithm           mode       time\n";
        double checksum = 0.0;
        const double compute = articulus::benchmarks::time_host(
            [&] {
                // Default (LOCAL) convention: WORLD also computes the
                // centroidal momentum matrix and a world-frame Jacobian as a
                // byproduct (Pinocchio's own crba.hpp doc), ~1.8x more
                // expensive for Pinocchio alone on a 12-DoF model - neither
                // Articulus's crba() nor this benchmark's own M(i,i)
                // checksum need those, so comparing against WORLD understated
                // Pinocchio's real cost for the one thing being measured
                // here. rnea_benchmark.cpp/aba_benchmark.cpp already compare
                // on equal footing (pinocchio::rnea has no Convention
                // parameter at all; pinocchio::aba is called without one,
                // i.e. its own LOCAL default) - this brings CRBA in line.
                pinocchio::crba(pinocchio_model, data, q);
                return pinocchio_model.nv > 0 ? data.M(first_velocity, first_velocity) : 0.0;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::symmetric_checksum(data.M);
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", "CRBA", compute, checksum);
    }
#endif

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<T>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            articulus::benchmarks::print_model_header("Articulus 7-DoF arm", model, pose);
            benchmark_cpu_crba(options, model, pose);
            benchmark_simd_crba<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                static const pinocchio::Model pinocchio_model
                    = articulus::benchmarks::make_pinocchio_arm_model();
                benchmark_pinocchio_crba(
                    options, "Pinocchio 7-DoF arm", model, pinocchio_model, pose);
            }
#endif
        }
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
            benchmark_cpu_crba(options, model, pose);
            if (options.constrain_mimic) {
                // The SIMD and Pinocchio rows do not support mimic joints.
                continue;
            }
            benchmark_simd_crba<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                const auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                    articulus::benchmarks::urdf_asset_path(asset), options.free_floating_base);
                const std::string pinocchio_label = "Pinocchio " + std::string(asset.name);
                benchmark_pinocchio_crba(
                    options, pinocchio_label.c_str(), model, pinocchio_model, pose);
            }
#endif
        }
#else
        throw std::runtime_error(
            "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
#endif
    }

    void run_arm(const BenchmarkOptions& options)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_arm_precision<T>(options);
        });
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
