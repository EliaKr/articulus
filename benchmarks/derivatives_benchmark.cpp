#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#endif

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/mass_matrix_inverse.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/mass_matrix_inverse.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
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

    // Analytical derivatives: dtau/dq, dtau/dv (rnea_derivatives), Minv
    // (mass_matrix_inverse), and da/dq, da/dv, da/dtau (aba_derivatives,
    // fused - see include/articulus/algorithm/aba_derivatives.hpp). Compute-only
    // rows for the scalar CPU and the SIMD batch backend (there is no CUDA
    // backend for these yet).
    template <class T>
    void benchmark_cpu_derivatives(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(nv);
        std::vector<T> a(nv);
        std::vector<T> tau(nv);
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state, pose);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = state.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = state.v_at(coordinate)[0];
            a[static_cast<std::size_t>(coordinate)] = state.a_at(coordinate)[0];
            tau[static_cast<std::size_t>(coordinate)] = state.tau_at(coordinate)[0];
        }

        articulus::DerivativeWorkspace<T> derivatives(model);

        // Checksums cover every output entry (see checksum_entries), computed after timing.
        std::vector<T> dtau_dq(nv * nv);
        std::vector<T> dtau_dv(nv * nv);
        std::vector<T> Minv(nv * nv);
        std::vector<T> ddq_dq(nv * nv);
        std::vector<T> ddq_dv(nv * nv);
        std::vector<T> ddq_dtau(nv * nv);

        double checksum = 0.0;
        const double rnea_deriv = articulus::benchmarks::time_host(
            [&] {
                articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    a.data(), dtau_dq.data(), dtau_dv.data());
                return static_cast<double>(dtau_dq.empty() ? T(0) : dtau_dq[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dtau_dq)
            + articulus::benchmarks::checksum_entries(dtau_dv);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "RNEA-deriv", rnea_deriv, checksum);

        const double minv = articulus::benchmarks::time_host(
            [&] {
                articulus::mass_matrix_inverse(model, workspace, q.data(), Minv.data());
                return static_cast<double>(Minv.empty() ? T(0) : Minv[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Minv);
        articulus::benchmarks::print_result("CPU", 1, "compute", "Minv", minv, checksum);

        const double aba_deriv = articulus::benchmarks::time_host(
            [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());
                return static_cast<double>(ddq_dq.empty() ? T(0) : ddq_dq[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(ddq_dq)
            + articulus::benchmarks::checksum_entries(ddq_dv)
            + articulus::benchmarks::checksum_entries(ddq_dtau);
        articulus::benchmarks::print_result("CPU", 1, "compute", "ABA-deriv", aba_deriv, checksum);
    }

    template <class T>
    void benchmark_cpu_batch_derivatives(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t matrix_size = nv * nv;
        std::vector<T> q(nq * options.robots);
        std::vector<T> v(nv * options.robots);
        std::vector<T> a(nv * options.robots);
        std::vector<T> tau(nv * options.robots);
        std::vector<T> dtau_dq(matrix_size * options.robots);
        std::vector<T> dtau_dv(matrix_size * options.robots);
        std::vector<T> ddq_dq(matrix_size * options.robots);
        std::vector<T> ddq_dv(matrix_size * options.robots);
        std::vector<T> ddq_dtau(matrix_size * options.robots);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[static_cast<std::size_t>(robot) * nq + coordinate]
                    = source.q_at(coordinate)[robot];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.v_at(coordinate)[robot];
                a[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.a_at(coordinate)[robot];
                tau[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.tau_at(coordinate)[robot];
            }
        }

        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        double checksum = 0.0;
        const double rnea_deriv = articulus::benchmarks::time_host(
            [&] {
                double result = 0.0;
                for (int robot = 0; robot < options.robots; ++robot) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    const std::size_t matrix_offset = static_cast<std::size_t>(robot) * matrix_size;
                    articulus::rnea_derivatives(model, workspace, derivatives, q.data() + q_offset,
                        v.data() + v_offset, a.data() + v_offset,
                        dtau_dq.data() + matrix_offset, dtau_dv.data() + matrix_offset);
                    if (!dtau_dq.empty()) {
                        result += dtau_dq[matrix_offset];
                    }
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dtau_dq)
            + articulus::benchmarks::checksum_entries(dtau_dv);
        articulus::benchmarks::print_result(
            "CPU-loop", options.robots, "compute", "RNEA-deriv", rnea_deriv, checksum);

        const double aba_deriv = articulus::benchmarks::time_host(
            [&] {
                double result = 0.0;
                for (int robot = 0; robot < options.robots; ++robot) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    const std::size_t matrix_offset = static_cast<std::size_t>(robot) * matrix_size;
                    articulus::aba_derivatives(model, workspace, derivatives, q.data() + q_offset,
                        v.data() + v_offset, tau.data() + v_offset,
                        ddq_dq.data() + matrix_offset, ddq_dv.data() + matrix_offset,
                        ddq_dtau.data() + matrix_offset);
                    if (!ddq_dq.empty()) {
                        result += ddq_dq[matrix_offset];
                    }
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(ddq_dq)
            + articulus::benchmarks::checksum_entries(ddq_dv)
            + articulus::benchmarks::checksum_entries(ddq_dtau);
        articulus::benchmarks::print_result(
            "CPU-loop", options.robots, "compute", "ABA-deriv", aba_deriv, checksum);
    }

    template <class T>
    void benchmark_cpu_parallel_derivatives(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t matrix_size = nv * nv;
        std::vector<T> q(nq * options.robots);
        std::vector<T> v(nv * options.robots);
        std::vector<T> a(nv * options.robots);
        std::vector<T> tau(nv * options.robots);
        std::vector<T> dtau_dq(matrix_size * options.robots);
        std::vector<T> dtau_dv(matrix_size * options.robots);
        std::vector<T> ddq_dq(matrix_size * options.robots);
        std::vector<T> ddq_dv(matrix_size * options.robots);
        std::vector<T> ddq_dtau(matrix_size * options.robots);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[static_cast<std::size_t>(robot) * nq + coordinate]
                    = source.q_at(coordinate)[robot];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.v_at(coordinate)[robot];
                a[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.a_at(coordinate)[robot];
                tau[static_cast<std::size_t>(robot) * nv + coordinate]
                    = source.tau_at(coordinate)[robot];
            }
        }

        articulus::benchmarks::ScalarDerivativeBatchPool<T> worker_pool(
            model, options.robots, options.threads);
        const int worker_count
            = articulus::benchmarks::benchmark_worker_count(options, options.robots);
        std::vector<double> worker_results(static_cast<std::size_t>(worker_count));

        double checksum = 0.0;
        const double rnea_deriv = articulus::benchmarks::time_host(
            [&] {
                std::fill(worker_results.begin(), worker_results.end(), 0.0);
                worker_pool.parallel_for([&](int robot, int worker) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    const std::size_t matrix_offset = static_cast<std::size_t>(robot) * matrix_size;
                    articulus::rnea_derivatives(model, worker_pool.workspace(worker),
                        worker_pool.derivative_workspace(worker),
                        q.data() + q_offset, v.data() + v_offset, a.data() + v_offset,
                        dtau_dq.data() + matrix_offset, dtau_dv.data() + matrix_offset);
                    if (!dtau_dq.empty()) {
                        worker_results[static_cast<std::size_t>(worker)] += dtau_dq[matrix_offset];
                    }
                });
                double result = 0.0;
                for (const double worker_result : worker_results) {
                    result += worker_result;
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dtau_dq)
            + articulus::benchmarks::checksum_entries(dtau_dv);
        articulus::benchmarks::print_result(
            "CPU-parallel", options.robots, "compute", "RNEA-deriv", rnea_deriv, checksum);

        const double aba_deriv = articulus::benchmarks::time_host(
            [&] {
                std::fill(worker_results.begin(), worker_results.end(), 0.0);
                worker_pool.parallel_for([&](int robot, int worker) {
                    const std::size_t q_offset = static_cast<std::size_t>(robot) * nq;
                    const std::size_t v_offset = static_cast<std::size_t>(robot) * nv;
                    const std::size_t matrix_offset = static_cast<std::size_t>(robot) * matrix_size;
                    articulus::aba_derivatives(model, worker_pool.workspace(worker),
                        worker_pool.derivative_workspace(worker),
                        q.data() + q_offset, v.data() + v_offset, tau.data() + v_offset,
                        ddq_dq.data() + matrix_offset, ddq_dv.data() + matrix_offset,
                        ddq_dtau.data() + matrix_offset);
                    if (!ddq_dq.empty()) {
                        worker_results[static_cast<std::size_t>(worker)] += ddq_dq[matrix_offset];
                    }
                });
                double result = 0.0;
                for (const double worker_result : worker_results) {
                    result += worker_result;
                }
                return result;
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(ddq_dq)
            + articulus::benchmarks::checksum_entries(ddq_dv)
            + articulus::benchmarks::checksum_entries(ddq_dtau);
        articulus::benchmarks::print_result(
            "CPU-parallel", options.robots, "compute", "ABA-deriv", aba_deriv, checksum);
    }

    template <class T, int Width>
    void benchmark_simd_derivatives(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots, options.threads);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t count = nv * nv * static_cast<std::size_t>(options.robots);
        // Robot 0's whole outputs (entries are strided by the robot count).
        const std::size_t robots = static_cast<std::size_t>(options.robots);
        const auto robot0 = [&](const std::vector<T>& values) {
            return articulus::benchmarks::checksum_entries(values.data(), nv * nv, robots);
        };
        std::vector<T> dtau_dq(count), dtau_dv(count), Minv(count), ddq_dq(count), ddq_dv(count),
            ddq_dtau(count);

        double checksum = 0.0;
        const double rnea_deriv = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::rnea_derivatives(model, workspace, source.q.data(),
                    source.v.data(), source.a.data(), dtau_dq.data(), dtau_dv.data());
                return static_cast<double>(dtau_dq.empty() ? T(0) : dtau_dq[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(dtau_dq) + robot0(dtau_dv);
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "RNEA-deriv", rnea_deriv, checksum);

        const double minv = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::mass_matrix_inverse(
                    model, workspace, source.q.data(), Minv.data());
                return static_cast<double>(Minv.empty() ? T(0) : Minv[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(Minv);
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "Minv", minv, checksum);

        const double aba_deriv = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba_derivatives(model, workspace, source.q.data(), source.v.data(),
                    source.tau.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());
                return static_cast<double>(ddq_dq.empty() ? T(0) : ddq_dq[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(ddq_dq) + robot0(ddq_dv) + robot0(ddq_dtau);
        articulus::benchmarks::print_result(
            "SIMD", options.robots, "compute", "ABA-deriv", aba_deriv, checksum);
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    void benchmark_pinocchio_derivatives(const BenchmarkOptions& options, const char* label,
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
        std::cout << "\n" << label << " [pose=" << pose << "]\n";
        double checksum = 0.0;
        const double rnea_deriv = articulus::benchmarks::time_host(
            [&] {
                pinocchio::computeRNEADerivatives(pinocchio_model, data, q, v, a);
                return data.dtau_dq(0, 0);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Eigen::MatrixXd(data.dtau_dq))
            + articulus::benchmarks::checksum_entries(Eigen::MatrixXd(data.dtau_dv));
        articulus::benchmarks::print_result(
            "Pinocchio", 1, "compute", "RNEA-deriv", rnea_deriv, checksum);

        const double minv = articulus::benchmarks::time_host(
            [&] {
                pinocchio::computeMinverse(pinocchio_model, data, q);
                return data.Minv(0, 0);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::symmetric_checksum(data.Minv);
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", "Minv", minv, checksum);

        const double aba_deriv = articulus::benchmarks::time_host(
            [&] {
                pinocchio::computeABADerivatives(pinocchio_model, data, q, v, tau);
                return data.ddq_dq(0, 0);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Eigen::MatrixXd(data.ddq_dq))
            + articulus::benchmarks::checksum_entries(Eigen::MatrixXd(data.ddq_dv))
            + articulus::benchmarks::symmetric_checksum(data.Minv);
        articulus::benchmarks::print_result(
            "Pinocchio", 1, "compute", "ABA-deriv", aba_deriv, checksum);
    }
#endif

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<T>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            articulus::benchmarks::print_model_header("Articulus 7-DoF arm", model, pose);
            benchmark_cpu_derivatives<T>(options, model, pose);
            benchmark_cpu_batch_derivatives<T>(options, model, pose);
            benchmark_cpu_parallel_derivatives<T>(options, model, pose);
            benchmark_simd_derivatives<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                static const pinocchio::Model pinocchio_model
                    = articulus::benchmarks::make_pinocchio_arm_model();
                benchmark_pinocchio_derivatives(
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
            benchmark_cpu_derivatives<T>(options, model, pose);
            if (options.constrain_mimic) {
                continue;
            }
            benchmark_cpu_batch_derivatives<T>(options, model, pose);
            benchmark_cpu_parallel_derivatives<T>(options, model, pose);
            benchmark_simd_derivatives<T, articulus::simd::native_width_v<T>>(
                options, model, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                const auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                    articulus::benchmarks::urdf_asset_path(asset), options.free_floating_base);
                const std::string pinocchio_label = "Pinocchio " + std::string(asset.name);
                benchmark_pinocchio_derivatives(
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
