#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"
#include "benchmark_contact.hpp"
#include "benchmark_simulation.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{

    struct Options
    {
        int robots { 4096 };
        int warmup { 100 };
        int iterations { 1000 };
        // The multi-step simulation rows time a whole rollout per iteration
        // (~simulation_steps times the cost of one algorithm call), so they
        // have their own, much smaller warmup/iteration counts.
        int simulation_warmup { 3 };
        int simulation_iterations { 10 };
        std::string model { "all" };
        std::string pose { "standing" };
        bool merge_fixed_joints { true };
        bool free_floating_base { false };
        int threads_per_block { articulus::cuda::LaunchConfig::automatic };
        // Scalar type of the device computation: "double", "float", or "both".
        std::string precision { "double" };
        std::string simulation_scenario { "all" };
        int simulation_steps { 100 };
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
            } else if ((argument == "--state" || argument == "--seed") && index + 1 < argc) {
                articulus::benchmarks::parse_state_option(argument, argv[++index]);
            } else if (argument == "--merge-fixed" && index + 1 < argc) {
                options.merge_fixed_joints = parse_bool(argv[++index], "--merge-fixed");
            } else if (argument == "--free-floating-base" && index + 1 < argc) {
                options.free_floating_base = parse_bool(argv[++index], "--free-floating-base");
            } else if (argument == "--precision" && index + 1 < argc) {
                options.precision = argv[++index];
                if (options.precision != "double" && options.precision != "float"
                    && options.precision != "both") {
                    throw std::invalid_argument("--precision must be float, double, or both");
                }
            } else if ((argument == "--threads-per-block" || argument == "--threads")
                && index + 1 < argc) {
                options.threads_per_block = parse_positive(argv[++index], "--threads-per-block");
            } else if (argument == "--simulation-scenario" && index + 1 < argc) {
                options.simulation_scenario = argv[++index];
                if (options.simulation_scenario != "all"
                    && options.simulation_scenario != "fixed-gravity-comp"
                    && options.simulation_scenario != "fixed-pid-sine"
                    && options.simulation_scenario != "floating-gravity-comp") {
                    throw std::invalid_argument(
                        "--simulation-scenario must be all, fixed-gravity-comp, fixed-pid-sine, "
                        "or floating-gravity-comp");
                }
            } else if (argument == "--simulation-steps" && index + 1 < argc) {
                options.simulation_steps = parse_positive(argv[++index], "--simulation-steps");
            } else if (argument == "--simulation-warmup" && index + 1 < argc) {
                options.simulation_warmup = parse_positive(argv[++index], "--simulation-warmup");
            } else if (argument == "--simulation-iterations" && index + 1 < argc) {
                options.simulation_iterations
                    = parse_positive(argv[++index], "--simulation-iterations");
            } else if (argument == "--help") {
                std::cout << "Options: --model arm|a1|g1|go2|panda|talos|all "
                             "--pose neutral|standing|crouched|all --robots N --warmup N "
                             "--iterations N --merge-fixed on|off --state fixed|random --seed N "
                             "--free-floating-base on|off --threads-per-block N "
                             "(--threads is a compatibility alias) "
                             "--precision float|double|both "
                             "--simulation-scenario all|fixed-gravity-comp|fixed-pid-sine|"
                             "floating-gravity-comp --simulation-steps N --simulation-warmup N "
                             "--simulation-iterations N\n";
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

    // "CUDA-f64" or "CUDA-f32": set by the suite before it runs a precision.
    std::string backend_label { "CUDA-f64" };

    void print_result(
        int robots, const char* mode, const char* algorithm, double ns_per_batch, double checksum)
    {
        std::cout << std::left << std::setw(9) << backend_label << std::right << std::setw(8)
                  << robots << "  " << std::setw(10) << algorithm << "  " << std::setw(13) << mode
                  << "  " << std::fixed << std::setprecision(2) << std::setw(14) << ns_per_batch
                  << " ns/batch  " << std::setw(14) << ns_per_batch / robots
                  << " ns/robot  checksum=" << checksum << '\n';
    }

    template <class Compute, class EndToEnd, class Retrieve>
    void benchmark_operation(const Options& options, const char* algorithm, Compute compute,
        EndToEnd end_to_end, Retrieve retrieve)
    {
        const double compute_time = time_cuda(compute, options.warmup, options.iterations);
        print_result(options.robots, "compute", algorithm, compute_time, retrieve());

        const double end_to_end_time
            = time_end_to_end(end_to_end, options.warmup, options.iterations);
        print_result(options.robots, "end-to-end", algorithm, end_to_end_time, retrieve());
    }

    // Runs every measurement for scalar type T. The model is built in double and
    // cast, so both precisions use identical inertias and geometry (up to
    // rounding); body and frame indices are unchanged by the cast.
    template <class T>
    void benchmark_cuda_model(const Options& options, const char* label,
        const articulus::Model<double>& host_model_double, std::string_view pose,
        const articulus::benchmarks::KinematicsTargets& targets)
    {
        const articulus::Model<T> host_model = host_model_double.template cast<T>();
        articulus::cuda::DeviceModel<T> device_model(host_model);
        const articulus::cuda::LaunchConfig launch_config
            = options.threads_per_block == articulus::cuda::LaunchConfig::automatic
            ? articulus::cuda::LaunchConfig::automatic_config()
            : articulus::cuda::LaunchConfig { options.threads_per_block };
        articulus::cuda::Batch<T> batch(device_model, options.robots, launch_config);
        articulus::BatchState<T> source(host_model, options.robots);
        articulus::BatchState<T> destination(host_model, options.robots);
        std::vector<articulus::SE3<T>> body_poses(
            static_cast<std::size_t>(host_model.num_bodies()) * options.robots);
        std::vector<articulus::SE3<T>> frame_poses(
            static_cast<std::size_t>(host_model.num_frames()) * options.robots);
        std::vector<articulus::SpatialMotion<T>> body_motions(
            static_cast<std::size_t>(host_model.num_bodies()) * options.robots);
        std::vector<articulus::SpatialMotion<T>> frame_motions(
            static_cast<std::size_t>(host_model.num_frames()) * options.robots);
        std::vector<articulus::SpatialMotion<T>> target_frame_motions(options.robots);
        std::vector<T> jacobian(static_cast<std::size_t>(6) * host_model.nv() * options.robots);
        std::vector<T> mass_matrix(
            static_cast<std::size_t>(host_model.nv()) * host_model.nv() * options.robots);
        articulus::benchmarks::fill_state(host_model, source, pose);
        batch.upload_state(source);
        batch.upload_tau(source);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA benchmark state upload");

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << host_model.nv() << " DoF, "
                  << host_model.num_bodies() << " bodies)\n"
                  << (articulus::benchmarks::state_mode().random ? "state: random (seed "
                                 + std::to_string(articulus::benchmarks::state_mode().seed) + ")\n"
                                                                 : std::string())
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

        // Position-only, unlike RNEA/ABA: no state to re-upload for
        // end-to-end, since CRBA never reads v/a/tau.
        const double crba_compute = time_cuda([&] { articulus::cuda::crba(device_model, batch); },
            options.warmup, options.iterations);
        batch.download_mass_matrix(mass_matrix);
        checksum = mass_matrix.empty() ? 0.0 : mass_matrix[0];
        print_result(options.robots, "compute", "CRBA", crba_compute, checksum);

        const double crba_end_to_end = time_end_to_end(
            [&] {
                batch.upload_state(source);
                articulus::cuda::crba(device_model, batch);
                batch.download_mass_matrix(mass_matrix);
            },
            options.warmup, options.iterations);
        checksum = mass_matrix.empty() ? 0.0 : mass_matrix[0];
        print_result(options.robots, "end-to-end", "CRBA", crba_end_to_end, checksum);

        // Analytical derivatives (compute-only; their outputs are several
        // dense nv x nv matrices per robot, so they stay on the device).
        std::vector<T> derivative_a(mass_matrix.size()), derivative_b(mass_matrix.size());
        const double rnea_deriv_compute
            = time_cuda([&] { articulus::cuda::rnea_derivatives(device_model, batch); },
                options.warmup, options.iterations);
        batch.download_rnea_derivatives(derivative_a, derivative_b);
        checksum = derivative_a.empty() ? 0.0 : derivative_a[0];
        print_result(options.robots, "compute", "RNEA-deriv", rnea_deriv_compute, checksum);

        const double minv_compute
            = time_cuda([&] { articulus::cuda::crba_derivatives(device_model, batch); },
                options.warmup, options.iterations);
        batch.download_crba_derivatives(derivative_a);
        checksum = derivative_a.empty() ? 0.0 : derivative_a[0];
        print_result(options.robots, "compute", "Minv", minv_compute, checksum);

        std::vector<T> derivative_c(mass_matrix.size());
        const double aba_deriv_compute
            = time_cuda([&] { articulus::cuda::aba_derivatives(device_model, batch); },
                options.warmup, options.iterations);
        batch.download_aba_derivatives(derivative_a, derivative_b, derivative_c);
        checksum = derivative_a.empty() ? 0.0 : derivative_a[0];
        print_result(options.robots, "compute", "ABA-deriv", aba_deriv_compute, checksum);

        // JVP (forward-mode, one tangent direction): a matrix-free alternative to the
        // dense RNEA-deriv/CRBA/Minv/ABA-deriv rows above plus a matrix-vector product.
        // aba_jvp() legitimately overwrites a_data() (same as aba() itself) and
        // rnea_jvp() overwrites tau_data() (same as rnea() itself); re-upload the
        // original state between them so every call sees the same (q, v, a, tau).
        const std::size_t nv_count = static_cast<std::size_t>(host_model.nv()) * options.robots;
        std::vector<T> dq(nv_count), dv(nv_count), da(nv_count), dtau(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            dq[i] = T(0.1) * T(static_cast<int>(i % 7) - 3);
            dv[i] = T(0.1) * T(static_cast<int>(i % 11) - 5);
            da[i] = T(0.1) * T(static_cast<int>(i % 13) - 6);
            dtau[i] = T(0.1) * T(static_cast<int>(i % 9) - 4);
        }
        batch.upload_dq(dq);
        batch.upload_dv(dv);
        batch.upload_da(da);
        batch.upload_dtau(dtau);

        const double aba_jvp_compute
            = time_cuda([&] { articulus::cuda::aba_jvp(device_model, batch); }, options.warmup,
                options.iterations);
        std::vector<T> jvp_output(nv_count);
        batch.download(batch.aba_jvp_dqddot_device(), jvp_output);
        checksum = jvp_output.empty() ? 0.0 : jvp_output[0];
        print_result(options.robots, "compute", "ABA-jvp", aba_jvp_compute, checksum);

        batch.upload_state(source);
        batch.upload_tau(source);
        const double rnea_jvp_compute
            = time_cuda([&] { articulus::cuda::rnea_jvp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.rnea_jvp_dtau_device(), jvp_output);
        checksum = jvp_output.empty() ? 0.0 : jvp_output[0];
        print_result(options.robots, "compute", "RNEA-jvp", rnea_jvp_compute, checksum);

        const double crba_mvp_compute
            = time_cuda([&] { articulus::cuda::crba_mvp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.crba_mvp_Mx_device(), jvp_output);
        checksum = jvp_output.empty() ? 0.0 : jvp_output[0];
        print_result(options.robots, "compute", "CRBA-jvp", crba_mvp_compute, checksum);

        const double crba_jvp_compute
            = time_cuda([&] { articulus::cuda::crba_jvp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.crba_jvp_Mx_device(), jvp_output);
        checksum = jvp_output.empty() ? 0.0 : jvp_output[0];
        print_result(options.robots, "compute", "Minv-jvp", crba_jvp_compute, checksum);

        // VJP (reverse-mode, one cotangent direction): a matrix-free alternative to the
        // dense ABA-deriv/RNEA-deriv+CRBA rows above plus a (transposed) matrix-vector
        // product. aba_vjp() legitimately overwrites a_data() (same as aba() itself) and
        // rnea_vjp() overwrites tau_data() (same as rnea() itself); re-upload the original
        // state between them, same convention as the JVP rows above. The speed-up ratios
        // compare against the dense assembly time alone (this file does not run a device
        // matvec step, unlike the scalar/SIMD benchmark's full+matvec^T rows), so they are
        // a lower bound on the true speed-up once a matvec is included.
        batch.upload_state(source);
        batch.upload_tau(source);
        std::vector<T> tau_bar(nv_count), a_bar(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            tau_bar[i] = T(0.1) * T(static_cast<int>(i % 10) - 4);
            a_bar[i] = T(0.1) * T(static_cast<int>(i % 12) - 5);
        }
        batch.upload_tau_bar(tau_bar);
        batch.upload_a_bar(a_bar);

        const double aba_vjp_compute
            = time_cuda([&] { articulus::cuda::aba_vjp(device_model, batch); }, options.warmup,
                options.iterations);
        std::vector<T> vjp_output(nv_count);
        batch.download(batch.aba_vjp_q_bar_device(), vjp_output);
        checksum = vjp_output.empty() ? 0.0 : vjp_output[0];
        print_result(options.robots, "compute", "ABA-vjp", aba_vjp_compute, checksum);
        std::cout << "  speed-up (ABA-deriv / aba_vjp) = " << std::fixed << std::setprecision(2)
                  << aba_deriv_compute / aba_vjp_compute << "x\n";

        batch.upload_state(source);
        batch.upload_tau(source);
        const double rnea_vjp_compute
            = time_cuda([&] { articulus::cuda::rnea_vjp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.rnea_vjp_q_bar_device(), vjp_output);
        checksum = vjp_output.empty() ? 0.0 : vjp_output[0];
        print_result(options.robots, "compute", "RNEA-vjp", rnea_vjp_compute, checksum);
        std::cout << "  speed-up ((RNEA-deriv+CRBA) / rnea_vjp) = " << std::fixed
                  << std::setprecision(2) << (rnea_deriv_compute + crba_compute) / rnea_vjp_compute
                  << "x\n";

        // crba_mvp_vjp()/crba_vjp(): the reverse-mode companions of crba_mvp()/
        // crba_jvp() themselves (M(q)x and M(q)^-1 x), not of RNEA/ABA's own dense
        // Jacobians above -- no dense d M(q)/d q oracle exists in this library (see
        // articulus/algorithm/crba_vjp.hpp), so unlike the rows above there is no
        // meaningful dense-assembly time to report a speed-up against; x already
        // uploaded as crba_mvp's own da/crba_jvp's own dtau above.
        std::vector<T> y_bar_mvp(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            y_bar_mvp[i] = T(0.1) * T(static_cast<int>(i % 14) - 6);
        }
        batch.upload_crba_vjp_y_bar(y_bar_mvp);

        const double crba_mvp_vjp_compute
            = time_cuda([&] { articulus::cuda::crba_mvp_vjp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.crba_mvp_vjp_q_bar_device(), vjp_output);
        checksum = vjp_output.empty() ? 0.0 : vjp_output[0];
        print_result(options.robots, "compute", "CRBA-mvp-vjp", crba_mvp_vjp_compute, checksum);

        const double crba_vjp_compute
            = time_cuda([&] { articulus::cuda::crba_vjp(device_model, batch); }, options.warmup,
                options.iterations);
        batch.download(batch.crba_vjp_q_bar_device(), vjp_output);
        checksum = vjp_output.empty() ? 0.0 : vjp_output[0];
        print_result(options.robots, "compute", "CRBA-vjp", crba_vjp_compute, checksum);

        // rnea_jvp()/rnea_vjp() left tau_data() holding their own output; restore the
        // original state for the measurements below.
        batch.upload_state(source);
        batch.upload_tau(source);

        const auto body_pose_checksum = [&] {
            return body_poses.empty()
                ? 0.0
                : static_cast<double>(
                      body_poses[static_cast<std::size_t>(targets.body) * options.robots]
                          .translation.x
                      + body_poses[static_cast<std::size_t>(targets.body) * options.robots]
                          .translation.y
                      + body_poses[static_cast<std::size_t>(targets.body) * options.robots]
                          .translation.z
                      + body_poses[static_cast<std::size_t>(targets.body) * options.robots]
                          .rotation.matrix()(0, 0));
        };
        const auto frame_pose_checksum = [&] {
            return frame_poses.empty()
                ? 0.0
                : static_cast<double>(
                      frame_poses[static_cast<std::size_t>(targets.frame) * options.robots]
                          .translation.x
                      + frame_poses[static_cast<std::size_t>(targets.frame) * options.robots]
                          .translation.y
                      + frame_poses[static_cast<std::size_t>(targets.frame) * options.robots]
                          .translation.z
                      + frame_poses[static_cast<std::size_t>(targets.frame) * options.robots]
                          .rotation.matrix()(0, 0));
        };
        const auto motion_checksum = [](const articulus::SpatialMotion<T>& motion) {
            return motion.angular.x + motion.angular.y + motion.angular.z + motion.linear.x
                + motion.linear.y + motion.linear.z;
        };
        const auto body_motion_checksum = [&] {
            return body_motions.empty()
                ? 0.0
                : motion_checksum(
                      body_motions[static_cast<std::size_t>(targets.body) * options.robots]);
        };
        const auto frame_motion_checksum = [&] {
            return frame_motions.empty()
                ? 0.0
                : motion_checksum(
                      frame_motions[static_cast<std::size_t>(targets.frame) * options.robots]);
        };
        const auto target_frame_motion_checksum = [&] {
            return target_frame_motions.empty() ? 0.0 : motion_checksum(target_frame_motions[0]);
        };
        const auto jacobian_checksum = [&] { return jacobian.empty() ? 0.0 : jacobian[0]; };
        const auto jacobian_column_checksum = [&] {
            if (jacobian.empty()) {
                return 0.0;
            }
            double checksum = 0.0;
            for (int row = 0; row < 6; ++row) {
                checksum += jacobian[static_cast<std::size_t>(row) * options.robots];
            }
            return checksum;
        };

        benchmark_operation(
            options, "FK", [&] { articulus::cuda::forward_kinematics(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_kinematics(device_model, batch);
                batch.download_body_poses(body_poses);
            },
            [&] {
                batch.download_body_poses(body_poses);
                return body_pose_checksum();
            });

        articulus::cuda::forward_kinematics(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA frame-pose priming");
        benchmark_operation(
            options, "FramePose", [&] { articulus::cuda::update_frames(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_kinematics(device_model, batch);
                articulus::cuda::update_frames(device_model, batch);
                batch.download_frame_poses(frame_poses);
            },
            [&] {
                batch.download_frame_poses(frame_poses);
                return frame_pose_checksum();
            });

        benchmark_operation(
            options, "FK+Frames",
            [&] { articulus::cuda::forward_frame_kinematics(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_frame_kinematics(device_model, batch);
                batch.download_body_poses(body_poses);
                batch.download_frame_poses(frame_poses);
            },
            [&] {
                batch.download_body_poses(body_poses);
                batch.download_frame_poses(frame_poses);
                return body_pose_checksum() + frame_pose_checksum();
            });

        benchmark_operation(
            options, "BodyVel", [&] { articulus::cuda::forward_velocities(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_velocities(device_model, batch);
                batch.download_body_velocities(body_motions);
            },
            [&] {
                batch.download_body_velocities(body_motions);
                return body_motion_checksum();
            });

        articulus::cuda::forward_velocities(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA frame-velocity priming");
        benchmark_operation(
            options, "FrameVelAll",
            [&] { articulus::cuda::update_frame_velocities(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_velocities(device_model, batch);
                articulus::cuda::update_frame_velocities(device_model, batch);
                batch.download_frame_velocities(frame_motions);
            },
            [&] {
                batch.download_frame_velocities(frame_motions);
                return frame_motion_checksum();
            });

        benchmark_operation(
            options, "FrameVelTarget",
            [&] { articulus::cuda::frame_velocity(device_model, batch, targets.frame); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_velocities(device_model, batch);
                articulus::cuda::frame_velocity(device_model, batch, targets.frame);
                batch.download_frame_velocity(targets.frame, target_frame_motions);
            },
            [&] {
                batch.download_frame_velocity(targets.frame, target_frame_motions);
                return target_frame_motion_checksum();
            });

        benchmark_operation(
            options, "BodyAcc",
            [&] { articulus::cuda::forward_accelerations(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_accelerations(device_model, batch);
                batch.download_body_accelerations(body_motions);
            },
            [&] {
                batch.download_body_accelerations(body_motions);
                return body_motion_checksum();
            });

        articulus::cuda::forward_accelerations(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA frame-acceleration priming");
        benchmark_operation(
            options, "FrameAccAll",
            [&] { articulus::cuda::update_frame_accelerations(device_model, batch); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_accelerations(device_model, batch);
                articulus::cuda::update_frame_accelerations(device_model, batch);
                batch.download_frame_accelerations(frame_motions);
            },
            [&] {
                batch.download_frame_accelerations(frame_motions);
                return frame_motion_checksum();
            });

        benchmark_operation(
            options, "FrameAccTarget",
            [&] { articulus::cuda::frame_acceleration(device_model, batch, targets.frame); },
            [&] {
                batch.upload_state(source);
                articulus::cuda::forward_accelerations(device_model, batch);
                articulus::cuda::frame_acceleration(device_model, batch, targets.frame);
                batch.download_frame_acceleration(targets.frame, target_frame_motions);
            },
            [&] {
                batch.download_frame_acceleration(targets.frame, target_frame_motions);
                return target_frame_motion_checksum();
            });

        const auto benchmark_body_jacobian = [&](const char* algorithm,
                                                 articulus::ReferenceFrame reference) {
            benchmark_operation(
                options, algorithm,
                [&] {
                    // Discard cached poses so the support-path FK is included, like
                    // the scalar and Pinocchio rows (host-side flag flips only).
                    batch.invalidate_body_state();
                    articulus::cuda::body_jacobian(device_model, batch, targets.body, reference);
                },
                [&] {
                    batch.upload_state(source);
                    articulus::cuda::body_jacobian(device_model, batch, targets.body, reference);
                    batch.download_jacobian(jacobian);
                },
                [&] {
                    batch.download_jacobian(jacobian);
                    return jacobian_checksum();
                });
        };
        const auto benchmark_frame_jacobian = [&](const char* algorithm,
                                                  articulus::ReferenceFrame reference) {
            benchmark_operation(
                options, algorithm,
                [&] {
                    batch.invalidate_body_state();
                    articulus::cuda::frame_jacobian(device_model, batch, targets.frame, reference);
                },
                [&] {
                    batch.upload_state(source);
                    articulus::cuda::frame_jacobian(device_model, batch, targets.frame, reference);
                    batch.download_jacobian(jacobian);
                },
                [&] {
                    batch.download_jacobian(jacobian);
                    return jacobian_checksum();
                });
        };
        benchmark_operation(
            options, "JacobianTree",
            [&] {
                batch.invalidate_jacobians();
                articulus::cuda::compute_jacobians(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::compute_jacobians(device_model, batch);
                articulus::cuda::body_jacobian(device_model, batch, targets.body);
                batch.download_jacobian(jacobian);
            },
            [&] {
                articulus::cuda::body_jacobian(device_model, batch, targets.body);
                batch.download_jacobian(jacobian);
                return jacobian_column_checksum();
            });
        benchmark_body_jacobian("BodyJac-L", articulus::ReferenceFrame::Local);
        benchmark_body_jacobian("BodyJac-W", articulus::ReferenceFrame::LocalWorldAligned);
        benchmark_frame_jacobian("FrameJac-L", articulus::ReferenceFrame::Local);
        benchmark_frame_jacobian("FrameJac-W", articulus::ReferenceFrame::LocalWorldAligned);

        // "-cached": body poses already valid, no support-path FK (see the host rows).
        articulus::cuda::forward_kinematics(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA cached-Jacobian priming");
        print_result(options.robots, "compute", "BodyJac-L-cached",
            time_cuda(
                [&] {
                    articulus::cuda::body_jacobian(
                        device_model, batch, targets.body, articulus::ReferenceFrame::Local);
                },
                options.warmup, options.iterations),
            0.0);
        print_result(options.robots, "compute", "FrameJac-L-cached",
            time_cuda(
                [&] {
                    articulus::cuda::frame_jacobian(
                        device_model, batch, targets.frame, articulus::ReferenceFrame::Local);
                },
                options.warmup, options.iterations),
            0.0);

        // Center of mass and the Jacobian time derivatives. The "compute" rows discard the cached
        // poses and velocities first so the kinematics are included, like the Jacobian rows above.
        const std::size_t robots = static_cast<std::size_t>(options.robots);
        const std::size_t nv = static_cast<std::size_t>(host_model.nv());
        std::vector<T> com_host(3 * robots), vcom_host(3 * robots), acom_host(3 * robots);
        std::vector<T> com_jacobian(3 * nv * robots), com_derivative(3 * nv * robots),
            jacobian_derivative(6 * nv * robots);
        const auto vector_checksum = [&](const std::vector<T>& values) {
            return static_cast<double>(values[0] + values[robots] + values[2 * robots]);
        };
        const auto matrix_first_robot_checksum = [&](const std::vector<T>& values) {
            double sum = 0.0;
            for (std::size_t entry = 0; entry < values.size() / robots; ++entry) {
                const double x = static_cast<double>(values[entry * robots]);
                sum += x + x * x;
            }
            return sum;
        };
        benchmark_operation(
            options, "COM",
            [&] {
                batch.invalidate_body_state();
                articulus::cuda::center_of_mass(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::center_of_mass(device_model, batch);
                batch.download_center_of_mass(com_host);
            },
            [&] {
                batch.download_center_of_mass(com_host);
                return vector_checksum(com_host);
            });
        benchmark_operation(
            options, "COM-state",
            [&] {
                batch.invalidate_body_state();
                articulus::cuda::center_of_mass_acceleration(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::center_of_mass_acceleration(device_model, batch);
                batch.download_center_of_mass(com_host);
                batch.download_center_of_mass_velocity(vcom_host);
                batch.download_center_of_mass_acceleration(acom_host);
            },
            [&] {
                batch.download_center_of_mass(com_host);
                batch.download_center_of_mass_velocity(vcom_host);
                batch.download_center_of_mass_acceleration(acom_host);
                return vector_checksum(com_host) + vector_checksum(vcom_host)
                    + vector_checksum(acom_host);
            });
        benchmark_operation(
            options, "COM-Jac",
            [&] {
                batch.invalidate_body_state();
                articulus::cuda::center_of_mass_jacobian(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::center_of_mass_jacobian(device_model, batch);
                batch.download_center_of_mass_jacobian(com_jacobian);
            },
            [&] {
                batch.download_center_of_mass_jacobian(com_jacobian);
                return matrix_first_robot_checksum(com_jacobian);
            });
        benchmark_operation(
            options, "COM-JacDot",
            [&] {
                batch.invalidate_body_state();
                articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
                batch.download_center_of_mass_jacobian_time_derivative(com_derivative);
            },
            [&] {
                batch.download_center_of_mass_jacobian_time_derivative(com_derivative);
                return matrix_first_robot_checksum(com_derivative);
            });

        const auto benchmark_body_jacobian_derivative
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_operation(
                      options, algorithm,
                      [&] {
                          batch.invalidate_body_state();
                          articulus::cuda::body_jacobian_time_derivative(
                              device_model, batch, targets.body, reference);
                      },
                      [&] {
                          batch.upload_state(source);
                          articulus::cuda::body_jacobian_time_derivative(
                              device_model, batch, targets.body, reference);
                          batch.download_jacobian_time_derivative(jacobian_derivative);
                      },
                      [&] {
                          batch.download_jacobian_time_derivative(jacobian_derivative);
                          return matrix_first_robot_checksum(jacobian_derivative);
                      });
              };
        const auto benchmark_frame_jacobian_derivative
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_operation(
                      options, algorithm,
                      [&] {
                          batch.invalidate_body_state();
                          articulus::cuda::frame_jacobian_time_derivative(
                              device_model, batch, targets.frame, reference);
                      },
                      [&] {
                          batch.upload_state(source);
                          articulus::cuda::frame_jacobian_time_derivative(
                              device_model, batch, targets.frame, reference);
                          batch.download_jacobian_time_derivative(jacobian_derivative);
                      },
                      [&] {
                          batch.download_jacobian_time_derivative(jacobian_derivative);
                          return matrix_first_robot_checksum(jacobian_derivative);
                      });
              };
        benchmark_body_jacobian_derivative("BodyJacDot-L", articulus::ReferenceFrame::Local);
        benchmark_body_jacobian_derivative(
            "BodyJacDot-W", articulus::ReferenceFrame::LocalWorldAligned);
        benchmark_frame_jacobian_derivative("FrameJacDot-L", articulus::ReferenceFrame::Local);
        benchmark_frame_jacobian_derivative(
            "FrameJacDot-W", articulus::ReferenceFrame::LocalWorldAligned);
        benchmark_operation(
            options, "JacDotTree",
            [&] {
                batch.invalidate_body_state();
                articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
            },
            [&] {
                batch.upload_state(source);
                articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
                articulus::cuda::body_jacobian_time_derivative(device_model, batch, targets.body);
                batch.download_jacobian_time_derivative(jacobian_derivative);
            },
            [&] {
                articulus::cuda::body_jacobian_time_derivative(device_model, batch, targets.body);
                batch.download_jacobian_time_derivative(jacobian_derivative);
                return matrix_first_robot_checksum(jacobian_derivative);
            });

        // "-cached": poses, velocities and both joint caches are valid, so a query only applies the
        // target-dependent part (see the host rows).
        batch.invalidate_body_state();
        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA cached-derivative priming");
        print_result(options.robots, "compute", "BodyJacDot-L-cached",
            time_cuda(
                [&] {
                    articulus::cuda::body_jacobian_time_derivative(
                        device_model, batch, targets.body, articulus::ReferenceFrame::Local);
                },
                options.warmup, options.iterations),
            0.0);
        print_result(options.robots, "compute", "FrameJacDot-L-cached",
            time_cuda(
                [&] {
                    articulus::cuda::frame_jacobian_time_derivative(
                        device_model, batch, targets.frame, articulus::ReferenceFrame::Local);
                },
                options.warmup, options.iterations),
            0.0);
        print_result(options.robots, "compute", "COM-JacDot-cached",
            time_cuda(
                [&] {
                    articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
                },
                options.warmup, options.iterations),
            0.0);
    }

    void run_precisions(const Options& options, const char* label,
        const articulus::Model<double>& host_model, std::string_view pose,
        const articulus::benchmarks::KinematicsTargets& targets)
    {
        if (options.precision == "double" || options.precision == "both") {
            backend_label = "CUDA-f64";
            benchmark_cuda_model<double>(options, label, host_model, pose, targets);
        }
        if (options.precision == "float" || options.precision == "both") {
            backend_label = "CUDA-f32";
            benchmark_cuda_model<float>(options, label, host_model, pose, targets);
        }
    }

    // --- Multi-step simulation rollout -------------------------------------
    //
    // cuda::rnea/cuda::aba only operate on a Batch's own resident v/a buffers
    // (there is no raw-pointer overload like the scalar/SIMD backends have),
    // so the zero-velocity/zero-acceleration RNEA call used for gravity
    // compensation (see benchmark_simulation.hpp) has to zero the batch's
    // real v/a, call cuda::rnea, then restore the real v before cuda::aba.
    // Both kernels below are elementwise over the flat, DOF-major,
    // environment-fastest nv*batch_size arrays (BatchState's own layout), so
    // one thread per element is enough; no per-robot tree traversal is
    // needed for either.

    template <class T>
    __global__ void simulation_euler_velocity_kernel(int count, T dt, const T* a, T* v)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count) {
            v[index] += dt * a[index];
        }
    }

    // Only valid when nq == nv per coordinate (see benchmark_simulation.hpp):
    // `initial_q`, `q`, `v`, `tau` all share the same nv*batch_size layout.
    template <class T>
    __global__ void simulation_pid_sine_kernel(int count, T amplitude, T omega, T time, T kp, T kd,
        T limit, const T* initial_q, const T* q, const T* v, T* tau)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= count) {
            return;
        }
        const T desired_q = initial_q[index] + amplitude * sin(omega * time);
        const T desired_v = amplitude * omega * cos(omega * time);
        T correction = kp * (desired_q - q[index]) + kd * (desired_v - v[index]);
        correction = correction < -limit ? -limit : (correction > limit ? limit : correction);
        tau[index] += correction;
    }

    constexpr int simulation_block_size = 128;

    int simulation_blocks_for(int count, int block_size)
    {
        return (count + block_size - 1) / block_size;
    }

    template <class T>
    void run_cuda_simulation_model(const Options& options,
        const articulus::benchmarks::SimulationScenario& scenario, const char* label,
        const articulus::Model<double>& host_model_double, std::string_view pose,
        const std::vector<double>& initial_q,
        const std::vector<articulus::SpatialForce<double>>& external_forces)
    {
        const articulus::Model<T> host_model = host_model_double.template cast<T>();
        articulus::cuda::DeviceModel<T> device_model(host_model);
        const articulus::cuda::LaunchConfig launch_config
            = options.threads_per_block == articulus::cuda::LaunchConfig::automatic
            ? articulus::cuda::LaunchConfig::automatic_config()
            : articulus::cuda::LaunchConfig { options.threads_per_block };
        articulus::cuda::Batch<T> batch(device_model, options.robots, launch_config);

        const std::size_t nq = static_cast<std::size_t>(host_model.nq());
        const std::size_t nv = static_cast<std::size_t>(host_model.nv());
        const std::size_t stride = static_cast<std::size_t>(options.robots);

        articulus::BatchState<T> source(host_model, options.robots);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (std::size_t c = 0; c < nq; ++c) {
                source.q_at(static_cast<int>(c))[robot] = static_cast<T>(initial_q[c]);
            }
            for (std::size_t c = 0; c < nv; ++c) {
                source.v_at(static_cast<int>(c))[robot] = T(0);
            }
        }
        batch.upload_state(source);

        if (!external_forces.empty()) {
            std::vector<T> replicated(
                static_cast<std::size_t>(6) * host_model.num_bodies() * stride);
            for (int body = 0; body < host_model.num_bodies(); ++body) {
                const auto& force = external_forces[static_cast<std::size_t>(body)];
                const std::size_t body_offset = static_cast<std::size_t>(body) * 6 * stride;
                for (int robot = 0; robot < options.robots; ++robot) {
                    const std::size_t robot_offset = static_cast<std::size_t>(robot);
                    replicated[body_offset + 0 * stride + robot_offset] = T(force.torque.x);
                    replicated[body_offset + 1 * stride + robot_offset] = T(force.torque.y);
                    replicated[body_offset + 2 * stride + robot_offset] = T(force.torque.z);
                    replicated[body_offset + 3 * stride + robot_offset] = T(force.force.x);
                    replicated[body_offset + 4 * stride + robot_offset] = T(force.force.y);
                    replicated[body_offset + 5 * stride + robot_offset] = T(force.force.z);
                }
            }
            batch.upload_external_forces(replicated);
        }

        // Device-resident copies of the initial state and reference
        // configuration, so a "compute" reset never leaves the device (an
        // "end-to-end" reset instead re-uploads from the host every time,
        // like the other rows in this file).
        std::vector<T> initial_q_flat(nq * stride);
        for (int robot = 0; robot < options.robots; ++robot) {
            for (std::size_t c = 0; c < nq; ++c) {
                initial_q_flat[c * stride + static_cast<std::size_t>(robot)]
                    = static_cast<T>(initial_q[c]);
            }
        }
        T* initial_q_device = articulus::cuda::detail::allocate<T>(nq * stride);
        articulus::cuda::detail::copy_to_device(
            initial_q_device, initial_q_flat.data(), nq * stride);
        T* initial_state_q_device = articulus::cuda::detail::allocate<T>(nq * stride);
        T* initial_state_v_device = articulus::cuda::detail::allocate<T>(nv * stride);
        articulus::cuda::detail::check(cudaMemcpy(initial_state_q_device, batch.q_data(),
                                           nq * stride * sizeof(T), cudaMemcpyDeviceToDevice),
            "simulation initial q snapshot");
        articulus::cuda::detail::check(cudaMemcpy(initial_state_v_device, batch.v_data(),
                                           nv * stride * sizeof(T), cudaMemcpyDeviceToDevice),
            "simulation initial v snapshot");
        T* saved_v_device = articulus::cuda::detail::allocate<T>(nv * stride);

        const int nv_count = static_cast<int>(nv * stride);
        const int blocks = simulation_blocks_for(nv_count, simulation_block_size);
        const T amplitude = T(articulus::benchmarks::pid_amplitude);
        const T omega
            = T(2.0 * articulus::benchmarks::simulation_pi * articulus::benchmarks::pid_frequency);
        const T kp = T(articulus::benchmarks::pid_kp);
        const T kd = T(articulus::benchmarks::pid_kd);
        const T limit = T(articulus::benchmarks::pid_correction_limit);
        const T dt = T(articulus::benchmarks::simulation_timestep);
        double time_value = 0.0;

        // Every device call here (including the memcpy/memset) is issued on
        // the default stream, so they execute in issue order without an
        // explicit host-side sync between them -- using the blocking
        // cudaMemcpy/cudaMemset instead of their Async counterparts would
        // force a CPU/GPU synchronization point on *every* step of every
        // rollout and turn this into a host-launch-overhead benchmark
        // instead of a device-throughput one.
        const auto step_once = [&] {
            articulus::cuda::detail::check(
                cudaMemcpyAsync(saved_v_device, batch.v_data(), nv * stride * sizeof(T),
                    cudaMemcpyDeviceToDevice, nullptr),
                "simulation save v");
            articulus::cuda::detail::check(
                cudaMemsetAsync(batch.v_data(), 0, nv * stride * sizeof(T), nullptr),
                "simulation zero v");
            articulus::cuda::detail::check(
                cudaMemsetAsync(batch.a_data(), 0, nv * stride * sizeof(T), nullptr),
                "simulation zero a");
            batch.invalidate_body_state();
            articulus::cuda::rnea(device_model, batch);
            if (scenario.control == articulus::benchmarks::SimulationControl::FixedPidSine) {
                simulation_pid_sine_kernel<T><<<blocks, simulation_block_size>>>(nv_count,
                    amplitude, omega, T(time_value), kp, kd, limit, initial_q_device,
                    batch.q_data(), saved_v_device, batch.tau_data());
            }
            articulus::cuda::detail::check(
                cudaMemcpyAsync(batch.v_data(), saved_v_device, nv * stride * sizeof(T),
                    cudaMemcpyDeviceToDevice, nullptr),
                "simulation restore v");
            batch.invalidate_body_state();
            articulus::cuda::aba(device_model, batch);
            simulation_euler_velocity_kernel<T>
                <<<blocks, simulation_block_size>>>(nv_count, dt, batch.a_data(), batch.v_data());
            articulus::cuda::integrate(device_model, batch, dt);
            time_value += articulus::benchmarks::simulation_timestep;
        };

        const auto reset_compute = [&] {
            articulus::cuda::detail::check(
                cudaMemcpyAsync(batch.q_data(), initial_state_q_device, nq * stride * sizeof(T),
                    cudaMemcpyDeviceToDevice, nullptr),
                "simulation reset q (device)");
            articulus::cuda::detail::check(
                cudaMemcpyAsync(batch.v_data(), initial_state_v_device, nv * stride * sizeof(T),
                    cudaMemcpyDeviceToDevice, nullptr),
                "simulation reset v (device)");
            batch.invalidate_body_state();
            time_value = 0.0;
        };
        const auto reset_end_to_end = [&] {
            batch.upload_state(source);
            time_value = 0.0;
        };
        const auto rollout = [&] {
            for (int step = 0; step < options.simulation_steps; ++step) {
                step_once();
            }
        };

        const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
        articulus::BatchState<T> destination(host_model, options.robots);
        const auto checksum_now = [&] {
            batch.download_state(destination);
            return articulus::benchmarks::checksum_all_dof(
                destination.a, destination.v, destination.tau, options.robots);
        };
        const auto print_rollout = [&](const char* mode, double ns_per_rollout, double checksum) {
            print_result(options.robots, mode, algorithm.c_str(),
                ns_per_rollout / options.simulation_steps, checksum);
        };

        const double compute_ns = time_cuda(
            [&] {
                reset_compute();
                rollout();
            },
            options.simulation_warmup, options.simulation_iterations);
        print_rollout("compute", compute_ns, checksum_now());

        const double end_to_end_ns = time_end_to_end(
            [&] {
                reset_end_to_end();
                rollout();
            },
            options.simulation_warmup, options.simulation_iterations);
        print_rollout("end-to-end", end_to_end_ns, checksum_now());

        cudaFree(initial_q_device);
        cudaFree(initial_state_q_device);
        cudaFree(initial_state_v_device);
        cudaFree(saved_v_device);
    }

    void run_cuda_simulation(const Options& options, const articulus::benchmarks::UrdfAsset& asset)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        for (const auto& scenario :
            articulus::benchmarks::selected_scenarios(options.simulation_scenario)) {
            auto host_model = articulus::benchmarks::load_urdf_asset(
                asset, options.merge_fixed_joints, scenario.free_floating_base);
            const auto force_links = articulus::benchmarks::external_force_frames(asset.name);
            std::vector<std::string_view> active_force_links;
            std::vector<std::string> force_frames;
            if (articulus::benchmarks::uses_floating_balance(scenario)) {
                active_force_links = force_links;
                force_frames.reserve(force_links.size());
                for (const std::string_view force_link : force_links) {
                    force_frames.push_back(articulus::benchmarks::ensure_articulus_force_frame(
                        host_model, asset.name, force_link));
                }
            }
            const std::string label = "Simulation " + std::string(asset.name);
            for (const std::string_view pose :
                articulus::benchmarks::selected_poses(options.pose, asset.name == "go2")) {
                articulus::BatchState<double> source(host_model, 1);
                articulus::benchmarks::fill_state(host_model, source, pose, false);
                std::vector<double> initial_q(static_cast<std::size_t>(host_model.nq()));
                for (int c = 0; c < host_model.nq(); ++c) {
                    initial_q[static_cast<std::size_t>(c)] = source.q_at(c)[0];
                }
                std::vector<articulus::SpatialForce<double>> external_forces;
                if (articulus::benchmarks::uses_floating_balance(scenario)) {
                    // Panda has a single contact frame: a force-only (3-DoF)
                    // contact can never balance a full 6-DoF wrench with it,
                    // so start directly at the full-wrench fallback (same
                    // heuristic as simulation_benchmark.cpp).
                    const auto wrenches = articulus::benchmarks::solve_static_contact_wrenches(
                        host_model, initial_q.data(), force_frames, asset.name == "panda");
                    external_forces = articulus::benchmarks::combine_frame_external_forces(
                        host_model, force_frames, wrenches);
                }

                std::cout << "\n"
                          << label << " [pose=" << pose << ", scenario=" << scenario.name << "] ("
                          << host_model.nv() << " DoF, " << host_model.num_bodies() << " bodies)\n"
                          << "semi-implicit Euler: " << options.simulation_steps
                          << " steps, dt=" << std::defaultfloat << std::setprecision(6)
                          << articulus::benchmarks::simulation_timestep << " s\n"
                          << "backend   robots    algorithm           mode       time\n";

                if (options.precision == "double" || options.precision == "both") {
                    backend_label = "CUDA-f64";
                    run_cuda_simulation_model<double>(options, scenario, label.c_str(), host_model,
                        pose, initial_q, external_forces);
                }
                if (options.precision == "float" || options.precision == "both") {
                    backend_label = "CUDA-f32";
                    run_cuda_simulation_model<float>(options, scenario, label.c_str(), host_model,
                        pose, initial_q, external_forces);
                }
            }
        }
#else
        (void)options;
        (void)asset;
#endif
    }

} // namespace

namespace
{

    void run_suite(const Options& options)
    {
        if (options.model == "arm" || options.model == "chain" || options.model == "all") {
            auto host_model = articulus::benchmarks::make_arm_model<double>();
            const auto targets = articulus::benchmarks::add_benchmark_targets(host_model);
            for (const std::string_view pose :
                articulus::benchmarks::selected_poses(options.pose, false)) {
                run_precisions(options, "Articulus 7-DoF arm", host_model, pose, targets);
            }
        }

        for (const auto& asset : articulus::benchmarks::urdf_assets) {
            if (options.model != asset.name && options.model != "all") {
                continue;
            }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            auto host_model = articulus::benchmarks::load_urdf_asset(
                asset, options.merge_fixed_joints, options.free_floating_base);
            const auto targets = articulus::benchmarks::add_benchmark_targets(host_model);
            const std::string label = "Articulus " + std::string(asset.name);
            for (const std::string_view pose :
                articulus::benchmarks::selected_poses(options.pose, asset.name == "go2")) {
                run_precisions(options, label.c_str(), host_model, pose, targets);
            }
            run_cuda_simulation(options, asset);
#else
            if (options.model == asset.name) {
                throw std::runtime_error(
                    "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
            }
#endif
        }
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        run_suite(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
