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
#include <vector>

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
        // Scalar type of the device computation: "double", "float", or "both".
        std::string precision { "double" };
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
            } else if (argument == "--precision" && index + 1 < argc) {
                options.precision = argv[++index];
                if (options.precision != "double" && options.precision != "float"
                    && options.precision != "both") {
                    throw std::invalid_argument("--precision must be float, double, or both");
                }
            } else if (argument == "--threads" && index + 1 < argc) {
                options.threads_per_block = parse_positive(argv[++index], "--threads");
            } else if (argument == "--help") {
                std::cout << "Options: --model arm|a1|g1|go2|panda|talos|all "
                             "--pose neutral|standing|crouched|all --robots N --warmup N "
                             "--iterations N --merge-fixed on|off "
                             "--free-floating-base on|off --threads N "
                             "--precision float|double|both\n";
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
        benchmark_body_jacobian("BodyJac-W", articulus::ReferenceFrame::World);
        benchmark_frame_jacobian("FrameJac-L", articulus::ReferenceFrame::Local);
        benchmark_frame_jacobian("FrameJac-W", articulus::ReferenceFrame::World);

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
