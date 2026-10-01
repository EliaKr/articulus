#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"

#include <Eigen/Geometry>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#endif

#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

    using articulus::benchmarks::BenchmarkOptions;
    using articulus::benchmarks::KinematicsTargets;

    template <class T> double pose_checksum(const articulus::SE3<T>& pose)
    {
        return static_cast<double>(pose.translation.x + pose.translation.y + pose.translation.z
            + pose.rotation.matrix()(0, 0));
    }

    template <class T> double motion_checksum(const articulus::SpatialMotion<T>& motion)
    {
        return static_cast<double>(motion.angular.x + motion.angular.y + motion.angular.z
            + motion.linear.x + motion.linear.y + motion.linear.z);
    }

    // A row that reports only the compute time. Used for the "-cached" Jacobian
    // variants, whose end-to-end time would duplicate the standard row's.
    template <class Compute>
    void benchmark_host_compute_only(const BenchmarkOptions& options, const char* backend,
        int robots, const char* algorithm, Compute compute)
    {
        double checksum = 0.0;
        const double compute_time = articulus::benchmarks::time_host(
            std::move(compute), options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result(
            backend, robots, "compute", algorithm, compute_time, checksum);
    }

    template <class Compute, class EndToEnd>
    void benchmark_host_operation(const BenchmarkOptions& options, const char* backend, int robots,
        const char* algorithm, Compute compute, EndToEnd end_to_end)
    {
        double checksum = 0.0;
        const double compute_time = articulus::benchmarks::time_host(
            std::move(compute), options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result(
            backend, robots, "compute", algorithm, compute_time, checksum);

        const double end_to_end_time = articulus::benchmarks::time_host(
            std::move(end_to_end), options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result(
            backend, robots, "end-to-end", algorithm, end_to_end_time, checksum);
    }

    template <class T>
    void benchmark_cpu_kinematics(const BenchmarkOptions& options, const articulus::Model<T>& model,
        const KinematicsTargets& targets, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);

        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(model.nv()));
        std::vector<T> a(static_cast<std::size_t>(model.nv()));
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = source.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = source.v_at(coordinate)[0];
            a[static_cast<std::size_t>(coordinate)] = source.a_at(coordinate)[0];
        }
        const std::vector<T> input_q = q;
        const std::vector<T> input_v = v;
        const std::vector<T> input_a = a;

        std::vector<articulus::SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()));
        std::vector<articulus::SE3<T>> frame_poses(static_cast<std::size_t>(model.num_frames()));
        std::vector<articulus::SpatialMotion<T>> body_motions(
            static_cast<std::size_t>(model.num_bodies()));
        std::vector<articulus::SpatialMotion<T>> frame_motions(
            static_cast<std::size_t>(model.num_frames()));
        std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv());

        const auto reset_q = [&] { std::copy(input_q.begin(), input_q.end(), q.begin()); };
        const auto reset_qv = [&] {
            reset_q();
            std::copy(input_v.begin(), input_v.end(), v.begin());
        };
        const auto reset_qva = [&] {
            reset_qv();
            std::copy(input_a.begin(), input_a.end(), a.begin());
        };

        benchmark_host_operation(
            options, "CPU", 1, "FK",
            [&] {
                articulus::forward_kinematics(model, workspace, q.data());
                return pose_checksum(workspace.pose[targets.body]);
            },
            [&] {
                reset_q();
                articulus::forward_kinematics(model, workspace, q.data(), body_poses.data());
                return pose_checksum(body_poses[targets.body]);
            });

        articulus::forward_kinematics(model, workspace, q.data());
        benchmark_host_operation(
            options, "CPU", 1, "FramePose",
            [&] {
                articulus::update_frames(model, workspace);
                return pose_checksum(workspace.frame_pose[targets.frame]);
            },
            [&] {
                reset_q();
                articulus::forward_kinematics(model, workspace, q.data());
                articulus::update_frames(model, workspace, frame_poses.data());
                return pose_checksum(frame_poses[targets.frame]);
            });

        benchmark_host_operation(
            options, "CPU", 1, "FK+Frames",
            [&] {
                articulus::forward_frame_kinematics(model, workspace, q.data());
                return pose_checksum(workspace.pose[targets.body])
                    + pose_checksum(workspace.frame_pose[targets.frame]);
            },
            [&] {
                reset_q();
                articulus::forward_frame_kinematics(
                    model, workspace, q.data(), body_poses.data(), frame_poses.data());
                return pose_checksum(body_poses[targets.body])
                    + pose_checksum(frame_poses[targets.frame]);
            });

        benchmark_host_operation(
            options, "CPU", 1, "BodyVel",
            [&] {
                articulus::forward_velocities(model, workspace, q.data(), v.data());
                return motion_checksum(workspace.v[targets.body]);
            },
            [&] {
                reset_qv();
                articulus::forward_velocities(
                    model, workspace, q.data(), v.data(), body_motions.data());
                return motion_checksum(body_motions[targets.body]);
            });

        articulus::forward_velocities(model, workspace, q.data(), v.data());
        benchmark_host_operation(
            options, "CPU", 1, "FrameVelAll",
            [&] {
                articulus::update_frame_velocities(model, workspace);
                return motion_checksum(workspace.frame_v[targets.frame]);
            },
            [&] {
                reset_qv();
                articulus::forward_frame_velocities(model, workspace, q.data(), v.data(),
                    body_motions.data(), frame_motions.data());
                return motion_checksum(frame_motions[targets.frame]);
            });

        benchmark_host_operation(
            options, "CPU", 1, "FrameVelTarget",
            [&] {
                return motion_checksum(articulus::frame_velocity(model, workspace, targets.frame));
            },
            [&] {
                reset_qv();
                articulus::forward_velocities(model, workspace, q.data(), v.data());
                return motion_checksum(articulus::frame_velocity(model, workspace, targets.frame));
            });

        benchmark_host_operation(
            options, "CPU", 1, "BodyAcc",
            [&] {
                articulus::forward_accelerations(model, workspace, q.data(), v.data(), a.data());
                return motion_checksum(workspace.a[targets.body]);
            },
            [&] {
                reset_qva();
                articulus::forward_accelerations(
                    model, workspace, q.data(), v.data(), a.data(), body_motions.data());
                return motion_checksum(body_motions[targets.body]);
            });

        articulus::forward_accelerations(model, workspace, q.data(), v.data(), a.data());
        benchmark_host_operation(
            options, "CPU", 1, "FrameAccAll",
            [&] {
                articulus::update_frame_accelerations(model, workspace);
                return motion_checksum(workspace.frame_a[targets.frame]);
            },
            [&] {
                reset_qva();
                articulus::forward_frame_accelerations(model, workspace, q.data(), v.data(),
                    a.data(), body_motions.data(), frame_motions.data());
                return motion_checksum(frame_motions[targets.frame]);
            });

        benchmark_host_operation(
            options, "CPU", 1, "FrameAccTarget",
            [&] {
                return motion_checksum(
                    articulus::frame_acceleration(model, workspace, targets.frame));
            },
            [&] {
                reset_qva();
                articulus::forward_accelerations(model, workspace, q.data(), v.data(), a.data());
                return motion_checksum(
                    articulus::frame_acceleration(model, workspace, targets.frame));
            });

        const auto benchmark_body_jacobian
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_host_operation(
                      options, "CPU", 1, algorithm,
                      [&] {
                          articulus::body_jacobian(
                              model, workspace, q.data(), targets.body, jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      },
                      [&] {
                          reset_q();
                          articulus::body_jacobian(
                              model, workspace, q.data(), targets.body, jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      });
              };
        const auto benchmark_frame_jacobian
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_host_operation(
                      options, "CPU", 1, algorithm,
                      [&] {
                          articulus::frame_jacobian(model, workspace, q.data(), targets.frame,
                              jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      },
                      [&] {
                          reset_q();
                          articulus::frame_jacobian(model, workspace, q.data(), targets.frame,
                              jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      });
              };

        benchmark_host_operation(
            options, "CPU", 1, "JacobianTree",
            [&] {
                workspace.invalidate_jacobians();
                articulus::compute_jacobians(model, workspace);
                return motion_checksum(workspace.joint_columns(targets.body)[0]);
            },
            [&] {
                reset_q();
                articulus::compute_jacobians(model, workspace, q.data());
                return motion_checksum(workspace.joint_columns(targets.body)[0]);
            });
        benchmark_body_jacobian("BodyJac-L", articulus::ReferenceFrame::Local);
        benchmark_body_jacobian("BodyJac-W", articulus::ReferenceFrame::LocalWorldAligned);
        benchmark_frame_jacobian("FrameJac-L", articulus::ReferenceFrame::Local);
        benchmark_frame_jacobian("FrameJac-W", articulus::ReferenceFrame::LocalWorldAligned);

        // "-cached": the body poses are already valid, so there is no support-path
        // FK. The rows above recompute it from q, as Pinocchio's
        // computeJointJacobian(q) does; compare rows of the same kind only.
        articulus::forward_kinematics(model, workspace, q.data());
        benchmark_host_compute_only(options, "CPU", 1, "BodyJac-L-cached", [&] {
            articulus::body_jacobian(
                model, workspace, targets.body, jacobian.data(), articulus::ReferenceFrame::Local);
            return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
        });
        benchmark_host_compute_only(options, "CPU", 1, "FrameJac-L-cached", [&] {
            articulus::frame_jacobian(
                model, workspace, targets.frame, jacobian.data(), articulus::ReferenceFrame::Local);
            return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
        });
    }

    template <class T, int Width>
    void benchmark_simd_kinematics(const BenchmarkOptions& options,
        const articulus::Model<T>& model, const KinematicsTargets& targets, std::string_view pose)
    {
        const int robots = options.robots;
        articulus::BatchState<T> source(model, robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
        articulus::simd::BatchView<T, Width> view(model, workspace, source);
        articulus::simd::Batch<T, Width> batch(model, robots, options.threads);

        std::vector<articulus::SE3<T>> body_poses(
            static_cast<std::size_t>(model.num_bodies()) * robots);
        std::vector<articulus::SE3<T>> frame_poses(
            static_cast<std::size_t>(model.num_frames()) * robots);
        std::vector<articulus::SpatialMotion<T>> body_motions(
            static_cast<std::size_t>(model.num_bodies()) * robots);
        std::vector<articulus::SpatialMotion<T>> frame_motions(
            static_cast<std::size_t>(model.num_frames()) * robots);
        std::vector<articulus::SpatialMotion<T>> target_frame_motion(robots);
        std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv() * robots);
        const auto body_index = [=](int body) { return static_cast<std::size_t>(body) * robots; };
        const auto frame_index
            = [=](int frame) { return static_cast<std::size_t>(frame) * robots; };

        benchmark_host_operation(
            options, "SIMD", robots, "FK",
            [&] {
                articulus::simd::forward_kinematics(model, view);
                return pose_checksum(view.workspace().body_pose(targets.body, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_kinematics(model, batch);
                batch.download_body_poses(body_poses);
                return pose_checksum(body_poses[body_index(targets.body)]);
            });

        articulus::simd::forward_kinematics(model, view);
        benchmark_host_operation(
            options, "SIMD", robots, "FramePose",
            [&] {
                articulus::simd::update_frames(model, view);
                return pose_checksum(view.workspace().frame_pose(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_kinematics(model, batch);
                articulus::simd::update_frames(model, batch);
                batch.download_frame_poses(frame_poses);
                return pose_checksum(frame_poses[frame_index(targets.frame)]);
            });

        benchmark_host_operation(
            options, "SIMD", robots, "FK+Frames",
            [&] {
                articulus::simd::forward_frame_kinematics(model, view);
                return pose_checksum(view.workspace().body_pose(targets.body, 0))
                    + pose_checksum(view.workspace().frame_pose(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_frame_kinematics(model, batch);
                batch.download_body_poses(body_poses);
                batch.download_frame_poses(frame_poses);
                return pose_checksum(body_poses[body_index(targets.body)])
                    + pose_checksum(frame_poses[frame_index(targets.frame)]);
            });

        benchmark_host_operation(
            options, "SIMD", robots, "BodyVel",
            [&] {
                articulus::simd::forward_velocities(model, view);
                return motion_checksum(view.workspace().body_velocity(targets.body, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_velocities(model, batch);
                batch.download_body_velocities(body_motions);
                return motion_checksum(body_motions[body_index(targets.body)]);
            });

        articulus::simd::forward_velocities(model, view);
        benchmark_host_operation(
            options, "SIMD", robots, "FrameVelAll",
            [&] {
                articulus::simd::update_frame_velocities(model, view);
                return motion_checksum(view.workspace().frame_velocity(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_frame_velocities(model, batch);
                batch.download_frame_velocities(frame_motions);
                return motion_checksum(frame_motions[frame_index(targets.frame)]);
            });

        benchmark_host_operation(
            options, "SIMD", robots, "FrameVelTarget",
            [&] {
                articulus::simd::frame_velocity(model, view, targets.frame);
                return motion_checksum(view.workspace().frame_velocity(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_velocities(model, batch);
                articulus::simd::frame_velocity(
                    model, batch, targets.frame, target_frame_motion.data());
                return motion_checksum(target_frame_motion[0]);
            });

        benchmark_host_operation(
            options, "SIMD", robots, "BodyAcc",
            [&] {
                articulus::simd::forward_accelerations(model, view);
                return motion_checksum(view.workspace().body_acceleration(targets.body, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_accelerations(model, batch);
                batch.download_body_accelerations(body_motions);
                return motion_checksum(body_motions[body_index(targets.body)]);
            });

        articulus::simd::forward_accelerations(model, view);
        benchmark_host_operation(
            options, "SIMD", robots, "FrameAccAll",
            [&] {
                articulus::simd::update_frame_accelerations(model, view);
                return motion_checksum(view.workspace().frame_acceleration(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_frame_accelerations(model, batch);
                batch.download_frame_accelerations(frame_motions);
                return motion_checksum(frame_motions[frame_index(targets.frame)]);
            });

        benchmark_host_operation(
            options, "SIMD", robots, "FrameAccTarget",
            [&] {
                articulus::simd::frame_acceleration(model, view, targets.frame);
                return motion_checksum(view.workspace().frame_acceleration(targets.frame, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::forward_accelerations(model, batch);
                articulus::simd::frame_acceleration(
                    model, batch, targets.frame, target_frame_motion.data());
                return motion_checksum(target_frame_motion[0]);
            });

        const auto benchmark_body_jacobian
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_host_operation(
                      options, "SIMD", robots, algorithm,
                      [&] {
                          // From q, so the support-path FK is included, like the
                          // scalar and Pinocchio rows.
                          articulus::simd::body_jacobian(model, workspace, source.q.data(),
                              targets.body, jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      },
                      [&] {
                          batch.upload_state(source);
                          articulus::simd::body_jacobian(model, batch, targets.body, reference);
                          batch.download_jacobian(jacobian);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      });
              };
        const auto benchmark_frame_jacobian
            = [&](const char* algorithm, articulus::ReferenceFrame reference) {
                  benchmark_host_operation(
                      options, "SIMD", robots, algorithm,
                      [&] {
                          articulus::simd::frame_jacobian(model, workspace, source.q.data(),
                              targets.frame, jacobian.data(), reference);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      },
                      [&] {
                          batch.upload_state(source);
                          articulus::simd::frame_jacobian(model, batch, targets.frame, reference);
                          batch.download_jacobian(jacobian);
                          return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
                      });
              };

        benchmark_host_operation(
            options, "SIMD", robots, "JacobianTree",
            [&] {
                workspace.invalidate_jacobians();
                articulus::simd::compute_jacobians(model, workspace);
                return motion_checksum(workspace.joint_jacobian(targets.body, 0, 0));
            },
            [&] {
                batch.upload_state(source);
                articulus::simd::compute_jacobians(model, batch);
                return motion_checksum(batch.workspace().joint_jacobian(targets.body, 0, 0));
            });
        benchmark_body_jacobian("BodyJac-L", articulus::ReferenceFrame::Local);
        benchmark_body_jacobian("BodyJac-W", articulus::ReferenceFrame::LocalWorldAligned);
        benchmark_frame_jacobian("FrameJac-L", articulus::ReferenceFrame::Local);
        benchmark_frame_jacobian("FrameJac-W", articulus::ReferenceFrame::LocalWorldAligned);

        // "-cached": poses already valid, no support-path FK (see the scalar rows).
        articulus::simd::forward_kinematics(model, view);
        benchmark_host_compute_only(options, "SIMD", robots, "BodyJac-L-cached", [&] {
            articulus::simd::body_jacobian(
                model, view, targets.body, jacobian.data(), articulus::ReferenceFrame::Local);
            return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
        });
        benchmark_host_compute_only(options, "SIMD", robots, "FrameJac-L-cached", [&] {
            articulus::simd::frame_jacobian(
                model, view, targets.frame, jacobian.data(), articulus::ReferenceFrame::Local);
            return static_cast<double>(jacobian.empty() ? T(0) : jacobian[0]);
        });
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    struct PinocchioTargets
    {
        pinocchio::JointIndex body { 0 };
        pinocchio::FrameIndex body_frame { 0 };
        pinocchio::FrameIndex frame { 0 };
    };

    double pinocchio_pose_checksum(const pinocchio::SE3& pose)
    {
        return pose.translation().sum() + pose.rotation()(0, 0);
    }

    double pinocchio_motion_checksum(const pinocchio::Motion& motion)
    {
        return motion.angular().sum() + motion.linear().sum();
    }

    PinocchioTargets add_pinocchio_targets(const articulus::Model<double>& model,
        pinocchio::Model& pinocchio_model, const KinematicsTargets& targets)
    {
        const std::string& name = model.joint_info()[targets.body].name;
        const pinocchio::JointIndex body = pinocchio_model.getJointId(name);
        if (body == 0 || body >= static_cast<pinocchio::JointIndex>(pinocchio_model.njoints)) {
            throw std::runtime_error("Could not map benchmark body to Pinocchio: " + name
                + " (id=" + std::to_string(body)
                + ", joints=" + std::to_string(pinocchio_model.njoints) + ")");
        }
        const pinocchio::SE3 frame_pose(
            Eigen::AngleAxisd(0.18, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
            Eigen::Vector3d(0.12, -0.04, 0.08));
        const pinocchio::FrameIndex body_frame = pinocchio_model.addFrame(pinocchio::Frame(
            "articulus_benchmark_body", body, pinocchio::SE3::Identity(), pinocchio::OP_FRAME));
        const pinocchio::FrameIndex frame = pinocchio_model.addFrame(
            pinocchio::Frame("articulus_benchmark_tool", body, frame_pose, pinocchio::OP_FRAME));
        return { body, body_frame, frame };
    }

    template <class Function>
    void benchmark_pinocchio_operation(
        const BenchmarkOptions& options, const char* algorithm, Function function)
    {
        double checksum = 0.0;
        const double time = articulus::benchmarks::time_host(
            std::move(function), options.warmup, options.iterations, checksum);
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", algorithm, time, checksum);
    }

    void benchmark_pinocchio_kinematics(const BenchmarkOptions& options, const char* label,
        const articulus::Model<double>& model, pinocchio::Model& pinocchio_model,
        const PinocchioTargets& targets, std::string_view pose)
    {
        articulus::benchmarks::check_pinocchio_dimensions(model, pinocchio_model, label);
        pinocchio::Data data(pinocchio_model);
        articulus::BatchState<double> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        Eigen::VectorXd q(pinocchio_model.nq);
        Eigen::VectorXd v(pinocchio_model.nv);
        Eigen::VectorXd a(pinocchio_model.nv);
        Eigen::VectorXd tau(pinocchio_model.nv);
        articulus::benchmarks::copy_state_to_pinocchio(
            model, pinocchio_model, source, q, v, a, tau);

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend      robots    algorithm           mode       time\n";

        benchmark_pinocchio_operation(options, "FK", [&] {
            pinocchio::forwardKinematics(pinocchio_model, data, q);
            return pinocchio_pose_checksum(data.oMi[targets.body]);
        });

        pinocchio::forwardKinematics(pinocchio_model, data, q);
        benchmark_pinocchio_operation(options, "FramePose", [&] {
            pinocchio::updateFramePlacements(pinocchio_model, data);
            return pinocchio_pose_checksum(data.oMf[targets.frame]);
        });
        benchmark_pinocchio_operation(options, "FK+Frames", [&] {
            pinocchio::framesForwardKinematics(pinocchio_model, data, q);
            return pinocchio_pose_checksum(data.oMi[targets.body])
                + pinocchio_pose_checksum(data.oMf[targets.frame]);
        });

        pinocchio::forwardKinematics(pinocchio_model, data, q, v);
        benchmark_pinocchio_operation(options, "BodyVel", [&] {
            pinocchio::forwardKinematics(pinocchio_model, data, q, v);
            return pinocchio_motion_checksum(data.v[targets.body]);
        });
        benchmark_pinocchio_operation(options, "FrameVelTarget", [&] {
            return pinocchio_motion_checksum(pinocchio::getFrameVelocity(
                pinocchio_model, data, targets.frame, pinocchio::LOCAL));
        });
        benchmark_pinocchio_operation(options, "BodyAcc", [&] {
            pinocchio::forwardKinematics(pinocchio_model, data, q, v, a);
            return pinocchio_motion_checksum(data.a[targets.body]);
        });

        pinocchio::forwardKinematics(pinocchio_model, data, q, v, a);
        benchmark_pinocchio_operation(options, "FrameAccTarget", [&] {
            return pinocchio_motion_checksum(pinocchio::getFrameAcceleration(
                pinocchio_model, data, targets.frame, pinocchio::LOCAL));
        });
        const auto benchmark_body_jacobian
            = [&](const char* algorithm, pinocchio::ReferenceFrame reference) {
                  Eigen::Matrix<double, 6, Eigen::Dynamic> target_jacobian
                      = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, pinocchio_model.nv);
                  benchmark_pinocchio_operation(options, algorithm, [&] {
                      target_jacobian.setZero();
                      if (reference == pinocchio::LOCAL) {
                          pinocchio::computeJointJacobian(
                              pinocchio_model, data, q, targets.body, target_jacobian);
                      } else {
                          pinocchio::computeFrameJacobian(pinocchio_model, data, q,
                              targets.body_frame, pinocchio::LOCAL_WORLD_ALIGNED, target_jacobian);
                      }
                      return target_jacobian(3, 0);
                  });
              };
        const auto benchmark_frame_jacobian
            = [&](const char* algorithm, pinocchio::ReferenceFrame reference) {
                  Eigen::Matrix<double, 6, Eigen::Dynamic> target_jacobian
                      = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, pinocchio_model.nv);
                  benchmark_pinocchio_operation(options, algorithm, [&] {
                      target_jacobian.setZero();
                      pinocchio::computeFrameJacobian(pinocchio_model, data, q, targets.frame,
                          reference == pinocchio::LOCAL ? pinocchio::LOCAL
                                                        : pinocchio::LOCAL_WORLD_ALIGNED,
                          target_jacobian);
                      return target_jacobian(3, 0);
                  });
              };
        benchmark_pinocchio_operation(options, "JacobianTree", [&] {
            pinocchio::computeJointJacobians(pinocchio_model, data, q);
            return data.J(0, 0);
        });
        pinocchio::forwardKinematics(pinocchio_model, data, q);
        benchmark_pinocchio_operation(options, "JacobianTreeCached", [&] {
            pinocchio::computeJointJacobians(pinocchio_model, data);
            return data.J(0, 0);
        });
        benchmark_body_jacobian("BodyJac-L", pinocchio::LOCAL);
        benchmark_body_jacobian("BodyJac-W", pinocchio::WORLD);
        benchmark_frame_jacobian("FrameJac-L", pinocchio::LOCAL);
        benchmark_frame_jacobian("FrameJac-W", pinocchio::WORLD);
    }
#endif

    template <class T>
    void run_model(const BenchmarkOptions& options, const char* label,
        articulus::Model<T> model, std::string_view pose
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        ,
        pinocchio::Model* pinocchio_model
#endif
    )
    {
        const KinematicsTargets targets = articulus::benchmarks::add_benchmark_targets(model);
        articulus::benchmarks::print_model_header(label, model, pose);
        benchmark_cpu_kinematics(options, model, targets, pose);
        benchmark_simd_kinematics<T, articulus::simd::native_width_v<T>>(
            options, model, targets, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        if constexpr (std::is_same_v<T, double>) {
            if (pinocchio_model == nullptr) {
                return;
            }
            const PinocchioTargets pin_targets
                = add_pinocchio_targets(model, *pinocchio_model, targets);
            // `label` is always "Articulus <name>" (see the call sites below);
            // strip that prefix instead of prepending "Pinocchio " onto it
            // directly, which would otherwise produce "Pinocchio Articulus
            // <name>" -- a header make_tables.py's parser cannot attribute to
            // any model, silently dropping every Pinocchio kinematics row.
            constexpr std::string_view articulus_prefix = "Articulus ";
            std::string_view model_name = label;
            if (model_name.starts_with(articulus_prefix)) {
                model_name.remove_prefix(articulus_prefix.size());
            }
            const std::string pinocchio_label = "Pinocchio " + std::string(model_name);
            benchmark_pinocchio_kinematics(
                options, pinocchio_label.c_str(), model, *pinocchio_model, pin_targets, pose);
        }
#else
        (void)label;
#endif
    }

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        auto pinocchio_model = articulus::benchmarks::make_pinocchio_arm_model();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            run_model(options, "Articulus 7-DoF arm",
                articulus::benchmarks::make_arm_model<T>(), pose, &pinocchio_model);
        }
#else
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            run_model(options, "Articulus 7-DoF arm",
                articulus::benchmarks::make_arm_model<T>(), pose);
        }
#endif
    }

    template <class T> void run_urdf_asset_precision(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        for (const std::string_view pose :
            articulus::benchmarks::selected_poses(options, asset.name == "go2")) {
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                articulus::benchmarks::urdf_asset_path(asset), options.free_floating_base);
            run_model(options, (std::string("Articulus ") + std::string(asset.name)).c_str(),
                articulus::benchmarks::load_urdf_asset_as<T>(
                    asset, options.merge_fixed_joints, options.free_floating_base),
                pose, &pinocchio_model);
#else
            run_model(options, (std::string("Articulus ") + std::string(asset.name)).c_str(),
                articulus::benchmarks::load_urdf_asset_as<T>(
                    asset, options.merge_fixed_joints, options.free_floating_base),
                pose);
#endif
        }
#else
        (void)options;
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
            if (articulus::benchmarks::requests_model(options, asset.name)) {
                run_urdf_asset(options, asset);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
