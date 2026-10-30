// kinematics: poses, velocities and accelerations of the target body and frame.
//
//   FK              body poses                  FramePose       frame poses (poses cached)
//   FK+Frames       body and frame poses        BodyVel         body velocities
//   FrameVelAll     every frame's velocity      FrameVelTarget  the target frame's velocity
//   BodyAcc         body accelerations          FrameAccAll     every frame's acceleration
//   FrameAccTarget  the target frame's acceleration
//
// The *All and *Target rows reuse the body velocities/accelerations already computed (their
// "end-to-end" rows recompute them). Every checksum covers the target body's and/or frame's
// result, which Pinocchio computes too.

#include "families.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        // A "compute" and an "end-to-end" row whose outputs live in different places.
        template <class Compute, class ComputeSum, class EndToEnd, class EndToEndSum>
        void rows(const Options& options, std::string_view backend, int robots,
            std::string_view algorithm, Compute&& compute, ComputeSum&& compute_sum,
            EndToEnd&& end_to_end, EndToEndSum&& end_to_end_sum)
        {
            host_row(options, backend, robots, "compute", algorithm, compute, compute_sum);
            host_row(options, backend, robots, "end-to-end", algorithm, end_to_end, end_to_end_sum);
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            Workspace<T> workspace(model);
            const RobotInputs<T> input = first_robot(model, state);
            RobotInputs<T> in = input;
            std::vector<SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()));
            std::vector<SE3<T>> frame_poses(static_cast<std::size_t>(model.num_frames()));
            std::vector<SpatialMotion<T>> body_motions(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<SpatialMotion<T>> frame_motions(
                static_cast<std::size_t>(model.num_frames()));
            SpatialMotion<T> target_motion { };
            const auto reset = [&] {
                std::copy(input.q.begin(), input.q.end(), in.q.begin());
                std::copy(input.v.begin(), input.v.end(), in.v.begin());
                std::copy(input.a.begin(), input.a.end(), in.a.begin());
            };
            const auto body = static_cast<std::size_t>(target.body);
            const auto frame = static_cast<std::size_t>(target.frame);
            const T* q = in.q.data();
            const T* v = in.v.data();
            const T* a = in.a.data();

            rows(
                options, "CPU", 1, "FK",
                [&] { articulus::forward_kinematics(model, workspace, q); },
                [&] { return pose_checksum(workspace.pose[body]); },
                [&] {
                    reset();
                    articulus::forward_kinematics(model, workspace, q, body_poses.data());
                },
                [&] { return pose_checksum(body_poses[body]); });

            articulus::forward_kinematics(model, workspace, q);
            rows(
                options, "CPU", 1, "FramePose", [&] { articulus::update_frames(model, workspace); },
                [&] { return pose_checksum(workspace.frame_pose[frame]); },
                [&] {
                    reset();
                    articulus::forward_kinematics(model, workspace, q);
                    articulus::update_frames(model, workspace, frame_poses.data());
                },
                [&] { return pose_checksum(frame_poses[frame]); });

            rows(
                options, "CPU", 1, "FK+Frames",
                [&] { articulus::forward_frame_kinematics(model, workspace, q); },
                [&] {
                    return pose_checksum(workspace.pose[body])
                        + pose_checksum(workspace.frame_pose[frame]);
                },
                [&] {
                    reset();
                    articulus::forward_frame_kinematics(
                        model, workspace, q, body_poses.data(), frame_poses.data());
                },
                [&] {
                    return pose_checksum(body_poses[body]) + pose_checksum(frame_poses[frame]);
                });

            rows(
                options, "CPU", 1, "BodyVel",
                [&] { articulus::forward_velocities(model, workspace, q, v); },
                [&] { return motion_checksum(workspace.v[body]); },
                [&] {
                    reset();
                    articulus::forward_velocities(model, workspace, q, v, body_motions.data());
                },
                [&] { return motion_checksum(body_motions[body]); });

            articulus::forward_velocities(model, workspace, q, v);
            rows(
                options, "CPU", 1, "FrameVelAll",
                [&] { articulus::update_frame_velocities(model, workspace); },
                [&] { return motion_checksum(workspace.frame_v[frame]); },
                [&] {
                    reset();
                    articulus::forward_frame_velocities(
                        model, workspace, q, v, body_motions.data(), frame_motions.data());
                },
                [&] { return motion_checksum(frame_motions[frame]); });

            const auto target_velocity = [&] {
                target_motion = articulus::frame_velocity(model, workspace, target.frame);
            };
            rows(
                options, "CPU", 1, "FrameVelTarget", target_velocity,
                [&] { return motion_checksum(target_motion); },
                [&] {
                    reset();
                    articulus::forward_velocities(model, workspace, q, v);
                    target_velocity();
                },
                [&] { return motion_checksum(target_motion); });

            rows(
                options, "CPU", 1, "BodyAcc",
                [&] { articulus::forward_accelerations(model, workspace, q, v, a); },
                [&] { return motion_checksum(workspace.a[body]); },
                [&] {
                    reset();
                    articulus::forward_accelerations(
                        model, workspace, q, v, a, body_motions.data());
                },
                [&] { return motion_checksum(body_motions[body]); });

            articulus::forward_accelerations(model, workspace, q, v, a);
            rows(
                options, "CPU", 1, "FrameAccAll",
                [&] { articulus::update_frame_accelerations(model, workspace); },
                [&] { return motion_checksum(workspace.frame_a[frame]); },
                [&] {
                    reset();
                    articulus::forward_frame_accelerations(
                        model, workspace, q, v, a, body_motions.data(), frame_motions.data());
                },
                [&] { return motion_checksum(frame_motions[frame]); });

            const auto target_acceleration = [&] {
                target_motion = articulus::frame_acceleration(model, workspace, target.frame);
            };
            rows(
                options, "CPU", 1, "FrameAccTarget", target_acceleration,
                [&] { return motion_checksum(target_motion); },
                [&] {
                    reset();
                    articulus::forward_accelerations(model, workspace, q, v, a);
                    target_acceleration();
                },
                [&] { return motion_checksum(target_motion); });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int robots = options.robots;
            BatchState<T> work = state;
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            articulus::simd::BatchView<T, Width> view(model, workspace, work);
            articulus::simd::Batch<T, Width> batch(model, robots, options.threads);
            const auto& ws = view.workspace();
            std::vector<SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()) * robots);
            std::vector<SE3<T>> frame_poses(static_cast<std::size_t>(model.num_frames()) * robots);
            std::vector<SpatialMotion<T>> body_motions(
                static_cast<std::size_t>(model.num_bodies()) * robots);
            std::vector<SpatialMotion<T>> frame_motions(
                static_cast<std::size_t>(model.num_frames()) * robots);
            std::vector<SpatialMotion<T>> target_motion(static_cast<std::size_t>(robots));
            // Robot 0 of the target body/frame in a downloaded body-major array.
            const std::size_t body = static_cast<std::size_t>(target.body) * robots;
            const std::size_t frame = static_cast<std::size_t>(target.frame) * robots;

            rows(
                options, "SIMD", robots, "FK",
                [&] { articulus::simd::forward_kinematics(model, view); },
                [&] { return pose_checksum(ws.body_pose(target.body, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_kinematics(model, batch);
                    batch.download_body_poses(body_poses);
                },
                [&] { return pose_checksum(body_poses[body]); });

            articulus::simd::forward_kinematics(model, view);
            rows(
                options, "SIMD", robots, "FramePose",
                [&] { articulus::simd::update_frames(model, view); },
                [&] { return pose_checksum(ws.frame_pose(target.frame, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_kinematics(model, batch);
                    articulus::simd::update_frames(model, batch);
                    batch.download_frame_poses(frame_poses);
                },
                [&] { return pose_checksum(frame_poses[frame]); });

            rows(
                options, "SIMD", robots, "FK+Frames",
                [&] { articulus::simd::forward_frame_kinematics(model, view); },
                [&] {
                    return pose_checksum(ws.body_pose(target.body, 0))
                        + pose_checksum(ws.frame_pose(target.frame, 0));
                },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_frame_kinematics(model, batch);
                    batch.download_body_poses(body_poses);
                    batch.download_frame_poses(frame_poses);
                },
                [&] {
                    return pose_checksum(body_poses[body]) + pose_checksum(frame_poses[frame]);
                });

            rows(
                options, "SIMD", robots, "BodyVel",
                [&] { articulus::simd::forward_velocities(model, view); },
                [&] { return motion_checksum(ws.body_velocity(target.body, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_velocities(model, batch);
                    batch.download_body_velocities(body_motions);
                },
                [&] { return motion_checksum(body_motions[body]); });

            articulus::simd::forward_velocities(model, view);
            rows(
                options, "SIMD", robots, "FrameVelAll",
                [&] { articulus::simd::update_frame_velocities(model, view); },
                [&] { return motion_checksum(ws.frame_velocity(target.frame, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_frame_velocities(model, batch);
                    batch.download_frame_velocities(frame_motions);
                },
                [&] { return motion_checksum(frame_motions[frame]); });

            rows(
                options, "SIMD", robots, "FrameVelTarget",
                [&] { articulus::simd::frame_velocity(model, view, target.frame); },
                [&] { return motion_checksum(ws.frame_velocity(target.frame, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_velocities(model, batch);
                    articulus::simd::frame_velocity(
                        model, batch, target.frame, target_motion.data());
                },
                [&] { return motion_checksum(target_motion[0]); });

            rows(
                options, "SIMD", robots, "BodyAcc",
                [&] { articulus::simd::forward_accelerations(model, view); },
                [&] { return motion_checksum(ws.body_acceleration(target.body, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_accelerations(model, batch);
                    batch.download_body_accelerations(body_motions);
                },
                [&] { return motion_checksum(body_motions[body]); });

            articulus::simd::forward_accelerations(model, view);
            rows(
                options, "SIMD", robots, "FrameAccAll",
                [&] { articulus::simd::update_frame_accelerations(model, view); },
                [&] { return motion_checksum(ws.frame_acceleration(target.frame, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_frame_accelerations(model, batch);
                    batch.download_frame_accelerations(frame_motions);
                },
                [&] { return motion_checksum(frame_motions[frame]); });

            rows(
                options, "SIMD", robots, "FrameAccTarget",
                [&] { articulus::simd::frame_acceleration(model, view, target.frame); },
                [&] { return motion_checksum(ws.frame_acceleration(target.frame, 0)); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::forward_accelerations(model, batch);
                    articulus::simd::frame_acceleration(
                        model, batch, target.frame, target_motion.data());
                },
                [&] { return motion_checksum(target_motion[0]); });
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const KinematicsTargets& targets,
            const BatchState<double>& state)
        {
            pinocchio::Model pin_model = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            const PinocchioTargets target = add_pinocchio_targets(model, pin_model, targets);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            pinocchio::Motion target_motion = pinocchio::Motion::Zero();

            pinocchio_row(
                options, "FK", [&] { pinocchio::forwardKinematics(pin_model, data, in.q); },
                [&] { return pinocchio_pose_checksum(data.oMi[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q);
            pinocchio_row(
                options, "FramePose", [&] { pinocchio::updateFramePlacements(pin_model, data); },
                [&] { return pinocchio_pose_checksum(data.oMf[target.frame]); });
            pinocchio_row(
                options, "FK+Frames",
                [&] { pinocchio::framesForwardKinematics(pin_model, data, in.q); },
                [&] {
                    return pinocchio_pose_checksum(data.oMi[target.body])
                        + pinocchio_pose_checksum(data.oMf[target.frame]);
                });
            pinocchio_row(
                options, "BodyVel",
                [&] { pinocchio::forwardKinematics(pin_model, data, in.q, in.v); },
                [&] { return pinocchio_motion_checksum(data.v[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q, in.v);
            pinocchio_row(
                options, "FrameVelTarget",
                [&] {
                    target_motion = pinocchio::getFrameVelocity(
                        pin_model, data, target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion); });
            pinocchio_row(
                options, "BodyAcc",
                [&] { pinocchio::forwardKinematics(pin_model, data, in.q, in.v, in.a); },
                [&] { return pinocchio_motion_checksum(data.a[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q, in.v, in.a);
            pinocchio_row(
                options, "FrameAccTarget",
                [&] {
                    target_motion = pinocchio::getFrameAcceleration(
                        pin_model, data, target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion); });
        }
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, const KinematicsTargets& targets,
            std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, targets, state);
            simd_rows(options, model, targets, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, targets, state);
                }
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_kinematics(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model,
                    const KinematicsTargets& targets,
                    std::string_view pose) { run_model<T>(options, spec, model, targets, pose); });
        });
    }

} // namespace articulus::benchmarks
