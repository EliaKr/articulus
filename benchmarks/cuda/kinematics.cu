// kinematics: poses, velocities and accelerations of the target body and frame on the device
// (the rows of host/kinematics.cpp).

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_kinematics(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets& target, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const auto& state = setup.state;
                const std::size_t robots = static_cast<std::size_t>(setup.robots);
                const std::size_t bodies = static_cast<std::size_t>(setup.model.num_bodies());
                const std::size_t frames = static_cast<std::size_t>(setup.model.num_frames());
                std::vector<SE3<T>> body_poses(bodies * robots), frame_poses(frames * robots);
                std::vector<SpatialMotion<T>> body_motions(bodies * robots),
                    frame_motions(frames * robots), target_motion(robots);
                // Robot 0 of the target body/frame in a downloaded robot-major array.
                const std::size_t body = static_cast<std::size_t>(target.body);
                const std::size_t frame = static_cast<std::size_t>(target.frame);

                cuda_rows<T>(
                    options, "FK",
                    [&] { articulus::cuda::forward_kinematics(device_model, batch); },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::forward_kinematics(device_model, batch);
                        batch.download_body_poses(body_poses);
                    },
                    [&] {
                        batch.download_body_poses(body_poses);
                        return pose_checksum(body_poses[body]);
                    });

                articulus::cuda::forward_kinematics(device_model, batch);
                synchronize("CUDA frame-pose priming");
                cuda_rows<T>(
                    options, "FramePose",
                    [&] { articulus::cuda::update_frames(device_model, batch); },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::forward_kinematics(device_model, batch);
                        articulus::cuda::update_frames(device_model, batch);
                        batch.download_frame_poses(frame_poses);
                    },
                    [&] {
                        batch.download_frame_poses(frame_poses);
                        return pose_checksum(frame_poses[frame]);
                    });

                cuda_rows<T>(
                    options, "FK+Frames",
                    [&] { articulus::cuda::forward_frame_kinematics(device_model, batch); },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::forward_frame_kinematics(device_model, batch);
                        batch.download_body_poses(body_poses);
                        batch.download_frame_poses(frame_poses);
                    },
                    [&] {
                        batch.download_body_poses(body_poses);
                        batch.download_frame_poses(frame_poses);
                        return pose_checksum(body_poses[body]) + pose_checksum(frame_poses[frame]);
                    });

                cuda_rows<T>(
                    options, "BodyVel",
                    [&] { articulus::cuda::forward_velocities(device_model, batch); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        articulus::cuda::forward_velocities(device_model, batch);
                        batch.download_body_velocities(body_motions);
                    },
                    [&] {
                        batch.download_body_velocities(body_motions);
                        return motion_checksum(body_motions[body]);
                    });

                articulus::cuda::forward_velocities(device_model, batch);
                synchronize("CUDA frame-velocity priming");
                cuda_rows<T>(
                    options, "FrameVelAll",
                    [&] { articulus::cuda::update_frame_velocities(device_model, batch); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        articulus::cuda::forward_velocities(device_model, batch);
                        articulus::cuda::update_frame_velocities(device_model, batch);
                        batch.download_frame_velocities(frame_motions);
                    },
                    [&] {
                        batch.download_frame_velocities(frame_motions);
                        return motion_checksum(frame_motions[frame]);
                    });

                cuda_rows<T>(
                    options, "FrameVelTarget",
                    [&] { articulus::cuda::frame_velocity(device_model, batch, target.frame); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        articulus::cuda::forward_velocities(device_model, batch);
                        articulus::cuda::frame_velocity(device_model, batch, target.frame);
                        batch.download_frame_velocity(target.frame, target_motion);
                    },
                    [&] {
                        batch.download_frame_velocity(target.frame, target_motion);
                        return motion_checksum(target_motion[0]);
                    });

                cuda_rows<T>(
                    options, "BodyAcc",
                    [&] { articulus::cuda::forward_accelerations(device_model, batch); },
                    [&] {
                        batch.upload_state(state);
                        articulus::cuda::forward_accelerations(device_model, batch);
                        batch.download_body_accelerations(body_motions);
                    },
                    [&] {
                        batch.download_body_accelerations(body_motions);
                        return motion_checksum(body_motions[body]);
                    });

                articulus::cuda::forward_accelerations(device_model, batch);
                synchronize("CUDA frame-acceleration priming");
                cuda_rows<T>(
                    options, "FrameAccAll",
                    [&] { articulus::cuda::update_frame_accelerations(device_model, batch); },
                    [&] {
                        batch.upload_state(state);
                        articulus::cuda::forward_accelerations(device_model, batch);
                        articulus::cuda::update_frame_accelerations(device_model, batch);
                        batch.download_frame_accelerations(frame_motions);
                    },
                    [&] {
                        batch.download_frame_accelerations(frame_motions);
                        return motion_checksum(frame_motions[frame]);
                    });

                cuda_rows<T>(
                    options, "FrameAccTarget",
                    [&] { articulus::cuda::frame_acceleration(device_model, batch, target.frame); },
                    [&] {
                        batch.upload_state(state);
                        articulus::cuda::forward_accelerations(device_model, batch);
                        articulus::cuda::frame_acceleration(device_model, batch, target.frame);
                        batch.download_frame_acceleration(target.frame, target_motion);
                    },
                    [&] {
                        batch.download_frame_acceleration(target.frame, target_motion);
                        return motion_checksum(target_motion[0]);
                    });
            });
    }

} // namespace articulus::benchmarks
