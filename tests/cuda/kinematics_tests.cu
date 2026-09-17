#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
using articulus_test::expect_motion_near;
using articulus_test::expect_near;
using articulus_test::expect_pose_near;

namespace
{

} // namespace

void test_cuda_kinematics_and_rnea()
{
    articulus::Model<float> model;
    model.add_root();
    const auto ball_inertia = articulus::SpatialInertia<float>::from_com(
        2.0F, { 0.1F, -0.2F, 0.3F }, articulus::Mat3<float>::identity());
    const auto free_inertia
        = articulus::SpatialInertia<float>::from_com(1.5F, { -0.2F, 0.15F, 0.25F },
            articulus::Mat3<float>(0.4F, 0.0F, 0.0F, 0.0F, 0.5F, 0.0F, 0.0F, 0.0F, 0.6F));
    model.add_body("ball", 0, articulus::JointModel<float>::so3(),
        articulus::SE3<float>::identity(), ball_inertia);
    model.add_body("free", 1, articulus::JointModel<float>::se3(),
        articulus::SE3<float> { articulus::SO3<float>::identity(), { 0.3F, -0.1F, 0.2F } },
        free_inertia);
    const int tool = model.add_frame("tool", 2,
        articulus::SE3<float> { articulus::SO3<float>(articulus::Mat3<float>::rotation_y(0.2F)),
            { 0.25F, 0.1F, -0.2F } });

    constexpr int batch_size = 16;
    articulus::BatchState<float> host_state(model, batch_size);
    std::vector<articulus::SpatialForce<float>> external_forces(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const float scale = static_cast<float>(env);
        const auto ball_rotation
            = articulus::Quaternion<float>::exp({ 0.01F * scale, -0.02F * scale, 0.015F * scale });
        const auto free_rotation
            = articulus::Quaternion<float>::exp({ -0.015F * scale, 0.01F * scale, 0.02F * scale });
        host_state.q_at(0)[env] = ball_rotation.w;
        host_state.q_at(1)[env] = ball_rotation.x;
        host_state.q_at(2)[env] = ball_rotation.y;
        host_state.q_at(3)[env] = ball_rotation.z;
        host_state.q_at(4)[env] = free_rotation.w;
        host_state.q_at(5)[env] = free_rotation.x;
        host_state.q_at(6)[env] = free_rotation.y;
        host_state.q_at(7)[env] = free_rotation.z;
        host_state.q_at(8)[env] = 0.01F * scale;
        host_state.q_at(9)[env] = -0.02F * scale;
        host_state.q_at(10)[env] = 0.015F * scale;
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            host_state.v_at(coordinate)[env]
                = 0.01F * (static_cast<float>(coordinate) - 3.0F) + 0.001F * scale;
            host_state.a_at(coordinate)[env]
                = -0.015F * (static_cast<float>(coordinate) - 4.0F) + 0.0005F * scale;
        }
        external_forces[static_cast<std::size_t>(1) * batch_size + env]
            = { { 0.02F * scale, -0.01F, 0.015F }, { 0.1F, -0.04F, 0.03F } };
        external_forces[static_cast<std::size_t>(2) * batch_size + env]
            = { { -0.03F, 0.025F * scale, 0.01F }, { -0.05F, 0.02F, 0.06F } };
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    articulus::BatchState<float> roundtrip_state(model, batch_size);
    device_batch.download_state(roundtrip_state);
    for (std::size_t index = 0; index < host_state.q.size(); ++index) {
        expect_near(roundtrip_state.q[index], host_state.q[index], 0.0F, "CUDA state q roundtrip");
    }
    for (std::size_t index = 0; index < host_state.v.size(); ++index) {
        expect_near(roundtrip_state.v[index], host_state.v[index], 0.0F, "CUDA state v roundtrip");
    }
    for (std::size_t index = 0; index < host_state.a.size(); ++index) {
        expect_near(roundtrip_state.a[index], host_state.a[index], 0.0F, "CUDA state a roundtrip");
    }
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::rnea(device_model, device_batch);
    const cudaError_t sync_status = cudaDeviceSynchronize();
    if (sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(sync_status));
    }
    device_batch.download_tau(host_state);
    const std::vector<float> automatic_tau = host_state.tau;

    articulus::cuda::forward_frame_kinematics(device_model, device_batch);
    const cudaError_t fk_sync_status = cudaDeviceSynchronize();
    if (fk_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(fk_sync_status));
    }
    std::vector<articulus::SE3<float>> device_frame_poses(batch_size);
    device_batch.download_frame_poses(device_frame_poses);
    std::vector<articulus::SE3<float>> device_body_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    device_batch.download_body_poses(device_body_poses);

    std::vector<articulus::SE3<float>> split_body_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SE3<float>> split_frame_poses(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    articulus::cuda::forward_kinematics(device_model, device_batch);
    const cudaError_t split_fk_sync_status = cudaDeviceSynchronize();
    if (split_fk_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_fk_sync_status));
    }
    device_batch.download_body_poses(split_body_poses);
    articulus::cuda::update_frames(device_model, device_batch);
    const cudaError_t split_frame_sync_status = cudaDeviceSynchronize();
    if (split_frame_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_frame_sync_status));
    }
    device_batch.download_frame_poses(split_frame_poses);
    for (std::size_t index = 0; index < device_body_poses.size(); ++index) {
        expect_pose_near(split_body_poses[index], device_body_poses[index], 1e-6F,
            "CUDA split and combined body poses differ");
    }
    for (std::size_t index = 0; index < device_frame_poses.size(); ++index) {
        expect_pose_near(split_frame_poses[index], device_frame_poses[index], 1e-6F,
            "CUDA split and combined frame poses differ");
    }

    articulus::cuda::forward_frame_velocities(device_model, device_batch);
    const cudaError_t velocity_sync_status = cudaDeviceSynchronize();
    if (velocity_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(velocity_sync_status));
    }
    std::vector<articulus::SpatialMotion<float>> device_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_world_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_world_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    device_batch.download_body_velocities(device_body_velocities);
    device_batch.download_body_velocities(
        device_world_body_velocities, articulus::ReferenceFrame::World);
    device_batch.download_frame_velocities(device_frame_velocities);
    device_batch.download_frame_velocities(
        device_world_frame_velocities, articulus::ReferenceFrame::World);

    std::vector<articulus::SpatialMotion<float>> split_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_world_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_world_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    articulus::cuda::forward_velocities(device_model, device_batch);
    const cudaError_t split_velocity_body_sync_status = cudaDeviceSynchronize();
    if (split_velocity_body_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_velocity_body_sync_status));
    }
    device_batch.download_body_velocities(split_body_velocities);
    device_batch.download_body_velocities(
        split_world_body_velocities, articulus::ReferenceFrame::World);
    articulus::cuda::update_frame_velocities(device_model, device_batch);
    const cudaError_t split_velocity_frame_sync_status = cudaDeviceSynchronize();
    if (split_velocity_frame_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_velocity_frame_sync_status));
    }
    device_batch.download_frame_velocities(split_frame_velocities);
    device_batch.download_frame_velocities(
        split_world_frame_velocities, articulus::ReferenceFrame::World);
    for (std::size_t index = 0; index < device_body_velocities.size(); ++index) {
        expect_motion_near(split_body_velocities[index], device_body_velocities[index], 1e-6F,
            "CUDA split and combined body velocities differ");
        expect_motion_near(split_world_body_velocities[index], device_world_body_velocities[index],
            1e-6F, "CUDA split and combined world body velocities differ");
    }
    for (std::size_t index = 0; index < device_frame_velocities.size(); ++index) {
        expect_motion_near(split_frame_velocities[index], device_frame_velocities[index], 1e-6F,
            "CUDA split and combined frame velocities differ");
        expect_motion_near(split_world_frame_velocities[index],
            device_world_frame_velocities[index], 1e-6F,
            "CUDA split and combined world frame velocities differ");
    }

    articulus::cuda::forward_frame_accelerations(device_model, device_batch);
    const cudaError_t acceleration_sync_status = cudaDeviceSynchronize();
    if (acceleration_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(acceleration_sync_status));
    }
    std::vector<articulus::SpatialMotion<float>> device_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_world_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> device_world_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    device_batch.download_body_accelerations(device_body_accelerations);
    device_batch.download_body_accelerations(
        device_world_body_accelerations, articulus::ReferenceFrame::World);
    device_batch.download_frame_accelerations(device_frame_accelerations);
    device_batch.download_frame_accelerations(
        device_world_frame_accelerations, articulus::ReferenceFrame::World);

    std::vector<articulus::SpatialMotion<float>> split_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_world_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<float>> split_world_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    articulus::cuda::forward_accelerations(device_model, device_batch);
    const cudaError_t split_acceleration_body_sync_status = cudaDeviceSynchronize();
    if (split_acceleration_body_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_acceleration_body_sync_status));
    }
    device_batch.download_body_accelerations(split_body_accelerations);
    device_batch.download_body_accelerations(
        split_world_body_accelerations, articulus::ReferenceFrame::World);
    articulus::cuda::update_frame_accelerations(device_model, device_batch);
    const cudaError_t split_acceleration_frame_sync_status = cudaDeviceSynchronize();
    if (split_acceleration_frame_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_acceleration_frame_sync_status));
    }
    device_batch.download_frame_accelerations(split_frame_accelerations);
    device_batch.download_frame_accelerations(
        split_world_frame_accelerations, articulus::ReferenceFrame::World);
    for (std::size_t index = 0; index < device_body_accelerations.size(); ++index) {
        expect_motion_near(split_body_accelerations[index], device_body_accelerations[index], 1e-6F,
            "CUDA split and combined body accelerations differ");
        expect_motion_near(split_world_body_accelerations[index],
            device_world_body_accelerations[index], 1e-6F,
            "CUDA split and combined world body accelerations differ");
    }
    for (std::size_t index = 0; index < device_frame_accelerations.size(); ++index) {
        expect_motion_near(split_frame_accelerations[index], device_frame_accelerations[index],
            1e-6F, "CUDA split and combined frame accelerations differ");
        expect_motion_near(split_world_frame_accelerations[index],
            device_world_frame_accelerations[index], 1e-6F,
            "CUDA split and combined world frame accelerations differ");
    }

    articulus::cuda::frame_jacobian(device_model, device_batch, tool);
    const cudaError_t frame_jacobian_sync_status = cudaDeviceSynchronize();
    if (frame_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(frame_jacobian_sync_status));
    }
    std::vector<float> device_frame_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_frame_jacobian);

    articulus::cuda::frame_jacobian(
        device_model, device_batch, tool, articulus::ReferenceFrame::World);
    const cudaError_t world_frame_jacobian_sync_status = cudaDeviceSynchronize();
    if (world_frame_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(world_frame_jacobian_sync_status));
    }
    std::vector<float> device_world_frame_jacobian(
        static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_world_frame_jacobian);

    articulus::cuda::body_jacobian(device_model, device_batch, 2);
    const cudaError_t body_jacobian_sync_status = cudaDeviceSynchronize();
    if (body_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(body_jacobian_sync_status));
    }
    std::vector<float> device_body_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_body_jacobian);

    articulus::cuda::body_jacobian(device_model, device_batch, 2, articulus::ReferenceFrame::World);
    const cudaError_t world_body_jacobian_sync_status = cudaDeviceSynchronize();
    if (world_body_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(world_body_jacobian_sync_status));
    }
    std::vector<float> device_world_body_jacobian(
        static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_world_body_jacobian);

    device_batch.set_launch_config({ 64 });
    articulus::cuda::rnea(device_model, device_batch);
    const cudaError_t explicit_sync_status = cudaDeviceSynchronize();
    if (explicit_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(explicit_sync_status));
    }
    device_batch.download_tau(host_state);
    for (std::size_t index = 0; index < host_state.tau.size(); ++index) {
        expect_near(host_state.tau[index], automatic_tau[index], 3e-4F,
            "CUDA launch configurations produce different RNEA results");
    }

    articulus::Workspace<float> host_workspace(model);
    const std::vector<float> input_accelerations = host_state.a;
    for (int env = 0; env < batch_size; ++env) {
        float q[11] { };
        float v[9] { };
        float a[9] { };
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[coordinate] = host_state.q_at(coordinate)[env];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = host_state.v_at(coordinate)[env];
            a[coordinate]
                = input_accelerations[static_cast<std::size_t>(coordinate) * batch_size + env];
        }
        float expected[9] { };
        articulus::SpatialForce<float> external_force_at_body[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            external_force_at_body[body]
                = external_forces[static_cast<std::size_t>(body) * batch_size + env];
        }
        std::vector<articulus::SpatialMotion<float>> expected_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<float>> expected_world_body_velocities(
            model.num_bodies());
        std::vector<articulus::SpatialMotion<float>> expected_frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<float>> expected_world_frame_velocities(
            model.num_frames());
        std::vector<articulus::SpatialMotion<float>> expected_body_accelerations(
            model.num_bodies());
        std::vector<articulus::SpatialMotion<float>> expected_world_body_accelerations(
            model.num_bodies());
        std::vector<articulus::SpatialMotion<float>> expected_frame_accelerations(
            model.num_frames());
        std::vector<articulus::SpatialMotion<float>> expected_world_frame_accelerations(
            model.num_frames());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_body_velocities.data(), expected_frame_velocities.data());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_world_body_velocities.data(), expected_world_frame_velocities.data(),
            articulus::ReferenceFrame::World);
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_body_accelerations.data(), expected_frame_accelerations.data());
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_world_body_accelerations.data(), expected_world_frame_accelerations.data(),
            articulus::ReferenceFrame::World);
        articulus::rnea(model, host_workspace, q, v, a, external_force_at_body, expected);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const std::size_t body_index = static_cast<std::size_t>(body) * batch_size + env;
            expect_near(device_body_velocities[body_index].angular.x,
                expected_body_velocities[body].angular.x, 4e-3F,
                "CUDA body angular velocity differs from CPU");
            expect_near(device_body_velocities[body_index].linear.y,
                expected_body_velocities[body].linear.y, 4e-3F,
                "CUDA body linear velocity differs from CPU");
            expect_near(device_world_body_velocities[body_index].angular.z,
                expected_world_body_velocities[body].angular.z, 4e-3F,
                "CUDA world body velocity differs from CPU");
            expect_near(device_body_accelerations[body_index].linear.x,
                expected_body_accelerations[body].linear.x, 4e-3F,
                "CUDA body linear acceleration differs from CPU");
            expect_near(device_world_body_accelerations[body_index].angular.y,
                expected_world_body_accelerations[body].angular.y, 4e-3F,
                "CUDA world body acceleration differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            const std::size_t frame_index = static_cast<std::size_t>(frame) * batch_size + env;
            expect_near(device_frame_velocities[frame_index].linear.x,
                expected_frame_velocities[frame].linear.x, 4e-3F,
                "CUDA frame linear velocity differs from CPU");
            expect_near(device_world_frame_velocities[frame_index].angular.z,
                expected_world_frame_velocities[frame].angular.z, 4e-3F,
                "CUDA world frame velocity differs from CPU");
            expect_near(device_frame_accelerations[frame_index].angular.x,
                expected_frame_accelerations[frame].angular.x, 4e-3F,
                "CUDA frame angular acceleration differs from CPU");
            expect_near(device_world_frame_accelerations[frame_index].linear.y,
                expected_world_frame_accelerations[frame].linear.y, 4e-3F,
                "CUDA world frame acceleration differs from CPU");
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.tau_at(coordinate)[env], expected[coordinate], 3e-3F,
                "CUDA RNEA differs from CPU");
        }

        articulus::forward_kinematics(model, host_workspace, q);
        articulus::update_frames(model, host_workspace);
        const articulus::SE3<float>& expected_frame_pose = host_workspace.frame_pose[tool];
        const articulus::SE3<float>& actual_frame_pose = device_frame_poses[env];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                expect_near(actual_frame_pose.rotation.matrix()(row, col),
                    expected_frame_pose.rotation.matrix()(row, col), 2e-5F,
                    "CUDA frame rotation differs from CPU");
            }
            expect_near(actual_frame_pose.translation[row], expected_frame_pose.translation[row],
                2e-5F, "CUDA frame translation differs from CPU");
        }
        const articulus::SE3<float>& expected_body_pose = host_workspace.pose[2];
        const articulus::SE3<float>& actual_body_pose
            = device_body_poses[static_cast<std::size_t>(2) * batch_size + env];
        for (int entry = 0; entry < 9; ++entry) {
            expect_near(actual_body_pose.rotation.matrix().v[entry],
                expected_body_pose.rotation.matrix().v[entry], 2e-5F,
                "CUDA body rotation differs from CPU");
        }
        expect_near(actual_body_pose.translation.x, expected_body_pose.translation.x, 2e-5F,
            "CUDA body translation x differs from CPU");

        float expected_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_frame_jacobian);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const float actual
                    = device_frame_jacobian[(static_cast<std::size_t>(6) * column + row)
                            * batch_size
                        + env];
                expect_near(actual, expected_frame_jacobian[6 * column + row], 3e-4F,
                    "CUDA frame Jacobian differs from CPU");
            }
        }

        float expected_world_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_world_frame_jacobian,
            articulus::ReferenceFrame::World);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const float actual
                    = device_world_frame_jacobian[(static_cast<std::size_t>(6) * column + row)
                            * batch_size
                        + env];
                expect_near(actual, expected_world_frame_jacobian[6 * column + row], 3e-4F,
                    "CUDA world frame Jacobian differs from CPU");
            }
        }

        float expected_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_body_jacobian);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const float actual
                    = device_body_jacobian[(static_cast<std::size_t>(6) * column + row) * batch_size
                        + env];
                expect_near(actual, expected_body_jacobian[6 * column + row], 3e-4F,
                    "CUDA body Jacobian differs from CPU");
            }
        }

        float expected_world_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_world_body_jacobian,
            articulus::ReferenceFrame::World);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const float actual
                    = device_world_body_jacobian[(static_cast<std::size_t>(6) * column + row)
                            * batch_size
                        + env];
                expect_near(actual, expected_world_body_jacobian[6 * column + row], 3e-4F,
                    "CUDA world body Jacobian differs from CPU");
            }
        }
    }

    device_batch.upload_tau(host_state);
    articulus::cuda::aba(device_model, device_batch);
    const cudaError_t aba_sync_status = cudaDeviceSynchronize();
    if (aba_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(aba_sync_status));
    }
    device_batch.download_accelerations(host_state);
    for (int env = 0; env < batch_size; ++env) {
        float q[11] { };
        float v[9] { };
        float tau[9] { };
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[coordinate] = host_state.q_at(coordinate)[env];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = host_state.v_at(coordinate)[env];
            tau[coordinate] = host_state.tau_at(coordinate)[env];
        }
        articulus::SpatialForce<float> external_force_at_body[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            external_force_at_body[body]
                = external_forces[static_cast<std::size_t>(body) * batch_size + env];
        }
        float expected_a[9] { };
        articulus::aba(model, host_workspace, q, v, tau, external_force_at_body, expected_a);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.a_at(coordinate)[env], expected_a[coordinate], 4e-3F,
                "CUDA ABA differs from CPU at environment " + std::to_string(env) + ", coordinate "
                    + std::to_string(coordinate));
        }
    }
}

void run_cuda_kinematics_tests() { test_cuda_kinematics_and_rnea(); }
