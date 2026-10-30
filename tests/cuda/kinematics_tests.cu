#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/cuda.hpp>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/principal_axis_model.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect;
using articulus_test::expect_motion_near;
using articulus_test::expect_near;
using articulus_test::expect_pose_near;

namespace
{

    void sync(const char* label)
    {
        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(status));
        }
    }

    // A chain with exactly axis-aligned joints (specialised CUDA path) and the
    // same chain with every axis tilted by a tiny amount (general path) must
    // give the same batched FK, RNEA, ABA, and Jacobians up to the size of the
    // tilt. Every thread in the launch shares one model, so the dispatch is
    // uniform across the batch.
    template <class T> void check_batch_matches_tilted(double tolerance)
    {
        const T tilt = std::is_same_v<T, float> ? T(1e-6) : T(1e-9);
        const articulus::Model<T> aligned = articulus_test::make_principal_axis_model<T>();
        const articulus::Model<T> general = articulus_test::make_principal_axis_model<T>(tilt);
        const int batch_size = 37;
        const int nq = aligned.nq();
        const int nv = aligned.nv();
        const int bodies = aligned.num_bodies();

        articulus::BatchState<T> aligned_state(aligned, batch_size);
        articulus::BatchState<T> general_state(general, batch_size);
        std::mt19937_64 generator(4321);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const T value = static_cast<T>(2.5 * unit(generator));
                aligned_state.q_at(coordinate)[robot] = value;
                general_state.q_at(coordinate)[robot] = value;
            }
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const T v = static_cast<T>(1.5 * unit(generator));
                const T a = static_cast<T>(1.5 * unit(generator));
                const T tau = static_cast<T>(1.5 * unit(generator));
                aligned_state.v_at(coordinate)[robot] = v;
                general_state.v_at(coordinate)[robot] = v;
                aligned_state.a_at(coordinate)[robot] = a;
                general_state.a_at(coordinate)[robot] = a;
                aligned_state.tau_at(coordinate)[robot] = tau;
                general_state.tau_at(coordinate)[robot] = tau;
            }
        }

        articulus::cuda::DeviceModel<T> aligned_device(aligned);
        articulus::cuda::DeviceModel<T> general_device(general);
        articulus::cuda::Batch<T> aligned_batch(
            aligned_device, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        articulus::cuda::Batch<T> general_batch(
            general_device, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        aligned_batch.upload_state(aligned_state);
        general_batch.upload_state(general_state);

        articulus::cuda::forward_kinematics(aligned_device, aligned_batch);
        articulus::cuda::forward_kinematics(general_device, general_batch);
        sync("axis-aligned CUDA FK");
        std::vector<articulus::SE3<T>> poses_a(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<articulus::SE3<T>> poses_g(static_cast<std::size_t>(bodies) * batch_size);
        aligned_batch.download_body_poses(poses_a);
        general_batch.download_body_poses(poses_g);
        for (std::size_t index = 0; index < poses_a.size(); ++index) {
            articulus_test::expect_pose_near(poses_a[index], poses_g[index],
                static_cast<T>(tolerance), "CUDA axis-aligned FK matches the general path");
        }

        articulus::cuda::rnea(aligned_device, aligned_batch);
        articulus::cuda::rnea(general_device, general_batch);
        sync("axis-aligned CUDA RNEA");
        articulus::BatchState<T> tau_a(aligned, batch_size);
        articulus::BatchState<T> tau_g(general, batch_size);
        aligned_batch.download_tau(tau_a);
        general_batch.download_tau(tau_g);

        aligned_batch.upload_tau(aligned_state);
        general_batch.upload_tau(general_state);
        articulus::cuda::aba(aligned_device, aligned_batch);
        articulus::cuda::aba(general_device, general_batch);
        sync("axis-aligned CUDA ABA");
        articulus::BatchState<T> acc_a(aligned, batch_size);
        articulus::BatchState<T> acc_g(general, batch_size);
        aligned_batch.download_accelerations(acc_a);
        general_batch.download_accelerations(acc_g);

        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const double tau_scale
                    = 1.0 + std::abs(static_cast<double>(tau_g.tau_at(coordinate)[robot]));
                articulus_test::expect_near(tau_a.tau_at(coordinate)[robot],
                    tau_g.tau_at(coordinate)[robot], tolerance * tau_scale,
                    "CUDA axis-aligned RNEA matches the general path");
                const double acc_scale
                    = 1.0 + std::abs(static_cast<double>(acc_g.a_at(coordinate)[robot]));
                articulus_test::expect_near(acc_a.a_at(coordinate)[robot],
                    acc_g.a_at(coordinate)[robot], tolerance * acc_scale,
                    "CUDA axis-aligned ABA matches the general path");
            }
        }

        articulus::cuda::body_jacobian(aligned_device, aligned_batch, bodies - 1,
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::cuda::body_jacobian(general_device, general_batch, bodies - 1,
            articulus::ReferenceFrame::LocalWorldAligned);
        sync("axis-aligned CUDA Jacobian");
        std::vector<T> jacobian_a(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> jacobian_g(static_cast<std::size_t>(6) * nv * batch_size);
        aligned_batch.download_jacobian(jacobian_a);
        general_batch.download_jacobian(jacobian_g);
        for (std::size_t index = 0; index < jacobian_a.size(); ++index) {
            articulus_test::expect_near(jacobian_a[index], jacobian_g[index], tolerance,
                "CUDA axis-aligned Jacobian matches the general path");
        }
    }

} // namespace

template <class T> void test_cuda_kinematics_and_rnea()
{
    articulus::Model<T> model;
    model.add_root();
    const auto ball_inertia = articulus::SpatialInertia<T>::from_com(
        T(2.0), { T(0.1), -T(0.2), T(0.3) }, articulus::Mat3<T>::identity());
    const auto free_inertia
        = articulus::SpatialInertia<T>::from_com(T(1.5), { -T(0.2), T(0.15), T(0.25) },
            articulus::Mat3<T>(T(0.4), T(0), T(0), T(0), T(0.5), T(0), T(0), T(0), T(0.6)));
    model.add_body(
        "ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity(), ball_inertia);
    model.add_body("free", 1, articulus::JointModel<T>::se3(),
        articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), -T(0.1), T(0.2) } },
        free_inertia);
    const int tool = model.add_frame("tool", 2,
        articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
            { T(0.25), T(0.1), -T(0.2) } });

    constexpr int batch_size = 16;
    const T split_tolerance = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
    const T motion_tolerance = std::is_same_v<T, float> ? T(4e-3) : T(4e-11);
    const T rnea_tolerance = std::is_same_v<T, float> ? T(3e-3) : T(3e-11);
    const T pose_tolerance = std::is_same_v<T, float> ? T(2e-5) : T(2e-12);
    const T jacobian_tolerance = std::is_same_v<T, float> ? T(3e-4) : T(3e-12);
    articulus::BatchState<T> host_state(model, batch_size);
    std::vector<T> external_forces(
        static_cast<std::size_t>(6) * model.num_bodies() * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const T scale = T(env);
        const auto ball_rotation = articulus::Quaternion<T>::exp(
            { T(0.01) * scale, -T(0.02) * scale, T(0.015) * scale });
        const auto free_rotation = articulus::Quaternion<T>::exp(
            { -T(0.015) * scale, T(0.01) * scale, T(0.02) * scale });
        host_state.q_at(0)[env] = ball_rotation.w;
        host_state.q_at(1)[env] = ball_rotation.x;
        host_state.q_at(2)[env] = ball_rotation.y;
        host_state.q_at(3)[env] = ball_rotation.z;
        host_state.q_at(4)[env] = free_rotation.w;
        host_state.q_at(5)[env] = free_rotation.x;
        host_state.q_at(6)[env] = free_rotation.y;
        host_state.q_at(7)[env] = free_rotation.z;
        host_state.q_at(8)[env] = T(0.01) * scale;
        host_state.q_at(9)[env] = -T(0.02) * scale;
        host_state.q_at(10)[env] = T(0.015) * scale;
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            host_state.v_at(coordinate)[env] = T(0.01) * (T(coordinate) - T(3)) + T(0.001) * scale;
            host_state.a_at(coordinate)[env]
                = -T(0.015) * (T(coordinate) - T(4)) + T(0.0005) * scale;
        }
        articulus_test::set_batched_external_force(external_forces, 1, batch_size, env,
            { { T(0.02) * scale, -T(0.01), T(0.015) }, { T(0.1), -T(0.04), T(0.03) } });
        articulus_test::set_batched_external_force(external_forces, 2, batch_size, env,
            { { -T(0.03), T(0.025) * scale, T(0.01) }, { -T(0.05), T(0.02), T(0.06) } });
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    articulus::BatchState<T> roundtrip_state(model, batch_size);
    device_batch.download_state(roundtrip_state);
    for (std::size_t index = 0; index < host_state.q.size(); ++index) {
        expect_near(roundtrip_state.q[index], host_state.q[index], T(0), "CUDA state q roundtrip");
    }
    for (std::size_t index = 0; index < host_state.v.size(); ++index) {
        expect_near(roundtrip_state.v[index], host_state.v[index], T(0), "CUDA state v roundtrip");
    }
    for (std::size_t index = 0; index < host_state.a.size(); ++index) {
        expect_near(roundtrip_state.a[index], host_state.a[index], T(0), "CUDA state a roundtrip");
    }
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::rnea(device_model, device_batch);
    const cudaError_t sync_status = cudaDeviceSynchronize();
    if (sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(sync_status));
    }
    device_batch.download_tau(host_state);
    const std::vector<T> automatic_tau = host_state.tau;

    articulus::cuda::forward_frame_kinematics(device_model, device_batch);
    const cudaError_t fk_sync_status = cudaDeviceSynchronize();
    if (fk_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(fk_sync_status));
    }
    std::vector<articulus::SE3<T>> device_frame_poses(batch_size);
    device_batch.download_frame_poses(device_frame_poses);
    std::vector<articulus::SE3<T>> device_body_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    device_batch.download_body_poses(device_body_poses);

    std::vector<articulus::SE3<T>> split_body_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SE3<T>> split_frame_poses(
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
        expect_pose_near(split_body_poses[index], device_body_poses[index], split_tolerance,
            "CUDA split and combined body poses differ");
    }
    for (std::size_t index = 0; index < device_frame_poses.size(); ++index) {
        expect_pose_near(split_frame_poses[index], device_frame_poses[index], split_tolerance,
            "CUDA split and combined frame poses differ");
    }

    articulus::cuda::forward_frame_velocities(device_model, device_batch);
    const cudaError_t velocity_sync_status = cudaDeviceSynchronize();
    if (velocity_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(velocity_sync_status));
    }
    std::vector<articulus::SpatialMotion<T>> device_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_world_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_world_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    device_batch.download_body_velocities(device_body_velocities);
    device_batch.download_body_velocities(
        device_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    device_batch.download_frame_velocities(device_frame_velocities);
    device_batch.download_frame_velocities(
        device_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

    std::vector<articulus::SpatialMotion<T>> split_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_world_body_velocities(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_world_frame_velocities(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    articulus::cuda::forward_velocities(device_model, device_batch);
    const cudaError_t split_velocity_body_sync_status = cudaDeviceSynchronize();
    if (split_velocity_body_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_velocity_body_sync_status));
    }
    device_batch.download_body_velocities(split_body_velocities);
    device_batch.download_body_velocities(
        split_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    articulus::cuda::update_frame_velocities(device_model, device_batch);
    const cudaError_t split_velocity_frame_sync_status = cudaDeviceSynchronize();
    if (split_velocity_frame_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_velocity_frame_sync_status));
    }
    device_batch.download_frame_velocities(split_frame_velocities);
    device_batch.download_frame_velocities(
        split_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    for (std::size_t index = 0; index < device_body_velocities.size(); ++index) {
        expect_motion_near(split_body_velocities[index], device_body_velocities[index],
            split_tolerance, "CUDA split and combined body velocities differ");
        expect_motion_near(split_world_body_velocities[index], device_world_body_velocities[index],
            split_tolerance, "CUDA split and combined world body velocities differ");
    }
    for (std::size_t index = 0; index < device_frame_velocities.size(); ++index) {
        expect_motion_near(split_frame_velocities[index], device_frame_velocities[index],
            split_tolerance, "CUDA split and combined frame velocities differ");
        expect_motion_near(split_world_frame_velocities[index],
            device_world_frame_velocities[index], split_tolerance,
            "CUDA split and combined world frame velocities differ");
    }

    std::vector<articulus::SpatialMotion<T>> target_frame_velocity(batch_size);
    std::vector<articulus::SpatialMotion<T>> target_world_frame_velocity(batch_size);
    articulus::cuda::frame_velocity(device_model, device_batch, tool);
    const cudaError_t target_velocity_sync_status = cudaDeviceSynchronize();
    if (target_velocity_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(target_velocity_sync_status));
    }
    device_batch.download_frame_velocity(tool, target_frame_velocity);
    articulus::cuda::frame_velocity(
        device_model, device_batch, tool, articulus::ReferenceFrame::LocalWorldAligned);
    const cudaError_t target_world_velocity_sync_status = cudaDeviceSynchronize();
    if (target_world_velocity_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(target_world_velocity_sync_status));
    }
    device_batch.download_frame_velocity(
        tool, target_world_frame_velocity, articulus::ReferenceFrame::LocalWorldAligned);
    for (int env = 0; env < batch_size; ++env) {
        const std::size_t frame_index = static_cast<std::size_t>(tool) * batch_size + env;
        expect_motion_near(target_frame_velocity[env], device_frame_velocities[frame_index],
            split_tolerance, "CUDA target frame velocity differs from all-frame result");
        expect_motion_near(target_world_frame_velocity[env],
            device_world_frame_velocities[frame_index], split_tolerance,
            "CUDA target world frame velocity differs from all-frame result");
    }

    articulus::cuda::forward_frame_accelerations(device_model, device_batch);
    const cudaError_t acceleration_sync_status = cudaDeviceSynchronize();
    if (acceleration_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(acceleration_sync_status));
    }
    std::vector<articulus::SpatialMotion<T>> device_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_world_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> device_world_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    device_batch.download_body_accelerations(device_body_accelerations);
    device_batch.download_body_accelerations(
        device_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    device_batch.download_frame_accelerations(device_frame_accelerations);
    device_batch.download_frame_accelerations(
        device_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

    std::vector<articulus::SpatialMotion<T>> split_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_world_body_accelerations(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    std::vector<articulus::SpatialMotion<T>> split_world_frame_accelerations(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    articulus::cuda::forward_accelerations(device_model, device_batch);
    const cudaError_t split_acceleration_body_sync_status = cudaDeviceSynchronize();
    if (split_acceleration_body_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_acceleration_body_sync_status));
    }
    device_batch.download_body_accelerations(split_body_accelerations);
    device_batch.download_body_accelerations(
        split_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    articulus::cuda::update_frame_accelerations(device_model, device_batch);
    const cudaError_t split_acceleration_frame_sync_status = cudaDeviceSynchronize();
    if (split_acceleration_frame_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(split_acceleration_frame_sync_status));
    }
    device_batch.download_frame_accelerations(split_frame_accelerations);
    device_batch.download_frame_accelerations(
        split_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    for (std::size_t index = 0; index < device_body_accelerations.size(); ++index) {
        expect_motion_near(split_body_accelerations[index], device_body_accelerations[index],
            split_tolerance, "CUDA split and combined body accelerations differ");
        expect_motion_near(split_world_body_accelerations[index],
            device_world_body_accelerations[index], split_tolerance,
            "CUDA split and combined world body accelerations differ");
    }
    for (std::size_t index = 0; index < device_frame_accelerations.size(); ++index) {
        expect_motion_near(split_frame_accelerations[index], device_frame_accelerations[index],
            split_tolerance, "CUDA split and combined frame accelerations differ");
        expect_motion_near(split_world_frame_accelerations[index],
            device_world_frame_accelerations[index], split_tolerance,
            "CUDA split and combined world frame accelerations differ");
    }

    std::vector<articulus::SpatialMotion<T>> target_frame_acceleration(batch_size);
    std::vector<articulus::SpatialMotion<T>> target_world_frame_acceleration(batch_size);
    articulus::cuda::frame_acceleration(device_model, device_batch, tool);
    const cudaError_t target_acceleration_sync_status = cudaDeviceSynchronize();
    if (target_acceleration_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(target_acceleration_sync_status));
    }
    device_batch.download_frame_acceleration(tool, target_frame_acceleration);
    articulus::cuda::frame_acceleration(
        device_model, device_batch, tool, articulus::ReferenceFrame::LocalWorldAligned);
    const cudaError_t target_world_acceleration_sync_status = cudaDeviceSynchronize();
    if (target_world_acceleration_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(target_world_acceleration_sync_status));
    }
    device_batch.download_frame_acceleration(
        tool, target_world_frame_acceleration, articulus::ReferenceFrame::LocalWorldAligned);
    for (int env = 0; env < batch_size; ++env) {
        const std::size_t frame_index = static_cast<std::size_t>(tool) * batch_size + env;
        expect_motion_near(target_frame_acceleration[env], device_frame_accelerations[frame_index],
            split_tolerance, "CUDA target frame acceleration differs from all-frame result");
        expect_motion_near(target_world_frame_acceleration[env],
            device_world_frame_accelerations[frame_index], split_tolerance,
            "CUDA target world frame acceleration differs from all-frame result");
    }

    articulus::cuda::frame_jacobian(device_model, device_batch, tool);
    const cudaError_t frame_jacobian_sync_status = cudaDeviceSynchronize();
    if (frame_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(frame_jacobian_sync_status));
    }
    std::vector<T> device_frame_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_frame_jacobian);

    articulus::cuda::frame_jacobian(
        device_model, device_batch, tool, articulus::ReferenceFrame::LocalWorldAligned);
    const cudaError_t world_frame_jacobian_sync_status = cudaDeviceSynchronize();
    if (world_frame_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(world_frame_jacobian_sync_status));
    }
    std::vector<T> device_world_frame_jacobian(
        static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_world_frame_jacobian);

    articulus::cuda::body_jacobian(device_model, device_batch, 2);
    const cudaError_t body_jacobian_sync_status = cudaDeviceSynchronize();
    if (body_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(body_jacobian_sync_status));
    }
    std::vector<T> device_body_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_body_jacobian);

    articulus::cuda::body_jacobian(
        device_model, device_batch, 2, articulus::ReferenceFrame::LocalWorldAligned);
    const cudaError_t world_body_jacobian_sync_status = cudaDeviceSynchronize();
    if (world_body_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(world_body_jacobian_sync_status));
    }
    std::vector<T> device_world_body_jacobian(
        static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(device_world_body_jacobian);

    articulus::cuda::compute_jacobians(device_model, device_batch);
    const cudaError_t full_jacobian_sync_status = cudaDeviceSynchronize();
    if (full_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(full_jacobian_sync_status));
    }
    expect(device_batch.has_jacobians(), "CUDA Jacobian cache is not valid");
    articulus::cuda::body_jacobian(device_model, device_batch, 2);
    const cudaError_t cached_body_jacobian_sync_status = cudaDeviceSynchronize();
    if (cached_body_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(cached_body_jacobian_sync_status));
    }
    std::vector<T> cached_body_jacobian(device_body_jacobian.size());
    device_batch.download_jacobian(cached_body_jacobian);
    for (std::size_t index = 0; index < cached_body_jacobian.size(); ++index) {
        expect_near(cached_body_jacobian[index], device_body_jacobian[index], jacobian_tolerance,
            "CUDA cached body Jacobian differs from target computation");
    }
    articulus::cuda::frame_jacobian(device_model, device_batch, tool);
    const cudaError_t cached_frame_jacobian_sync_status = cudaDeviceSynchronize();
    if (cached_frame_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(cached_frame_jacobian_sync_status));
    }
    std::vector<T> cached_frame_jacobian(device_frame_jacobian.size());
    device_batch.download_jacobian(cached_frame_jacobian);
    for (std::size_t index = 0; index < cached_frame_jacobian.size(); ++index) {
        expect_near(cached_frame_jacobian[index], device_frame_jacobian[index], jacobian_tolerance,
            "CUDA cached frame Jacobian differs from target computation");
    }

    device_batch.set_launch_config({ 64 });
    articulus::cuda::rnea(device_model, device_batch);
    const cudaError_t explicit_sync_status = cudaDeviceSynchronize();
    if (explicit_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(explicit_sync_status));
    }
    device_batch.download_tau(host_state);
    for (std::size_t index = 0; index < host_state.tau.size(); ++index) {
        expect_near(host_state.tau[index], automatic_tau[index], rnea_tolerance,
            "CUDA launch configurations produce different RNEA results");
    }

    // True World (world axes, world origin) outputs, checked against the CPU below.
    const std::size_t body_motion_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
    const std::size_t frame_motion_count
        = static_cast<std::size_t>(model.num_frames()) * batch_size;
    std::vector<articulus::SpatialMotion<T>> origin_body_velocities(body_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_frame_velocities(frame_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_body_accelerations(body_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_frame_accelerations(frame_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_target_velocity(batch_size);
    std::vector<articulus::SpatialMotion<T>> origin_target_acceleration(batch_size);
    const auto sync = [] {
        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    };
    articulus::cuda::forward_frame_velocities(device_model, device_batch);
    sync();
    device_batch.download_body_velocities(origin_body_velocities, articulus::ReferenceFrame::World);
    device_batch.download_frame_velocities(
        origin_frame_velocities, articulus::ReferenceFrame::World);
    device_batch.download_frame_velocity(
        tool, origin_target_velocity, articulus::ReferenceFrame::World);
    articulus::cuda::forward_frame_accelerations(device_model, device_batch);
    sync();
    device_batch.download_body_accelerations(
        origin_body_accelerations, articulus::ReferenceFrame::World);
    device_batch.download_frame_accelerations(
        origin_frame_accelerations, articulus::ReferenceFrame::World);
    device_batch.download_frame_acceleration(
        tool, origin_target_acceleration, articulus::ReferenceFrame::World);
    articulus::cuda::frame_jacobian(
        device_model, device_batch, tool, articulus::ReferenceFrame::World);
    const cudaError_t origin_jacobian_sync_status = cudaDeviceSynchronize();
    if (origin_jacobian_sync_status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(origin_jacobian_sync_status));
    }
    std::vector<T> origin_frame_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    device_batch.download_jacobian(origin_frame_jacobian);

    articulus::Workspace<T> host_workspace(model);
    const std::vector<T> input_accelerations = host_state.a;
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[coordinate] = host_state.q_at(coordinate)[env];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = host_state.v_at(coordinate)[env];
            a[coordinate]
                = input_accelerations[static_cast<std::size_t>(coordinate) * batch_size + env];
        }
        {
            std::vector<articulus::SpatialMotion<T>> origin_bodies(model.num_bodies());
            std::vector<articulus::SpatialMotion<T>> origin_frames(model.num_frames());
            articulus::forward_frame_velocities(model, host_workspace, q, v, origin_bodies.data(),
                origin_frames.data(), articulus::ReferenceFrame::World);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expect_motion_near(
                    origin_body_velocities[static_cast<std::size_t>(body) * batch_size + env],
                    origin_bodies[body], motion_tolerance, "CUDA World body velocity differs");
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expect_motion_near(
                    origin_frame_velocities[static_cast<std::size_t>(frame) * batch_size + env],
                    origin_frames[frame], motion_tolerance, "CUDA World frame velocity differs");
            }
            expect_motion_near(origin_target_velocity[env], origin_frames[tool], motion_tolerance,
                "CUDA World target frame velocity differs");
            articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
                origin_bodies.data(), origin_frames.data(), articulus::ReferenceFrame::World);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expect_motion_near(
                    origin_body_accelerations[static_cast<std::size_t>(body) * batch_size + env],
                    origin_bodies[body], motion_tolerance, "CUDA World body acceleration differs");
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expect_motion_near(
                    origin_frame_accelerations[static_cast<std::size_t>(frame) * batch_size + env],
                    origin_frames[frame], motion_tolerance,
                    "CUDA World frame acceleration differs");
            }
            expect_motion_near(origin_target_acceleration[env], origin_frames[tool],
                motion_tolerance, "CUDA World target frame acceleration differs");
            std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv());
            articulus::frame_jacobian(
                model, host_workspace, q, tool, jacobian.data(), articulus::ReferenceFrame::World);
            for (int column = 0; column < 6 * model.nv(); ++column) {
                expect_near(
                    origin_frame_jacobian[static_cast<std::size_t>(column) * batch_size + env],
                    jacobian[column], jacobian_tolerance, "CUDA World frame Jacobian differs");
            }
        }
        T expected[9] { };
        articulus::SpatialForce<T> external_force_at_body[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            external_force_at_body[body]
                = articulus_test::get_batched_external_force(
                    external_forces, body, batch_size, env);
        }
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_world_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> expected_world_frame_velocities(
            model.num_frames());
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_world_body_accelerations(
            model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> expected_world_frame_accelerations(
            model.num_frames());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_body_velocities.data(), expected_frame_velocities.data());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_world_body_velocities.data(), expected_world_frame_velocities.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_body_accelerations.data(), expected_frame_accelerations.data());
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_world_body_accelerations.data(), expected_world_frame_accelerations.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::rnea(model, host_workspace, q, v, a, external_force_at_body, expected);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const std::size_t body_index = static_cast<std::size_t>(body) * batch_size + env;
            expect_motion_near(device_body_velocities[body_index], expected_body_velocities[body],
                motion_tolerance, "CUDA body velocity differs from CPU");
            expect_motion_near(device_world_body_velocities[body_index],
                expected_world_body_velocities[body], motion_tolerance,
                "CUDA world body velocity differs from CPU");
            expect_motion_near(device_body_accelerations[body_index],
                expected_body_accelerations[body], motion_tolerance,
                "CUDA body acceleration differs from CPU");
            expect_motion_near(device_world_body_accelerations[body_index],
                expected_world_body_accelerations[body], motion_tolerance,
                "CUDA world body acceleration differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            const std::size_t frame_index = static_cast<std::size_t>(frame) * batch_size + env;
            expect_motion_near(device_frame_velocities[frame_index],
                expected_frame_velocities[frame], motion_tolerance,
                "CUDA frame velocity differs from CPU");
            expect_motion_near(device_world_frame_velocities[frame_index],
                expected_world_frame_velocities[frame], motion_tolerance,
                "CUDA world frame velocity differs from CPU");
            expect_motion_near(device_frame_accelerations[frame_index],
                expected_frame_accelerations[frame], motion_tolerance,
                "CUDA frame acceleration differs from CPU");
            expect_motion_near(device_world_frame_accelerations[frame_index],
                expected_world_frame_accelerations[frame], motion_tolerance,
                "CUDA world frame acceleration differs from CPU");
            if (frame == tool) {
                expect_motion_near(target_frame_velocity[env], expected_frame_velocities[frame],
                    motion_tolerance, "CUDA target frame velocity differs from CPU");
                expect_motion_near(target_world_frame_velocity[env],
                    expected_world_frame_velocities[frame], motion_tolerance,
                    "CUDA target world frame velocity differs from CPU");
                expect_motion_near(target_frame_acceleration[env],
                    expected_frame_accelerations[frame], motion_tolerance,
                    "CUDA target frame acceleration differs from CPU");
                expect_motion_near(target_world_frame_acceleration[env],
                    expected_world_frame_accelerations[frame], motion_tolerance,
                    "CUDA target world frame acceleration differs from CPU");
            }
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.tau_at(coordinate)[env], expected[coordinate], rnea_tolerance,
                "CUDA RNEA differs from CPU");
        }

        articulus::forward_kinematics(model, host_workspace, q);
        articulus::update_frames(model, host_workspace);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const std::size_t body_index = static_cast<std::size_t>(body) * batch_size + env;
            expect_pose_near(device_body_poses[body_index], host_workspace.pose[body],
                pose_tolerance, "CUDA body pose differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            const std::size_t frame_index = static_cast<std::size_t>(frame) * batch_size + env;
            expect_pose_near(device_frame_poses[frame_index], host_workspace.frame_pose[frame],
                pose_tolerance, "CUDA frame pose differs from CPU");
        }

        T expected_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_frame_jacobian);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const T actual = device_frame_jacobian[(static_cast<std::size_t>(6) * column + row)
                        * batch_size
                    + env];
                expect_near(actual, expected_frame_jacobian[6 * column + row], jacobian_tolerance,
                    "CUDA frame Jacobian differs from CPU");
            }
        }

        T expected_world_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_world_frame_jacobian,
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const T actual
                    = device_world_frame_jacobian[(static_cast<std::size_t>(6) * column + row)
                            * batch_size
                        + env];
                expect_near(actual, expected_world_frame_jacobian[6 * column + row],
                    jacobian_tolerance, "CUDA world frame Jacobian differs from CPU");
            }
        }

        T expected_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_body_jacobian);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const T actual
                    = device_body_jacobian[(static_cast<std::size_t>(6) * column + row) * batch_size
                        + env];
                expect_near(actual, expected_body_jacobian[6 * column + row], jacobian_tolerance,
                    "CUDA body Jacobian differs from CPU");
            }
        }

        T expected_world_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_world_body_jacobian,
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int column = 0; column < model.nv(); ++column) {
            for (int row = 0; row < 6; ++row) {
                const T actual
                    = device_world_body_jacobian[(static_cast<std::size_t>(6) * column + row)
                            * batch_size
                        + env];
                expect_near(actual, expected_world_body_jacobian[6 * column + row],
                    jacobian_tolerance, "CUDA world body Jacobian differs from CPU");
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
        T q[11] { };
        T v[9] { };
        T tau[9] { };
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[coordinate] = host_state.q_at(coordinate)[env];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = host_state.v_at(coordinate)[env];
            tau[coordinate] = host_state.tau_at(coordinate)[env];
        }
        articulus::SpatialForce<T> external_force_at_body[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            external_force_at_body[body]
                = articulus_test::get_batched_external_force(
                    external_forces, body, batch_size, env);
        }
        T expected_a[9] { };
        articulus::aba(model, host_workspace, q, v, tau, external_force_at_body, expected_a);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.a_at(coordinate)[env], expected_a[coordinate], motion_tolerance,
                "CUDA ABA differs from CPU at environment " + std::to_string(env) + ", coordinate "
                    + std::to_string(coordinate));
        }
    }
}

articulus_test::TestCases cuda_kinematics_cases()
{
    return {
        { "kinematics_and_rnea<float>", [] { test_cuda_kinematics_and_rnea<float>(); } },
        { "kinematics_and_rnea<double>", [] { test_cuda_kinematics_and_rnea<double>(); } },
        { "batch_matches_tilted<float>", [] { check_batch_matches_tilted<float>(2e-3); } },
        { "batch_matches_tilted<double>", [] { check_batch_matches_tilted<double>(1e-6); } },
    };
}
