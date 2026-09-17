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

namespace
{

    void expect_near(float a, float b, float tolerance, const char* message)
    {
        if (std::abs(a - b) > tolerance) {
            throw std::runtime_error(message);
        }
    }

    struct MetadataSnapshot
    {
        int has_position_limits { };
        float position_lower { };
        float position_upper { };
        int has_velocity_limit { };
        float velocity { };
        int has_effort_limit { };
        float effort { };
        int has_damping { };
        float damping { };
        int has_friction { };
        float friction { };
        float lower_q_first { };
        float upper_q_first { };
        float lower_q_second { };
        float upper_q_second { };
        float velocity_first { };
        float effort_first { };
        float velocity_second { };
        float effort_second { };
    };

    __global__ void read_metadata_kernel(
        articulus::ModelView<float> model, MetadataSnapshot* snapshot)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0) {
            return;
        }

        const articulus::JointInfoView<float>& info = model.joint_info[1];
        snapshot->has_position_limits = info.limits.has_position_limits ? 1 : 0;
        snapshot->position_lower = info.limits.position_lower;
        snapshot->position_upper = info.limits.position_upper;
        snapshot->has_velocity_limit = info.limits.has_velocity_limit ? 1 : 0;
        snapshot->velocity = info.limits.velocity;
        snapshot->has_effort_limit = info.limits.has_effort_limit ? 1 : 0;
        snapshot->effort = info.limits.effort;
        snapshot->has_damping = info.has_damping ? 1 : 0;
        snapshot->damping = info.damping;
        snapshot->has_friction = info.has_friction ? 1 : 0;
        snapshot->friction = info.friction;
        snapshot->lower_q_first = model.lower_q_limits[0];
        snapshot->upper_q_first = model.upper_q_limits[0];
        snapshot->lower_q_second = model.lower_q_limits[1];
        snapshot->upper_q_second = model.upper_q_limits[1];
        snapshot->velocity_first = model.velocity_limits[0];
        snapshot->effort_first = model.effort_limits[0];
        snapshot->velocity_second = model.velocity_limits[1];
        snapshot->effort_second = model.effort_limits[1];
    }

} // namespace

void test_cuda_configuration_algorithms()
{
    articulus::Model<float> model;
    model.add_root();
    articulus::JointInfo<float> hinge_info;
    hinge_info.limits = { true, -1.25F, 1.5F, false, 0.0F, false, 0.0F };
    model.add_body("hinge", 0, articulus::JointModel<float>::revolute({ 0, 0, 1 }),
        articulus::SE3<float>::identity(), articulus::SpatialInertia<float> { }, hinge_info);
    model.add_body(
        "ball", 1, articulus::JointModel<float>::so3(), articulus::SE3<float>::identity());
    model.add_body(
        "planar", 2, articulus::JointModel<float>::se2(), articulus::SE3<float>::identity());
    model.add_body(
        "free", 3, articulus::JointModel<float>::se3(), articulus::SE3<float>::identity());

    constexpr int batch_size = 7;
    const int nq = model.nq();
    const int nv = model.nv();
    const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
    const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
    std::vector<float> q_from(q_count);
    std::vector<float> q_to(q_count);
    std::vector<float> v(v_count);
    std::vector<float> expected(q_count);
    std::vector<float> expected_difference(v_count);
    std::vector<float> expected_interpolation(q_count);
    std::vector<float> expected_zero(nq);
    std::vector<float> expected_neutral(nq);
    std::vector<float> expected_distance(batch_size);

    articulus::zero(model, expected_zero.data());
    articulus::neutral(model, expected_neutral.data());
    for (int env = 0; env < batch_size; ++env) {
        float q_env[15] { };
        float v_env[13] { };
        const float scale = static_cast<float>(env + 1);
        q_env[0] = 0.1F * scale;
        const auto ball_rotation
            = articulus::Quaternion<float>::exp({ 0.02F * scale, -0.01F * scale, 0.015F * scale });
        q_env[1] = ball_rotation.w;
        q_env[2] = ball_rotation.x;
        q_env[3] = ball_rotation.y;
        q_env[4] = ball_rotation.z;
        q_env[5] = 0.03F * scale;
        q_env[6] = -0.02F * scale;
        q_env[7] = 0.04F * scale;
        const auto free_rotation
            = articulus::Quaternion<float>::exp({ -0.01F * scale, 0.015F * scale, 0.02F * scale });
        q_env[8] = free_rotation.w;
        q_env[9] = free_rotation.x;
        q_env[10] = free_rotation.y;
        q_env[11] = free_rotation.z;
        q_env[12] = 0.05F * scale;
        q_env[13] = -0.03F * scale;
        q_env[14] = 0.02F * scale;
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            q_from[static_cast<std::size_t>(coordinate) * batch_size + env] = q_env[coordinate];
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            v_env[coordinate] = 0.01F * (static_cast<float>(coordinate) - 4.0F) + 0.002F * scale;
            v[static_cast<std::size_t>(coordinate) * batch_size + env] = v_env[coordinate];
        }
        float q_to_env[15] { };
        articulus::integrate(model, q_env, v_env, 0.025F, q_to_env);
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            q_to[static_cast<std::size_t>(coordinate) * batch_size + env] = q_to_env[coordinate];
        }
        float difference_env[13] { };
        articulus::difference(model, q_env, q_to_env, difference_env);
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            expected_difference[static_cast<std::size_t>(coordinate) * batch_size + env]
                = difference_env[coordinate];
        }
        expected_distance[env] = articulus::distance(model, q_env, q_to_env);
        float interpolation_env[15] { };
        articulus::interpolate(model, q_env, q_to_env, 0.5F, interpolation_env);
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expected_interpolation[static_cast<std::size_t>(coordinate) * batch_size + env]
                = interpolation_env[coordinate];
        }
    }

    // Recompute the expected integrated configurations into the same layout
    // without relying on a temporary pointer with a non-contiguous stride.
    for (int env = 0; env < batch_size; ++env) {
        float q_env[15] { };
        float v_env[13] { };
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            q_env[coordinate] = q_from[static_cast<std::size_t>(coordinate) * batch_size + env];
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            v_env[coordinate] = v[static_cast<std::size_t>(coordinate) * batch_size + env];
        }
        articulus::integrate(model, q_env, v_env, 0.025F, q_env);
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expected[static_cast<std::size_t>(coordinate) * batch_size + env] = q_env[coordinate];
        }
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    float* d_q_from = articulus::cuda::detail::allocate<float>(q_count);
    float* d_q_to = articulus::cuda::detail::allocate<float>(q_count);
    float* d_v = articulus::cuda::detail::allocate<float>(v_count);
    float* d_q_output = articulus::cuda::detail::allocate<float>(q_count);
    float* d_difference = articulus::cuda::detail::allocate<float>(v_count);
    float* d_distance = articulus::cuda::detail::allocate<float>(batch_size);
    float* d_random = articulus::cuda::detail::allocate<float>(q_count);
    std::uint8_t* d_valid = articulus::cuda::detail::allocate<std::uint8_t>(batch_size);
    articulus::cuda::detail::copy_to_device(d_q_from, q_from.data(), q_count);
    articulus::cuda::detail::copy_to_device(d_q_to, q_to.data(), q_count);
    articulus::cuda::detail::copy_to_device(d_v, v.data(), v_count);

    articulus::cuda::integrate(device_model, device_batch, d_q_from, d_v, 0.025F, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA integrate synchronization");
    std::vector<float> actual(q_count);
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA integrate output D2H");
    for (std::size_t index = 0; index < q_count; ++index) {
        expect_near(
            actual[index], expected[index], 3e-5F, "CUDA configuration integrate differs from CPU");
    }

    articulus::cuda::interpolate(device_model, device_batch, d_q_from, d_q_to, 0.5F, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA interpolate synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA interpolate output D2H");
    for (std::size_t index = 0; index < q_count; ++index) {
        expect_near(actual[index], expected_interpolation[index], 3e-5F,
            "CUDA configuration interpolate differs from CPU");
    }

    articulus::cuda::difference(device_model, device_batch, d_q_from, d_q_to, d_difference);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA difference synchronization");
    std::vector<float> actual_difference(v_count);
    articulus::cuda::detail::check(cudaMemcpy(actual_difference.data(), d_difference,
                                       v_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA difference output D2H");
    for (std::size_t index = 0; index < v_count; ++index) {
        expect_near(actual_difference[index], expected_difference[index], 3e-5F,
            "CUDA configuration difference differs from CPU");
    }

    articulus::cuda::distance(device_model, device_batch, d_q_from, d_q_to, d_distance);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA distance synchronization");
    std::vector<float> actual_distance(batch_size);
    articulus::cuda::detail::check(cudaMemcpy(actual_distance.data(), d_distance,
                                       batch_size * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA distance output D2H");
    for (int env = 0; env < batch_size; ++env) {
        expect_near(actual_distance[env], expected_distance[env], 3e-5F,
            "CUDA configuration distance differs from CPU");
    }

    articulus::cuda::zero(device_model, device_batch, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA zero synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA zero output D2H");
    for (int env = 0; env < batch_size; ++env) {
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + env],
                expected_zero[coordinate], 3e-6F, "CUDA zero configuration differs from CPU");
        }
    }

    articulus::cuda::neutral(device_model, device_batch, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA neutral synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA neutral output D2H");
    for (int env = 0; env < batch_size; ++env) {
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + env],
                expected_neutral[coordinate], 3e-6F, "CUDA neutral configuration differs from CPU");
        }
    }

    articulus::cuda::random_configuration(
        device_model, device_batch, 0x12345678ULL, d_random, 1.0F);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA random synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_random, q_count * sizeof(float), cudaMemcpyDeviceToHost),
        "CUDA random output D2H");
    for (int env = 0; env < batch_size; ++env) {
        float q_env[15] { };
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            q_env[coordinate] = actual[static_cast<std::size_t>(coordinate) * batch_size + env];
        }
        if (!articulus::is_configuration_valid(model, q_env, 2e-5F)) {
            throw std::runtime_error("CUDA random configuration is invalid");
        }
        if (q_env[0] < -1.25F || q_env[0] > 1.5F) {
            throw std::runtime_error("CUDA random configuration violates scalar limits");
        }
    }
    articulus::cuda::is_configuration_valid(device_model, device_batch, d_random, d_valid);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA validity synchronization");
    std::vector<std::uint8_t> validity(batch_size);
    articulus::cuda::detail::check(cudaMemcpy(validity.data(), d_valid,
                                       batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost),
        "CUDA validity output D2H");
    for (std::uint8_t value : validity) {
        if (value != 1) {
            throw std::runtime_error("CUDA validity rejects a valid random configuration");
        }
    }
    std::vector<float> invalid_configuration = actual;
    invalid_configuration[batch_size] = 2.0F;
    articulus::cuda::detail::copy_to_device(d_random, invalid_configuration.data(), q_count);
    articulus::cuda::is_configuration_valid(device_model, device_batch, d_random, d_valid);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA invalidity synchronization");
    articulus::cuda::detail::check(cudaMemcpy(validity.data(), d_valid,
                                       batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost),
        "CUDA invalidity output D2H");
    if (validity[0] != 0) {
        throw std::runtime_error("CUDA validity accepts an invalid quaternion");
    }

    cudaFree(d_q_from);
    cudaFree(d_q_to);
    cudaFree(d_v);
    cudaFree(d_q_output);
    cudaFree(d_difference);
    cudaFree(d_distance);
    cudaFree(d_random);
    cudaFree(d_valid);
}

void test_cuda_one_dof_aba()
{
    articulus::Model<float> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<float>::from_com(1.4F, { 0.1F, -0.02F, 0.03F },
        articulus::Mat3<float>(0.2F, 0.0F, 0.0F, 0.0F, 0.25F, 0.0F, 0.0F, 0.0F, 0.3F));
    model.add_body("hinge", 0, articulus::JointModel<float>::revolute({ 0.2F, 0.4F, 0.7F }),
        articulus::SE3<float> { articulus::SO3<float>(articulus::Mat3<float>::rotation_y(0.2F)),
            { 0.3F, -0.1F, 0.2F } },
        inertia);
    model.set_gravity({ 0.3F, -0.4F, -9.6F });

    constexpr int batch_size = 5;
    articulus::BatchState<float> host_state(model, batch_size);
    std::vector<articulus::SpatialForce<float>> external_forces(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const float scale = static_cast<float>(env + 1);
        host_state.q_at(0)[env] = 0.15F * scale;
        host_state.v_at(0)[env] = -0.08F + 0.01F * scale;
        host_state.tau_at(0)[env] = 0.4F - 0.03F * scale;
        external_forces[static_cast<std::size_t>(1) * batch_size + env]
            = { { 0.02F * scale, -0.01F, 0.015F }, { 0.1F, -0.04F, 0.03F } };
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_tau(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA one-DoF ABA synchronization");
    device_batch.download_accelerations(host_state);

    articulus::Workspace<float> workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        const float q[] = { host_state.q_at(0)[env] };
        const float v[] = { host_state.v_at(0)[env] };
        const float tau[] = { host_state.tau_at(0)[env] };
        const articulus::SpatialForce<float> external[] = { external_forces[env],
            external_forces[static_cast<std::size_t>(1) * batch_size + env] };
        float expected[1] { };
        articulus::aba(model, workspace, q, v, tau, external, expected);
        expect_near(
            host_state.a_at(0)[env], expected[0], 4e-4F, "CUDA one-DoF ABA differs from CPU");
    }
}

void test_cuda_free_floating_base()
{
    articulus::Model<float> model;
    const auto base_inertia = articulus::SpatialInertia<float>::from_com(4.0F,
        { 0.08F, -0.04F, 0.12F }, { 0.7F, 0.01F, 0.02F, 0.01F, 0.8F, 0.03F, 0.02F, 0.03F, 0.9F });
    const int base = model.add_free_floating_base("base", base_inertia);
    model.add_body("hinge", base, articulus::JointModel<float>::revolute({ 0, 0, 1 }),
        { articulus::SO3<float>::identity(), { 0.35F, 0.0F, 0.15F } },
        articulus::SpatialInertia<float>::from_com(1.2F, { 0.2F, 0.0F, 0.0F },
            { 0.2F, 0.0F, 0.0F, 0.0F, 0.25F, 0.01F, 0.0F, 0.01F, 0.3F }));
    model.set_gravity({ 0.4F, -0.7F, -9.6F });

    constexpr int batch_size = 5;
    articulus::BatchState<float> state(model, batch_size);
    std::vector<float> input_tau(state.tau.size());
    std::vector<float> expected_tau(state.tau.size());
    std::vector<float> expected_accelerations(state.a.size());
    std::vector<articulus::SE3<float>> expected_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    articulus::Workspace<float> scalar_workspace(model);
    for (int environment = 0; environment < batch_size; ++environment) {
        const float scale = static_cast<float>(environment + 1);
        float q[8] { };
        float v[7] { };
        float a[7] { };
        float tau[7] { };
        articulus::zero(model, q);
        const auto rotation
            = articulus::Quaternion<float>::exp({ 0.03F * scale, -0.02F * scale, 0.01F * scale });
        q[0] = rotation.w;
        q[1] = rotation.x;
        q[2] = rotation.y;
        q[3] = rotation.z;
        q[4] = 0.1F * scale;
        q[5] = -0.05F * scale;
        q[6] = 0.6F + 0.02F * scale;
        q[7] = 0.15F * scale;
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = 0.02F * (static_cast<float>(coordinate) - 2.0F) + 0.003F * scale;
            a[coordinate] = -0.015F * (static_cast<float>(coordinate) - 1.0F) + 0.002F * scale;
            tau[coordinate] = 0.06F * (static_cast<float>(coordinate) - 3.0F) + 0.01F * scale;
            state.v_at(coordinate)[environment] = v[coordinate];
            state.a_at(coordinate)[environment] = a[coordinate];
            state.tau_at(coordinate)[environment] = tau[coordinate];
            input_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                = tau[coordinate];
        }
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            state.q_at(coordinate)[environment] = q[coordinate];
        }

        std::vector<articulus::SE3<float>> poses(static_cast<std::size_t>(model.num_bodies()));
        articulus::forward_kinematics(model, scalar_workspace, q, poses.data());
        articulus::rnea(model, scalar_workspace, q, v, a, tau);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                = tau[coordinate];
        }
        float expected_a[7] { };
        // input_tau is degree-of-freedom-major, so gather the lane for the
        // scalar reference rather than passing its strided storage directly.
        float lane_tau[7] { };
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            lane_tau[coordinate]
                = input_tau[static_cast<std::size_t>(coordinate) * batch_size + environment];
        }
        articulus::aba(model, scalar_workspace, q, v, lane_tau, expected_a);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size + environment]
                = expected_a[coordinate];
        }
        for (int body = 0; body < model.num_bodies(); ++body) {
            expected_poses[static_cast<std::size_t>(body) * batch_size + environment] = poses[body];
        }
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(state);
    articulus::cuda::forward_kinematics(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating FK synchronization");
    std::vector<articulus::SE3<float>> actual_poses(expected_poses.size());
    device_batch.download_body_poses(actual_poses);
    for (std::size_t index = 0; index < expected_poses.size(); ++index) {
        for (int entry = 0; entry < 9; ++entry) {
            expect_near(actual_poses[index].rotation.matrix().v[entry],
                expected_poses[index].rotation.matrix().v[entry], 3e-5F,
                "CUDA free-floating FK rotation differs from CPU");
        }
        expect_near(actual_poses[index].translation.x, expected_poses[index].translation.x, 3e-5F,
            "CUDA free-floating FK x differs from CPU");
        expect_near(actual_poses[index].translation.y, expected_poses[index].translation.y, 3e-5F,
            "CUDA free-floating FK y differs from CPU");
        expect_near(actual_poses[index].translation.z, expected_poses[index].translation.z, 3e-5F,
            "CUDA free-floating FK z differs from CPU");
    }

    articulus::cuda::rnea(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating RNEA synchronization");
    device_batch.download_tau(state);
    for (std::size_t index = 0; index < state.tau.size(); ++index) {
        expect_near(state.tau[index], expected_tau[index], 4e-3F,
            "CUDA free-floating RNEA differs from CPU");
    }

    state.tau = input_tau;
    device_batch.upload_tau(state);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating ABA synchronization");
    device_batch.download_accelerations(state);
    for (std::size_t index = 0; index < state.a.size(); ++index) {
        expect_near(state.a[index], expected_accelerations[index], 5e-3F,
            "CUDA free-floating ABA differs from CPU");
    }
}

void test_cuda_two_dof_aba()
{
    articulus::Model<float> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<float>::from_com(1.1F, { -0.04F, 0.08F, 0.02F },
        articulus::Mat3<float>(0.18F, 0.0F, 0.0F, 0.0F, 0.22F, 0.0F, 0.0F, 0.0F, 0.27F));
    model.add_body("cylindrical", 0,
        articulus::JointModel<float>::cylindrical({ 0.3F, 0.5F, 0.8F }),
        articulus::SE3<float> { articulus::SO3<float>(articulus::Mat3<float>::rotation_x(-0.15F)),
            { -0.2F, 0.25F, 0.1F } },
        inertia);
    model.set_gravity({ -0.2F, 0.35F, -9.65F });

    constexpr int batch_size = 5;
    articulus::BatchState<float> host_state(model, batch_size);
    std::vector<articulus::SpatialForce<float>> external_forces(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const float scale = static_cast<float>(env + 1);
        host_state.q_at(0)[env] = -0.12F * scale;
        host_state.q_at(1)[env] = 0.04F * scale;
        host_state.v_at(0)[env] = 0.06F - 0.01F * scale;
        host_state.v_at(1)[env] = -0.03F + 0.015F * scale;
        host_state.tau_at(0)[env] = 0.25F - 0.02F * scale;
        host_state.tau_at(1)[env] = -0.15F + 0.03F * scale;
        external_forces[static_cast<std::size_t>(1) * batch_size + env]
            = { { -0.01F * scale, 0.02F, 0.03F }, { 0.04F, -0.05F, 0.02F } };
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_tau(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA two-DoF ABA synchronization");
    device_batch.download_accelerations(host_state);

    articulus::Workspace<float> workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        const float q[] = { host_state.q_at(0)[env], host_state.q_at(1)[env] };
        const float v[] = { host_state.v_at(0)[env], host_state.v_at(1)[env] };
        const float tau[] = { host_state.tau_at(0)[env], host_state.tau_at(1)[env] };
        const articulus::SpatialForce<float> external[] = { external_forces[env],
            external_forces[static_cast<std::size_t>(1) * batch_size + env] };
        float expected[2] { };
        articulus::aba(model, workspace, q, v, tau, external, expected);
        for (int coordinate = 0; coordinate < 2; ++coordinate) {
            expect_near(host_state.a_at(coordinate)[env], expected[coordinate], 5e-4F,
                "CUDA two-DoF ABA differs from CPU");
        }
    }
}

void test_cuda_aba_positive_definite_edge_cases()
{
    auto run = [](const articulus::Model<float>& model) {
        constexpr int batch_size = 3;
        articulus::BatchState<float> state(model, batch_size);
        articulus::cuda::DeviceModel<float> device_model(model);
        articulus::cuda::Batch<float> device_batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        device_batch.upload_state(state);
        device_batch.upload_tau(state);
        articulus::cuda::aba(device_model, device_batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA edge-case ABA synchronization");
        device_batch.download_accelerations(state);
        return state.a;
    };

    {
        const float small_mass = articulus::math::constants<float>::epsilon * 1024.0F;
        articulus::Model<float> model;
        model.add_root();
        model.add_body("small_translation", 0, articulus::JointModel<float>::translation3(),
            articulus::SE3<float>::identity(),
            articulus::SpatialInertia<float>::from_com(
                small_mass, { 0.0F, 0.0F, 0.0F }, articulus::Mat3<float>::identity()));
        const std::vector<float> acceleration = run(model);
        for (const float value : acceleration) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("CUDA small positive-definite ABA returned non-finite");
            }
        }
    }

    {
        articulus::Model<float> model;
        model.add_root();
        model.add_body("negative_translation", 0, articulus::JointModel<float>::translation3(),
            articulus::SE3<float>::identity(),
            articulus::SpatialInertia<float>::from_com(
                -1.0F, { 0.0F, 0.0F, 0.0F }, articulus::Mat3<float>::identity()));
        const std::vector<float> acceleration = run(model);
        for (const float value : acceleration) {
            if (std::isfinite(value)) {
                throw std::runtime_error("CUDA indefinite translation inertia was accepted");
            }
        }
    }
}

int main()
{
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        std::cerr << "CUDA device unavailable; skipping\n";
        return 77;
    }

    try {
        articulus::Model<float> metadata_model;
        metadata_model.add_root();
        articulus::JointInfo<float> hinge_info;
        hinge_info.name = "hinge";
        hinge_info.limits = { true, -1.25F, 1.5F, true, 2.5F, true, 8.0F };
        hinge_info.has_damping = true;
        hinge_info.damping = 0.15F;
        hinge_info.has_friction = true;
        hinge_info.friction = 0.03F;
        metadata_model.add_body("hinge", 0, articulus::JointModel<float>::revolute({ 0, 0, 1 }),
            articulus::SE3<float>::identity(), articulus::SpatialInertia<float> { }, hinge_info);
        metadata_model.add_body(
            "free", 1, articulus::JointModel<float>::se3(), articulus::SE3<float>::identity());

        articulus::cuda::DeviceModel<float> metadata_device_model(metadata_model);
        test_cuda_configuration_algorithms();
        test_cuda_one_dof_aba();
        test_cuda_free_floating_base();
        test_cuda_two_dof_aba();
        test_cuda_aba_positive_definite_edge_cases();
        MetadataSnapshot* device_snapshot = nullptr;
        articulus::cuda::detail::check(
            cudaMalloc(reinterpret_cast<void**>(&device_snapshot), sizeof(MetadataSnapshot)),
            "cudaMalloc metadata snapshot");
        read_metadata_kernel<<<1, 1>>>(metadata_device_model.view(), device_snapshot);
        articulus::cuda::detail::check(cudaGetLastError(), "metadata kernel launch");
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "metadata kernel synchronization");
        MetadataSnapshot host_snapshot;
        articulus::cuda::detail::check(cudaMemcpy(&host_snapshot, device_snapshot,
                                           sizeof(MetadataSnapshot), cudaMemcpyDeviceToHost),
            "cudaMemcpy metadata snapshot D2H");
        articulus::cuda::detail::check(cudaFree(device_snapshot), "cudaFree metadata snapshot");

        if (host_snapshot.has_position_limits != 1 || host_snapshot.has_velocity_limit != 1
            || host_snapshot.has_effort_limit != 1 || host_snapshot.has_damping != 1
            || host_snapshot.has_friction != 1) {
            throw std::runtime_error("CUDA joint metadata flags differ from CPU");
        }
        expect_near(host_snapshot.position_lower, -1.25F, 0.0F,
            "CUDA joint position lower limit differs from CPU");
        expect_near(host_snapshot.position_upper, 1.5F, 0.0F,
            "CUDA joint position upper limit differs from CPU");
        expect_near(
            host_snapshot.velocity, 2.5F, 0.0F, "CUDA joint velocity limit differs from CPU");
        expect_near(host_snapshot.effort, 8.0F, 0.0F, "CUDA joint effort limit differs from CPU");
        expect_near(host_snapshot.damping, 0.15F, 0.0F, "CUDA joint damping differs from CPU");
        expect_near(host_snapshot.friction, 0.03F, 0.0F, "CUDA joint friction differs from CPU");
        expect_near(host_snapshot.lower_q_first, -1.25F, 0.0F,
            "CUDA expanded lower q limit differs from CPU");
        expect_near(host_snapshot.upper_q_first, 1.5F, 0.0F,
            "CUDA expanded upper q limit differs from CPU");
        const float unbounded = std::numeric_limits<float>::max();
        expect_near(host_snapshot.lower_q_second, -unbounded, 0.0F,
            "CUDA multidof lower q limit differs from CPU");
        expect_near(host_snapshot.upper_q_second, unbounded, 0.0F,
            "CUDA multidof upper q limit differs from CPU");
        expect_near(host_snapshot.velocity_first, 2.5F, 0.0F,
            "CUDA expanded velocity limit differs from CPU");
        expect_near(
            host_snapshot.effort_first, 8.0F, 0.0F, "CUDA expanded effort limit differs from CPU");
        expect_near(host_snapshot.velocity_second, unbounded, 0.0F,
            "CUDA multidof velocity limit differs from CPU");
        expect_near(host_snapshot.effort_second, unbounded, 0.0F,
            "CUDA multidof effort limit differs from CPU");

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
            const auto ball_rotation = articulus::Quaternion<float>::exp(
                { 0.01F * scale, -0.02F * scale, 0.015F * scale });
            const auto free_rotation = articulus::Quaternion<float>::exp(
                { -0.015F * scale, 0.01F * scale, 0.02F * scale });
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
            expect_near(
                roundtrip_state.q[index], host_state.q[index], 0.0F, "CUDA state q roundtrip");
        }
        for (std::size_t index = 0; index < host_state.v.size(); ++index) {
            expect_near(
                roundtrip_state.v[index], host_state.v[index], 0.0F, "CUDA state v roundtrip");
        }
        for (std::size_t index = 0; index < host_state.a.size(); ++index) {
            expect_near(
                roundtrip_state.a[index], host_state.a[index], 0.0F, "CUDA state a roundtrip");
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

        articulus::cuda::frame_jacobian(device_model, device_batch, tool);
        const cudaError_t frame_jacobian_sync_status = cudaDeviceSynchronize();
        if (frame_jacobian_sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(frame_jacobian_sync_status));
        }
        std::vector<float> device_frame_jacobian(
            static_cast<std::size_t>(6) * model.nv() * batch_size);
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
        std::vector<float> device_body_jacobian(
            static_cast<std::size_t>(6) * model.nv() * batch_size);
        device_batch.download_jacobian(device_body_jacobian);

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
            std::vector<articulus::SpatialMotion<float>> expected_body_velocities(
                model.num_bodies());
            std::vector<articulus::SpatialMotion<float>> expected_world_body_velocities(
                model.num_bodies());
            std::vector<articulus::SpatialMotion<float>> expected_frame_velocities(
                model.num_frames());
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
                expect_near(actual_frame_pose.translation[row],
                    expected_frame_pose.translation[row], 2e-5F,
                    "CUDA frame translation differs from CPU");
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
                        = device_body_jacobian[(static_cast<std::size_t>(6) * column + row)
                                * batch_size
                            + env];
                    expect_near(actual, expected_body_jacobian[6 * column + row], 3e-4F,
                        "CUDA body Jacobian differs from CPU");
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
                    "CUDA ABA differs from CPU");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus CUDA tests passed\n";
    return EXIT_SUCCESS;
}
