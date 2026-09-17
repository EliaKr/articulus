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
using articulus_test::expect_near;

namespace
{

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

void run_cuda_configuration_tests() { test_cuda_configuration_algorithms(); }
