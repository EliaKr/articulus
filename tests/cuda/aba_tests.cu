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

void run_cuda_aba_tests()
{
    test_cuda_one_dof_aba();
    test_cuda_free_floating_base();
    test_cuda_two_dof_aba();
    test_cuda_aba_positive_definite_edge_cases();
}
