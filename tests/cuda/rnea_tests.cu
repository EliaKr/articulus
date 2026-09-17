#include <articulus/cuda.hpp>

#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

void test_cuda_rnea_external_forces()
{
    articulus::Model<float> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<float>::from_com(
        1.5F, { 0.1F, -0.05F, 0.2F }, articulus::Mat3<float>::identity());
    const int hinge
        = model.add_body("hinge", 0, articulus::JointModel<float>::revolute({ 0.0F, 0.0F, 1.0F }),
            articulus::SE3<float>::identity(), inertia);
    const int slider = model.add_body("slider", hinge,
        articulus::JointModel<float>::prismatic({ 1.0F, 0.0F, 0.0F }),
        articulus::SE3<float> { articulus::SO3<float>::identity(), { 0.3F, 0.0F, 0.1F } }, inertia);
    model.set_gravity({ 0.3F, -0.4F, -9.7F });

    constexpr int batch_size = 5;
    articulus::BatchState<float> host_state(model, batch_size);
    std::vector<articulus::SpatialForce<float>> external_forces(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    for (int environment = 0; environment < batch_size; ++environment) {
        const float scale = static_cast<float>(environment + 1);
        host_state.q_at(0)[environment] = 0.1F * scale;
        host_state.q_at(1)[environment] = -0.15F * scale;
        host_state.v_at(0)[environment] = 0.2F * scale;
        host_state.v_at(1)[environment] = -0.1F * scale;
        host_state.a_at(0)[environment] = -0.3F * scale;
        host_state.a_at(1)[environment] = 0.25F * scale;
        external_forces[static_cast<std::size_t>(hinge) * batch_size + environment]
            = { { 0.05F * scale, -0.02F, 0.03F }, { 0.2F, -0.1F * scale, 0.04F } };
        external_forces[static_cast<std::size_t>(slider) * batch_size + environment]
            = { { -0.03F, 0.04F * scale, 0.01F }, { -0.1F, 0.08F, 0.02F * scale } };
    }

    articulus::cuda::DeviceModel<float> device_model(model);
    articulus::cuda::Batch<float> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::rnea(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA RNEA synchronization");
    device_batch.download_tau(host_state);

    articulus::Workspace<float> workspace(model);
    for (int environment = 0; environment < batch_size; ++environment) {
        float q[2] { host_state.q_at(0)[environment], host_state.q_at(1)[environment] };
        float v[2] { host_state.v_at(0)[environment], host_state.v_at(1)[environment] };
        float a[2] { host_state.a_at(0)[environment], host_state.a_at(1)[environment] };
        articulus::SpatialForce<float> environment_forces[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            environment_forces[body]
                = external_forces[static_cast<std::size_t>(body) * batch_size + environment];
        }
        float expected_tau[2] { };
        articulus::rnea(model, workspace, q, v, a, environment_forces, expected_tau);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.tau_at(coordinate)[environment], expected_tau[coordinate], 3e-4F,
                "CUDA external-force RNEA differs from CPU");
        }
    }
}

void run_cuda_rnea_tests() { test_cuda_rnea_external_forces(); }
