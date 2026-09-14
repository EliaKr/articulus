#include <articulus/cuda/batch.hpp>

#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void expect_near(float a, float b, float tolerance, const char* message) {
    if (std::abs(a - b) > tolerance) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        std::cerr << "CUDA device unavailable; skipping\n";
        return 77;
    }

    try {
        articulus::Model<float> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<float>::from_com(
            2.0F, {1.0F, 0.0F, 0.0F}, articulus::Mat3<float>::identity());
        model.add_body(
            "link", 0, articulus::JointType::Revolute,
            articulus::SE3<float>{articulus::SO3<float>::identity(), {0.3F, 0.0F, 0.0F}},
            {0.0F, 1.0F, 0.0F}, inertia);

        constexpr int batch_size = 16;
        articulus::BatchState<float> host_state(model, batch_size);
        for (int env = 0; env < batch_size; ++env) {
            host_state.q_at(0)[env] = 0.01F * static_cast<float>(env);
            host_state.qd_at(0)[env] = 0.0F;
            host_state.qdd_at(0)[env] = 0.0F;
        }

        articulus::cuda::DeviceModel<float> device_model(model);
        articulus::cuda::Batch<float> device_batch(device_model, batch_size);
        device_batch.upload_state(host_state);
        articulus::cuda::rnea(0, device_model, device_batch);
        const cudaError_t sync_status = cudaDeviceSynchronize();
        if (sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(sync_status));
        }
        device_batch.download_tau(host_state);

        articulus::SingleWorkspace<float> host_workspace(model);
        for (int env = 0; env < batch_size; ++env) {
            const float q[] = {host_state.q_at(0)[env]};
            const float qd[] = {host_state.qd_at(0)[env]};
            const float qdd[] = {host_state.qdd_at(0)[env]};
            float expected[] = {0.0F};
            articulus::rnea(model, q, qd, qdd, expected, host_workspace);
            expect_near(
                host_state.tau_at(0)[env], expected[0], 1e-4F,
                "CUDA RNEA differs from CPU");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus CUDA tests passed\n";
    return EXIT_SUCCESS;
}
