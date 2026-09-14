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
        const auto ball_inertia = articulus::SpatialInertia<float>::from_com(
            2.0F, {0.1F, -0.2F, 0.3F}, articulus::Mat3<float>::identity());
        const auto free_inertia = articulus::SpatialInertia<float>::from_com(
            1.5F, {-0.2F, 0.15F, 0.25F}, articulus::Mat3<float>(
                0.4F, 0.0F, 0.0F, 0.0F, 0.5F, 0.0F, 0.0F, 0.0F, 0.6F));
        model.add_body(
            "ball", 0, articulus::JointModel<float>::spherical(),
            articulus::SE3<float>::identity(), ball_inertia);
        model.add_body(
            "free", 1, articulus::JointModel<float>::free(),
            articulus::SE3<float>{articulus::SO3<float>::identity(), {0.3F, -0.1F, 0.2F}},
            free_inertia);

        constexpr int batch_size = 16;
        articulus::BatchState<float> host_state(model, batch_size);
        for (int env = 0; env < batch_size; ++env) {
            const float scale = static_cast<float>(env);
            const auto ball_rotation = articulus::Quaternion<float>::exp(
                {0.01F * scale, -0.02F * scale, 0.015F * scale});
            const auto free_rotation = articulus::Quaternion<float>::exp(
                {-0.015F * scale, 0.01F * scale, 0.02F * scale});
            host_state.q_at(0)[env] = ball_rotation.w;
            host_state.q_at(1)[env] = ball_rotation.x;
            host_state.q_at(2)[env] = ball_rotation.y;
            host_state.q_at(3)[env] = ball_rotation.z;
            host_state.q_at(4)[env] = 0.01F * scale;
            host_state.q_at(5)[env] = -0.02F * scale;
            host_state.q_at(6)[env] = 0.015F * scale;
            host_state.q_at(7)[env] = free_rotation.w;
            host_state.q_at(8)[env] = free_rotation.x;
            host_state.q_at(9)[env] = free_rotation.y;
            host_state.q_at(10)[env] = free_rotation.z;
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                host_state.qd_at(coordinate)[env] =
                    0.01F * (static_cast<float>(coordinate) - 3.0F) + 0.001F * scale;
                host_state.qdd_at(coordinate)[env] =
                    -0.015F * (static_cast<float>(coordinate) - 4.0F) + 0.0005F * scale;
            }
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
            float q[11]{};
            float qd[9]{};
            float qdd[9]{};
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[coordinate] = host_state.q_at(coordinate)[env];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                qd[coordinate] = host_state.qd_at(coordinate)[env];
                qdd[coordinate] = host_state.qdd_at(coordinate)[env];
            }
            float expected[9]{};
            articulus::rnea(model, q, qd, qdd, expected, host_workspace);
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(
                    host_state.tau_at(coordinate)[env], expected[coordinate], 3e-3F,
                    "CUDA RNEA differs from CPU");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus CUDA tests passed\n";
    return EXIT_SUCCESS;
}
