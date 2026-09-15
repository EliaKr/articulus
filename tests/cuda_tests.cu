#include <articulus/cuda/batch.hpp>

#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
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

} // namespace

int main()
{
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
            2.0F, { 0.1F, -0.2F, 0.3F }, articulus::Mat3<float>::identity());
        const auto free_inertia
            = articulus::SpatialInertia<float>::from_com(1.5F, { -0.2F, 0.15F, 0.25F },
                articulus::Mat3<float>(0.4F, 0.0F, 0.0F, 0.0F, 0.5F, 0.0F, 0.0F, 0.0F, 0.6F));
        model.add_body("ball", 0, articulus::JointModel<float>::spherical(),
            articulus::SE3<float>::identity(), ball_inertia);
        model.add_body("free", 1, articulus::JointModel<float>::free(),
            articulus::SE3<float> { articulus::SO3<float>::identity(), { 0.3F, -0.1F, 0.2F } },
            free_inertia);
        const int tool = model.add_frame("tool", 2,
            articulus::SE3<float> { articulus::SO3<float>(articulus::Mat3<float>::rotation_y(0.2F)),
                { 0.25F, 0.1F, -0.2F } });

        constexpr int batch_size = 16;
        articulus::BatchState<float> host_state(model, batch_size);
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
            host_state.q_at(4)[env] = 0.01F * scale;
            host_state.q_at(5)[env] = -0.02F * scale;
            host_state.q_at(6)[env] = 0.015F * scale;
            host_state.q_at(7)[env] = free_rotation.w;
            host_state.q_at(8)[env] = free_rotation.x;
            host_state.q_at(9)[env] = free_rotation.y;
            host_state.q_at(10)[env] = free_rotation.z;
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                host_state.v_at(coordinate)[env]
                    = 0.01F * (static_cast<float>(coordinate) - 3.0F) + 0.001F * scale;
                host_state.a_at(coordinate)[env]
                    = -0.015F * (static_cast<float>(coordinate) - 4.0F) + 0.0005F * scale;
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

        articulus::cuda::forward_frame_kinematics(0, device_model, device_batch);
        const cudaError_t fk_sync_status = cudaDeviceSynchronize();
        if (fk_sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(fk_sync_status));
        }
        std::vector<articulus::SE3<float>> device_frame_poses(batch_size);
        device_batch.download_frame_poses(device_frame_poses);

        articulus::cuda::frame_jacobian(0, device_model, device_batch, tool);
        const cudaError_t frame_jacobian_sync_status = cudaDeviceSynchronize();
        if (frame_jacobian_sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(frame_jacobian_sync_status));
        }
        std::vector<float> device_frame_jacobian(
            static_cast<std::size_t>(6) * model.nv() * batch_size);
        device_batch.download_jacobian(device_frame_jacobian);

        articulus::cuda::frame_jacobian(
            0, device_model, device_batch, tool, articulus::ReferenceFrame::World);
        const cudaError_t world_frame_jacobian_sync_status = cudaDeviceSynchronize();
        if (world_frame_jacobian_sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(world_frame_jacobian_sync_status));
        }
        std::vector<float> device_world_frame_jacobian(
            static_cast<std::size_t>(6) * model.nv() * batch_size);
        device_batch.download_jacobian(device_world_frame_jacobian);

        articulus::cuda::body_jacobian(0, device_model, device_batch, 2);
        const cudaError_t body_jacobian_sync_status = cudaDeviceSynchronize();
        if (body_jacobian_sync_status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(body_jacobian_sync_status));
        }
        std::vector<float> device_body_jacobian(
            static_cast<std::size_t>(6) * model.nv() * batch_size);
        device_batch.download_jacobian(device_body_jacobian);

        articulus::SingleWorkspace<float> host_workspace(model);
        articulus::JacobianWorkspace<float> host_jacobians(model);
        for (int env = 0; env < batch_size; ++env) {
            float q[11] { };
            float v[9] { };
            float a[9] { };
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[coordinate] = host_state.q_at(coordinate)[env];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[coordinate] = host_state.v_at(coordinate)[env];
                a[coordinate] = host_state.a_at(coordinate)[env];
            }
            float expected[9] { };
            articulus::rnea(model, q, v, a, expected, host_workspace);
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(host_state.tau_at(coordinate)[env], expected[coordinate], 3e-3F,
                    "CUDA RNEA differs from CPU");
            }

            articulus::forward_kinematics(model, q, host_workspace);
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

            float expected_frame_jacobian[54] { };
            articulus::frame_jacobian(
                model, q, tool, host_workspace, host_jacobians, expected_frame_jacobian);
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
            articulus::frame_jacobian(model, q, tool, host_workspace, host_jacobians,
                expected_world_frame_jacobian, articulus::ReferenceFrame::World);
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
            articulus::body_jacobian(
                model, q, 2, host_workspace, host_jacobians, expected_body_jacobian);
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
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus CUDA tests passed\n";
    return EXIT_SUCCESS;
}
