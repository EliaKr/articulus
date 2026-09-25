#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/principal_axis_model.hpp"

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

void run_cuda_axis_specialization_tests()
{
    check_batch_matches_tilted<float>(2e-3);
    check_batch_matches_tilted<double>(1e-6);
}
