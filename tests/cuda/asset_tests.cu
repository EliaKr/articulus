#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/parity/assets.hpp"
#include "../support/robot_assets.hpp"
#include "../support/test_runner.hpp"

namespace
{

    template <class T> struct CudaAssetBatch
    {
        static constexpr int batch_size = 5;
        static constexpr T pose_tolerance = std::is_same_v<T, float> ? T(2e-3) : T(3e-10);
        static constexpr T motion_tolerance = std::is_same_v<T, float> ? T(4e-3) : T(4e-10);
        static constexpr T dynamics_tolerance = std::is_same_v<T, float> ? T(8e-3) : T(8e-10);
        static constexpr T jacobian_tolerance = std::is_same_v<T, float> ? T(5e-3) : T(5e-10);

        articulus_test::parity::AssetFixture<T> fixture;
        articulus::cuda::DeviceModel<T> device_model;
        articulus::cuda::Batch<T> batch;

        explicit CudaAssetBatch(const articulus_test::robot_assets::Asset& asset) :
            fixture(asset, batch_size,
                asset.name == "go2" ? std::uint64_t { 0x61f2a9c3ULL }
                                    : std::uint64_t { 0xa13d7e29ULL }),
            device_model(fixture.model),
            batch(device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config())
        {
            batch.upload_state(fixture.source);
            batch.upload_external_forces(fixture.external);
        }
    };

    // Body and frame poses, and velocities and accelerations in Local and LocalWorldAligned.
    template <class T> void test_asset_kinematics(const articulus_test::robot_assets::Asset& asset)
    {
        CudaAssetBatch<T> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;

        articulus_test::parity::AssetKinematicsOutputs<T> out(
            model.num_bodies(), model.num_frames(), run.fixture.batch_size);

        articulus::cuda::forward_frame_kinematics(run.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset FK synchronization");
        batch.download_body_poses(out.body_poses);
        batch.download_frame_poses(out.frame_poses);

        articulus::cuda::forward_frame_velocities(run.device_model, batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset velocity synchronization");
        batch.download_body_velocities(out.body_velocities);
        batch.download_body_velocities(
            out.world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_velocities(out.frame_velocities);
        batch.download_frame_velocities(
            out.world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::cuda::forward_frame_accelerations(run.device_model, batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset acceleration synchronization");
        batch.download_body_accelerations(out.body_accelerations);
        batch.download_body_accelerations(
            out.world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_accelerations(out.frame_accelerations);
        batch.download_frame_accelerations(
            out.world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

        run.fixture.verify_kinematics(
            out, CudaAssetBatch<T>::pose_tolerance, CudaAssetBatch<T>::motion_tolerance, "CUDA");
    }

    // RNEA and ABA with the external forces applied.
    template <class T> void test_asset_dynamics(const articulus_test::robot_assets::Asset& asset)
    {
        CudaAssetBatch<T> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;

        articulus::cuda::rnea(run.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset RNEA synchronization");
        articulus::BatchState<T> rnea_output(model, run.fixture.batch_size);
        batch.download_tau(rnea_output);

        batch.upload_tau(run.fixture.source);
        articulus::cuda::aba(run.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset ABA synchronization");
        articulus::BatchState<T> aba_output(model, run.fixture.batch_size);
        batch.download_accelerations(aba_output);

        run.fixture.verify_dynamics(
            rnea_output, aba_output, CudaAssetBatch<T>::dynamics_tolerance, "CUDA");
    }

    // The LocalWorldAligned Jacobian of the last body and the Local Jacobian of the tip frame.
    template <class T> void test_asset_jacobians(const articulus_test::robot_assets::Asset& asset)
    {
        CudaAssetBatch<T> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;
        const std::size_t entries
            = static_cast<std::size_t>(6) * model.nv() * run.fixture.batch_size;

        articulus::cuda::body_jacobian(run.device_model, batch, run.fixture.target_body,
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset body Jacobian synchronization");
        std::vector<T> actual_body_jacobian(entries);
        batch.download_jacobian(actual_body_jacobian);

        articulus::cuda::frame_jacobian(
            run.device_model, batch, run.fixture.target_frame, articulus::ReferenceFrame::Local);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset frame Jacobian synchronization");
        std::vector<T> actual_frame_jacobian(entries);
        batch.download_jacobian(actual_frame_jacobian);

        run.fixture.verify_jacobians(actual_body_jacobian, actual_frame_jacobian,
            CudaAssetBatch<T>::jacobian_tolerance, "CUDA");
    }

} // namespace

articulus_test::TestCases cuda_asset_cases()
{
    articulus_test::TestCases result;
    for (const auto& asset : articulus_test::robot_assets::representative_assets) {
        const std::string name = "[" + std::string(asset.name) + "]";
        result.push_back(
            { "kinematics<float>" + name, [asset] { test_asset_kinematics<float>(asset); } });
        result.push_back(
            { "kinematics<double>" + name, [asset] { test_asset_kinematics<double>(asset); } });
        result.push_back(
            { "dynamics<float>" + name, [asset] { test_asset_dynamics<float>(asset); } });
        result.push_back(
            { "dynamics<double>" + name, [asset] { test_asset_dynamics<double>(asset); } });
        result.push_back(
            { "jacobians<float>" + name, [asset] { test_asset_jacobians<float>(asset); } });
        result.push_back(
            { "jacobians<double>" + name, [asset] { test_asset_jacobians<double>(asset); } });
    }
    return result;
}
