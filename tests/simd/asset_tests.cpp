#include <articulus/simd.hpp>

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/parity/assets.hpp"
#include "../support/robot_assets.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_assets
{

    template <class T, int Width> struct SimdAssetBatch
    {
        static constexpr T tolerance = std::is_same_v<T, float> ? T(3e-3) : T(3e-10);
        static constexpr T jacobian_tolerance = std::is_same_v<T, float> ? T(5e-3) : T(5e-10);

        parity::AssetFixture<T> fixture;
        articulus::simd::Batch<T, Width> batch;

        explicit SimdAssetBatch(const robot_assets::Asset& asset) :
            fixture(asset, Width + 3,
                asset.name == "go2" ? std::uint64_t { 0x6f2a4c91ULL }
                                    : std::uint64_t { 0x2a7d1193ULL }),
            batch(fixture.model, fixture.batch_size, 2)
        {
            batch.upload_state(fixture.source);
            batch.upload_external_forces(fixture.external);
        }
    };

    // Body and frame poses, and velocities and accelerations in Local and LocalWorldAligned.
    template <class T, int Width> void test_asset_kinematics(const robot_assets::Asset& asset)
    {
        SimdAssetBatch<T, Width> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;

        parity::AssetKinematicsOutputs<T> out(
            model.num_bodies(), model.num_frames(), run.fixture.batch_size);
        articulus::simd::forward_frame_kinematics(
            model, batch, out.body_poses.data(), out.frame_poses.data());

        articulus::simd::forward_frame_velocities(model, batch);
        batch.download_body_velocities(out.body_velocities);
        batch.download_body_velocities(
            out.world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_velocities(out.frame_velocities);
        batch.download_frame_velocities(
            out.world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::simd::forward_frame_accelerations(model, batch);
        batch.download_body_accelerations(out.body_accelerations);
        batch.download_body_accelerations(
            out.world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_accelerations(out.frame_accelerations);
        batch.download_frame_accelerations(
            out.world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

        run.fixture.verify_kinematics(
            out, SimdAssetBatch<T, Width>::tolerance, SimdAssetBatch<T, Width>::tolerance, "SIMD");
    }

    // RNEA and ABA with the external forces applied.
    template <class T, int Width> void test_asset_dynamics(const robot_assets::Asset& asset)
    {
        SimdAssetBatch<T, Width> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;

        articulus::simd::rnea(model, batch);
        articulus::BatchState<T> rnea_output(model, run.fixture.batch_size);
        batch.download_tau(rnea_output);
        batch.upload_tau(run.fixture.source);
        articulus::simd::aba(model, batch);
        articulus::BatchState<T> aba_output(model, run.fixture.batch_size);
        batch.download_accelerations(aba_output);

        run.fixture.verify_dynamics(
            rnea_output, aba_output, SimdAssetBatch<T, Width>::tolerance, "SIMD");
    }

    // The LocalWorldAligned Jacobian of the last body and the Local Jacobian of the tip frame.
    template <class T, int Width> void test_asset_jacobians(const robot_assets::Asset& asset)
    {
        SimdAssetBatch<T, Width> run(asset);
        const auto& model = run.fixture.model;
        auto& batch = run.batch;
        const std::size_t entries
            = static_cast<std::size_t>(6) * model.nv() * run.fixture.batch_size;

        articulus::simd::body_jacobian(
            model, batch, run.fixture.target_body, articulus::ReferenceFrame::LocalWorldAligned);
        std::vector<T> actual_body_jacobian(entries);
        batch.download_jacobian(actual_body_jacobian);

        articulus::simd::frame_jacobian(
            model, batch, run.fixture.target_frame, articulus::ReferenceFrame::Local);
        std::vector<T> actual_frame_jacobian(entries);
        batch.download_jacobian(actual_frame_jacobian);

        run.fixture.verify_jacobians(actual_body_jacobian, actual_frame_jacobian,
            SimdAssetBatch<T, Width>::jacobian_tolerance, "SIMD");
    }

    TestCases cases()
    {
        TestCases result;
        for (const auto& asset : robot_assets::representative_assets) {
            const std::string name = "[" + std::string(asset.name) + "]";
            result.push_back(
                { "kinematics<float, native>" + name, [asset] {
                     test_asset_kinematics<float, articulus::simd::native_width_v<float>>(asset);
                 } });
            result.push_back(
                { "kinematics<double, native>" + name, [asset] {
                     test_asset_kinematics<double, articulus::simd::native_width_v<double>>(asset);
                 } });
            result.push_back(
                { "dynamics<float, native>" + name, [asset] {
                     test_asset_dynamics<float, articulus::simd::native_width_v<float>>(asset);
                 } });
            result.push_back(
                { "dynamics<double, native>" + name, [asset] {
                     test_asset_dynamics<double, articulus::simd::native_width_v<double>>(asset);
                 } });
            result.push_back(
                { "jacobians<float, native>" + name, [asset] {
                     test_asset_jacobians<float, articulus::simd::native_width_v<float>>(asset);
                 } });
            result.push_back(
                { "jacobians<double, native>" + name, [asset] {
                     test_asset_jacobians<double, articulus::simd::native_width_v<double>>(asset);
                 } });
        }
        return result;
    }

} // namespace articulus_test::simd_assets
