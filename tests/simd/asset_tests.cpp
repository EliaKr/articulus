#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/io/urdf.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/robot_assets.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_assets
{

    template <class T, int Width> void test_asset(const robot_assets::Asset& asset)
    {
        articulus::Model<T> model = robot_assets::load<T>(asset);
        const int target_body = model.num_bodies() - 1;
        const int target_frame = model.add_frame("articulus_test_tip", target_body,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.18))),
                { T(0.04), T(-0.03), T(0.06) } });
        const int nq = model.nq();
        const int nv = model.nv();
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        const int batch_size = Width + 3;
        const T tolerance = std::is_same_v<T, float> ? T(3e-3) : T(3e-10);
        const T jacobian_tolerance = std::is_same_v<T, float> ? T(5e-3) : T(5e-10);

        articulus::BatchState<T> source(model, batch_size);
        std::vector<T> external(static_cast<std::size_t>(body_count) * 6 * batch_size);
        std::mt19937_64 generator(asset.name == "go2" ? 0x6f2a4c91ULL : 0x2a7d1193ULL);
        for (int environment = 0; environment < batch_size; ++environment) {
            const std::vector<T> q = environment == 0
                ? robot_assets::representative_configuration(asset, model)
                : robot_assets::random_configuration(model, generator);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                source.q_at(coordinate)[environment] = q[static_cast<std::size_t>(coordinate)];
            }
            const T scale = T(environment + 1) / T(batch_size + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                source.v_at(coordinate)[environment]
                    = T(0.025) * std::sin(T(coordinate + 1) * T(0.31) + scale);
                source.a_at(coordinate)[environment]
                    = T(0.018) * std::cos(T(coordinate + 1) * T(0.27) - scale);
                source.tau_at(coordinate)[environment]
                    = T(0.06) * std::sin(T(coordinate + 1) * T(0.19) + scale);
            }
            for (int body = 0; body < body_count; ++body) {
                const auto index = [&](int component) {
                    return (static_cast<std::size_t>(body) * 6 + component) * batch_size
                        + environment;
                };
                external[index(0)] = T(0.0008) * scale * T(body + 1);
                external[index(1)] = T(-0.0005) * scale;
                external[index(2)] = T(0.0003) * T(body + 1);
                external[index(3)] = T(-0.001) * scale;
                external[index(4)] = T(0.0007) * T(body + 1);
                external[index(5)] = T(0.0004);
            }
            articulus_test::expect(articulus::is_configuration_valid(model, q.data()),
                std::string(asset.name) + " SIMD asset configuration is invalid");
        }

        articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
        batch.upload_state(source);
        batch.upload_external_forces(external);

        std::vector<articulus::SE3<T>> actual_body_poses(
            static_cast<std::size_t>(body_count) * batch_size);
        std::vector<articulus::SE3<T>> actual_frame_poses(
            static_cast<std::size_t>(frame_count) * batch_size);
        articulus::simd::forward_frame_kinematics(
            model, batch, actual_body_poses.data(), actual_frame_poses.data());

        articulus::simd::forward_frame_velocities(model, batch);
        std::vector<articulus::SpatialMotion<T>> actual_body_velocities(
            static_cast<std::size_t>(body_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_world_body_velocities(
            static_cast<std::size_t>(body_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_frame_velocities(
            static_cast<std::size_t>(frame_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_world_frame_velocities(
            static_cast<std::size_t>(frame_count) * batch_size);
        batch.download_body_velocities(actual_body_velocities);
        batch.download_body_velocities(
            actual_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_velocities(actual_frame_velocities);
        batch.download_frame_velocities(
            actual_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::simd::forward_frame_accelerations(model, batch);
        std::vector<articulus::SpatialMotion<T>> actual_body_accelerations(
            static_cast<std::size_t>(body_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_world_body_accelerations(
            static_cast<std::size_t>(body_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_frame_accelerations(
            static_cast<std::size_t>(frame_count) * batch_size);
        std::vector<articulus::SpatialMotion<T>> actual_world_frame_accelerations(
            static_cast<std::size_t>(frame_count) * batch_size);
        batch.download_body_accelerations(actual_body_accelerations);
        batch.download_body_accelerations(
            actual_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_accelerations(actual_frame_accelerations);
        batch.download_frame_accelerations(
            actual_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::simd::rnea(model, batch);
        articulus::BatchState<T> rnea_output(model, batch_size);
        batch.download_tau(rnea_output);
        batch.upload_tau(source);
        articulus::simd::aba(model, batch);
        articulus::BatchState<T> aba_output(model, batch_size);
        batch.download_accelerations(aba_output);

        articulus::simd::body_jacobian(
            model, batch, target_body, articulus::ReferenceFrame::LocalWorldAligned);
        std::vector<T> actual_body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        batch.download_jacobian(actual_body_jacobian);
        articulus::simd::frame_jacobian(
            model, batch, target_frame, articulus::ReferenceFrame::Local);
        std::vector<T> actual_frame_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        batch.download_jacobian(actual_frame_jacobian);

        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> environment_external(
                static_cast<std::size_t>(body_count));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate)] = source.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate)] = source.v_at(coordinate)[environment];
                a[static_cast<std::size_t>(coordinate)] = source.a_at(coordinate)[environment];
                tau[static_cast<std::size_t>(coordinate)] = source.tau_at(coordinate)[environment];
            }
            for (int body = 0; body < body_count; ++body) {
                const auto index = [&](int component) {
                    return (static_cast<std::size_t>(body) * 6 + component) * batch_size
                        + environment;
                };
                environment_external[body]
                    = { { external[index(0)], external[index(1)], external[index(2)] },
                        { external[index(3)], external[index(4)], external[index(5)] } };
            }

            std::vector<articulus::SE3<T>> expected_body_poses(
                static_cast<std::size_t>(body_count));
            std::vector<articulus::SE3<T>> expected_frame_poses(
                static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> expected_body_velocities(
                static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> expected_world_body_velocities(
                static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> expected_frame_velocities(
                static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> expected_world_frame_velocities(
                static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> expected_body_accelerations(
                static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> expected_world_body_accelerations(
                static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations(
                static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> expected_world_frame_accelerations(
                static_cast<std::size_t>(frame_count));
            articulus::forward_frame_kinematics(model, reference_workspace, q.data(),
                expected_body_poses.data(), expected_frame_poses.data());
            articulus::forward_frame_velocities(model, reference_workspace, q.data(), v.data(),
                expected_body_velocities.data(), expected_frame_velocities.data());
            articulus::forward_frame_velocities(model, reference_workspace, q.data(), v.data(),
                expected_world_body_velocities.data(), expected_world_frame_velocities.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            articulus::forward_frame_accelerations(model, reference_workspace, q.data(), v.data(),
                a.data(), expected_body_accelerations.data(), expected_frame_accelerations.data());
            articulus::forward_frame_accelerations(model, reference_workspace, q.data(), v.data(),
                a.data(), expected_world_body_accelerations.data(),
                expected_world_frame_accelerations.data(),
                articulus::ReferenceFrame::LocalWorldAligned);

            std::vector<T> expected_tau(static_cast<std::size_t>(nv));
            std::vector<T> expected_a(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q.data(), v.data(), a.data(),
                environment_external.data(), expected_tau.data());
            articulus::aba(model, reference_workspace, q.data(), v.data(), tau.data(),
                environment_external.data(), expected_a.data());

            std::vector<T> expected_body_jacobian(static_cast<std::size_t>(6) * nv);
            std::vector<T> expected_frame_jacobian(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(model, reference_workspace, q.data(), target_body,
                expected_body_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);
            articulus::frame_jacobian(model, reference_workspace, q.data(), target_frame,
                expected_frame_jacobian.data(), articulus::ReferenceFrame::Local);

            for (int body = 0; body < body_count; ++body) {
                const std::size_t index = static_cast<std::size_t>(body) * batch_size + environment;
                expect_pose_near(actual_body_poses[index], expected_body_poses[body], tolerance,
                    std::string(asset.name) + " SIMD body FK mismatch");
                expect_motion_near(actual_body_velocities[index], expected_body_velocities[body],
                    tolerance, std::string(asset.name) + " SIMD body velocity mismatch");
                expect_motion_near(actual_world_body_velocities[index],
                    expected_world_body_velocities[body], tolerance,
                    std::string(asset.name) + " SIMD world body velocity mismatch");
                expect_motion_near(actual_body_accelerations[index],
                    expected_body_accelerations[body], tolerance,
                    std::string(asset.name) + " SIMD body acceleration mismatch");
                expect_motion_near(actual_world_body_accelerations[index],
                    expected_world_body_accelerations[body], tolerance,
                    std::string(asset.name) + " SIMD world body acceleration mismatch");
            }
            for (int frame = 0; frame < frame_count; ++frame) {
                const std::size_t index
                    = static_cast<std::size_t>(frame) * batch_size + environment;
                expect_pose_near(actual_frame_poses[index], expected_frame_poses[frame], tolerance,
                    std::string(asset.name) + " SIMD frame FK mismatch");
                expect_motion_near(actual_frame_velocities[index], expected_frame_velocities[frame],
                    tolerance, std::string(asset.name) + " SIMD frame velocity mismatch");
                expect_motion_near(actual_world_frame_velocities[index],
                    expected_world_frame_velocities[frame], tolerance,
                    std::string(asset.name) + " SIMD world frame velocity mismatch");
                expect_motion_near(actual_frame_accelerations[index],
                    expected_frame_accelerations[frame], tolerance,
                    std::string(asset.name) + " SIMD frame acceleration mismatch");
                expect_motion_near(actual_world_frame_accelerations[index],
                    expected_world_frame_accelerations[frame], tolerance,
                    std::string(asset.name) + " SIMD world frame acceleration mismatch");
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(rnea_output.tau_at(coordinate)[environment], expected_tau[coordinate],
                    tolerance, std::string(asset.name) + " SIMD RNEA mismatch");
                expect_near(aba_output.a_at(coordinate)[environment], expected_a[coordinate],
                    tolerance, std::string(asset.name) + " SIMD ABA mismatch");
            }
            for (int column = 0; column < nv; ++column) {
                for (int row = 0; row < 6; ++row) {
                    const std::size_t index
                        = (static_cast<std::size_t>(6 * column + row) * batch_size) + environment;
                    expect_near(actual_body_jacobian[index],
                        expected_body_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance,
                        std::string(asset.name) + " SIMD body Jacobian mismatch");
                    expect_near(actual_frame_jacobian[index],
                        expected_frame_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance,
                        std::string(asset.name) + " SIMD frame Jacobian mismatch");
                }
            }
        }
    }

    TestCases cases()
    {
        TestCases result;
        for (const auto& asset : robot_assets::representative_assets) {
            const std::string name(asset.name);
            result.push_back({ "asset<float, native>[" + name + "]",
                [asset] { test_asset<float, articulus::simd::native_width_v<float>>(asset); } });
            result.push_back({ "asset<double, native>[" + name + "]",
                [asset] { test_asset<double, articulus::simd::native_width_v<double>>(asset); } });
        }
        return result;
    }

} // namespace articulus_test::simd_assets
