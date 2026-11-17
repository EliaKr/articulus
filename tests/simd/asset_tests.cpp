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

    // A repository robot with an extra tip frame, a batch of Width + 3 states (the asset's
    // representative configuration, then random ones) with small external forces on every body,
    // uploaded to a SIMD batch.
    template <class T, int Width> struct AssetBatch
    {
        static constexpr T tolerance = std::is_same_v<T, float> ? T(3e-3) : T(3e-10);
        static constexpr T jacobian_tolerance = std::is_same_v<T, float> ? T(5e-3) : T(5e-10);

        std::string name;
        articulus::Model<T> model;
        int target_body;
        int target_frame;
        int batch_size;
        articulus::BatchState<T> source;
        std::vector<T> external;
        articulus::simd::Batch<T, Width> batch;

        explicit AssetBatch(const robot_assets::Asset& asset) :
            name(asset.name),
            model(robot_assets::load<T>(asset)),
            target_body(model.num_bodies() - 1),
            target_frame(model.add_frame("articulus_test_tip", target_body,
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.18))),
                    { T(0.04), T(-0.03), T(0.06) } })),
            batch_size(Width + 3),
            source(model, batch_size),
            external(static_cast<std::size_t>(model.num_bodies()) * 6 * batch_size),
            batch(model, batch_size, 2)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int body_count = model.num_bodies();
            std::mt19937_64 generator(asset.name == "go2" ? 0x6f2a4c91ULL : 0x2a7d1193ULL);
            for (int environment = 0; environment < batch_size; ++environment) {
                const std::vector<T> q = environment == 0
                    ? robot_assets::representative_configuration(asset, model)
                    : robot_assets::random_configuration(model, generator);
                for (int coordinate = 0; coordinate < nq; ++coordinate) {
                    source.q_of(environment)[coordinate] = q[static_cast<std::size_t>(coordinate)];
                }
                const T scale = T(environment + 1) / T(batch_size + 1);
                for (int coordinate = 0; coordinate < nv; ++coordinate) {
                    source.v_of(environment)[coordinate]
                        = T(0.025) * std::sin(T(coordinate + 1) * T(0.31) + scale);
                    source.a_of(environment)[coordinate]
                        = T(0.018) * std::cos(T(coordinate + 1) * T(0.27) - scale);
                    source.tau_of(environment)[coordinate]
                        = T(0.06) * std::sin(T(coordinate + 1) * T(0.19) + scale);
                }
                for (int body = 0; body < body_count; ++body) {
                    const auto index = [&](int component) {
                        return (static_cast<std::size_t>(environment) * body_count + body) * 6
                            + component;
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
            batch.upload_state(source);
            batch.upload_external_forces(external);
        }

        // One lane's inputs, for the scalar reference.
        void lane(int environment, std::vector<T>& q, std::vector<T>& v, std::vector<T>& a,
            std::vector<T>& tau, std::vector<articulus::SpatialForce<T>>& forces) const
        {
            q.resize(static_cast<std::size_t>(model.nq()));
            v.resize(static_cast<std::size_t>(model.nv()));
            a.resize(v.size());
            tau.resize(v.size());
            forces.resize(static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[static_cast<std::size_t>(coordinate)] = source.q_of(environment)[coordinate];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(coordinate)] = source.v_of(environment)[coordinate];
                a[static_cast<std::size_t>(coordinate)] = source.a_of(environment)[coordinate];
                tau[static_cast<std::size_t>(coordinate)] = source.tau_of(environment)[coordinate];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                const auto index = [&](int component) {
                    return (static_cast<std::size_t>(environment) * model.num_bodies() + body) * 6
                        + component;
                };
                forces[body] = { { external[index(0)], external[index(1)], external[index(2)] },
                    { external[index(3)], external[index(4)], external[index(5)] } };
            }
        }
    };

    // Body and frame poses, and velocities and accelerations in Local and LocalWorldAligned.
    template <class T, int Width> void test_asset_kinematics(const robot_assets::Asset& asset)
    {
        AssetBatch<T, Width> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        const int batch_size = fixture.batch_size;
        const T tolerance = AssetBatch<T, Width>::tolerance;
        const std::size_t bodies = static_cast<std::size_t>(body_count) * batch_size;
        const std::size_t frames = static_cast<std::size_t>(frame_count) * batch_size;

        std::vector<articulus::SE3<T>> actual_body_poses(bodies);
        std::vector<articulus::SE3<T>> actual_frame_poses(frames);
        articulus::simd::forward_frame_kinematics(
            model, batch, actual_body_poses.data(), actual_frame_poses.data());

        articulus::simd::forward_frame_velocities(model, batch);
        std::vector<articulus::SpatialMotion<T>> actual_body_velocities(bodies);
        std::vector<articulus::SpatialMotion<T>> actual_world_body_velocities(bodies);
        std::vector<articulus::SpatialMotion<T>> actual_frame_velocities(frames);
        std::vector<articulus::SpatialMotion<T>> actual_world_frame_velocities(frames);
        batch.download_body_velocities(actual_body_velocities);
        batch.download_body_velocities(
            actual_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_velocities(actual_frame_velocities);
        batch.download_frame_velocities(
            actual_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::simd::forward_frame_accelerations(model, batch);
        std::vector<articulus::SpatialMotion<T>> actual_body_accelerations(bodies);
        std::vector<articulus::SpatialMotion<T>> actual_world_body_accelerations(bodies);
        std::vector<articulus::SpatialMotion<T>> actual_frame_accelerations(frames);
        std::vector<articulus::SpatialMotion<T>> actual_world_frame_accelerations(frames);
        batch.download_body_accelerations(actual_body_accelerations);
        batch.download_body_accelerations(
            actual_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_accelerations(actual_frame_accelerations);
        batch.download_frame_accelerations(
            actual_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q, v, a, tau;
            std::vector<articulus::SpatialForce<T>> forces;
            fixture.lane(environment, q, v, a, tau, forces);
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

            for (int body = 0; body < body_count; ++body) {
                const std::size_t index = static_cast<std::size_t>(environment) * body_count + body;
                expect_pose_near(actual_body_poses[index], expected_body_poses[body], tolerance,
                    fixture.name + " SIMD body FK mismatch");
                expect_motion_near(actual_body_velocities[index], expected_body_velocities[body],
                    tolerance, fixture.name + " SIMD body velocity mismatch");
                expect_motion_near(actual_world_body_velocities[index],
                    expected_world_body_velocities[body], tolerance,
                    fixture.name + " SIMD world body velocity mismatch");
                expect_motion_near(actual_body_accelerations[index],
                    expected_body_accelerations[body], tolerance,
                    fixture.name + " SIMD body acceleration mismatch");
                expect_motion_near(actual_world_body_accelerations[index],
                    expected_world_body_accelerations[body], tolerance,
                    fixture.name + " SIMD world body acceleration mismatch");
            }
            for (int frame = 0; frame < frame_count; ++frame) {
                const std::size_t index
                    = static_cast<std::size_t>(environment) * frame_count + frame;
                expect_pose_near(actual_frame_poses[index], expected_frame_poses[frame], tolerance,
                    fixture.name + " SIMD frame FK mismatch");
                expect_motion_near(actual_frame_velocities[index], expected_frame_velocities[frame],
                    tolerance, fixture.name + " SIMD frame velocity mismatch");
                expect_motion_near(actual_world_frame_velocities[index],
                    expected_world_frame_velocities[frame], tolerance,
                    fixture.name + " SIMD world frame velocity mismatch");
                expect_motion_near(actual_frame_accelerations[index],
                    expected_frame_accelerations[frame], tolerance,
                    fixture.name + " SIMD frame acceleration mismatch");
                expect_motion_near(actual_world_frame_accelerations[index],
                    expected_world_frame_accelerations[frame], tolerance,
                    fixture.name + " SIMD world frame acceleration mismatch");
            }
        }
    }

    // RNEA and ABA with the external forces applied.
    template <class T, int Width> void test_asset_dynamics(const robot_assets::Asset& asset)
    {
        AssetBatch<T, Width> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int nv = model.nv();
        const int batch_size = fixture.batch_size;
        const T tolerance = AssetBatch<T, Width>::tolerance;
        articulus::simd::rnea(model, batch);
        articulus::BatchState<T> rnea_output(model, batch_size);
        batch.download_tau(rnea_output);
        batch.upload_tau(fixture.source);
        articulus::simd::aba(model, batch);
        articulus::BatchState<T> aba_output(model, batch_size);
        batch.download_accelerations(aba_output);

        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q, v, a, tau;
            std::vector<articulus::SpatialForce<T>> forces;
            fixture.lane(environment, q, v, a, tau, forces);
            std::vector<T> expected_tau(static_cast<std::size_t>(nv));
            std::vector<T> expected_a(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q.data(), v.data(), a.data(), forces.data(),
                expected_tau.data());
            articulus::aba(model, reference_workspace, q.data(), v.data(), tau.data(),
                forces.data(), expected_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(rnea_output.tau_of(environment)[coordinate], expected_tau[coordinate],
                    tolerance, fixture.name + " SIMD RNEA mismatch");
                expect_near(aba_output.a_of(environment)[coordinate], expected_a[coordinate],
                    tolerance, fixture.name + " SIMD ABA mismatch");
            }
        }
    }

    // The LocalWorldAligned Jacobian of the last body and the Local Jacobian of the tip frame.
    template <class T, int Width> void test_asset_jacobians(const robot_assets::Asset& asset)
    {
        AssetBatch<T, Width> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int nv = model.nv();
        const int batch_size = fixture.batch_size;
        const T jacobian_tolerance = AssetBatch<T, Width>::jacobian_tolerance;
        articulus::simd::body_jacobian(
            model, batch, fixture.target_body, articulus::ReferenceFrame::LocalWorldAligned);
        std::vector<T> actual_body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        batch.download_jacobian(actual_body_jacobian);
        articulus::simd::frame_jacobian(
            model, batch, fixture.target_frame, articulus::ReferenceFrame::Local);
        std::vector<T> actual_frame_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        batch.download_jacobian(actual_frame_jacobian);

        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q, v, a, tau;
            std::vector<articulus::SpatialForce<T>> forces;
            fixture.lane(environment, q, v, a, tau, forces);
            std::vector<T> expected_body_jacobian(static_cast<std::size_t>(6) * nv);
            std::vector<T> expected_frame_jacobian(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(model, reference_workspace, q.data(), fixture.target_body,
                expected_body_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);
            articulus::frame_jacobian(model, reference_workspace, q.data(), fixture.target_frame,
                expected_frame_jacobian.data(), articulus::ReferenceFrame::Local);
            for (int column = 0; column < nv; ++column) {
                for (int row = 0; row < 6; ++row) {
                    const std::size_t index
                        = static_cast<std::size_t>(environment) * 6 * nv + 6 * column + row;
                    expect_near(actual_body_jacobian[index],
                        expected_body_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance, fixture.name + " SIMD body Jacobian mismatch");
                    expect_near(actual_frame_jacobian[index],
                        expected_frame_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance, fixture.name + " SIMD frame Jacobian mismatch");
                }
            }
        }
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
