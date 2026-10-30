#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/robot_assets.hpp"
#include "../support/test_runner.hpp"

namespace
{

    // A repository robot with an extra tip frame (so both assets exercise the frame APIs even when
    // fixed-link merging leaves no URDF-generated frame in the model), a batch of 5 states (the
    // asset's representative configuration, then random ones) with small external forces on every
    // body, uploaded to a CUDA batch.
    template <class T> struct AssetBatch
    {
        static constexpr int batch_size = 5;
        static constexpr T pose_tolerance = std::is_same_v<T, float> ? T(2e-3) : T(3e-10);
        static constexpr T motion_tolerance = std::is_same_v<T, float> ? T(4e-3) : T(4e-10);
        static constexpr T dynamics_tolerance = std::is_same_v<T, float> ? T(8e-3) : T(8e-10);
        static constexpr T jacobian_tolerance = std::is_same_v<T, float> ? T(5e-3) : T(5e-10);

        std::string name;
        articulus::Model<T> model;
        int target_body;
        int target_frame;
        articulus::BatchState<T> source;
        std::vector<T> external;
        articulus::cuda::DeviceModel<T> device_model;
        articulus::cuda::Batch<T> batch;

        explicit AssetBatch(const articulus_test::robot_assets::Asset& asset) :
            name(asset.name),
            model(articulus_test::robot_assets::load<T>(asset)),
            target_body(model.num_bodies() - 1),
            target_frame(model.add_frame("articulus_test_tip", target_body,
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.18))),
                    { T(0.04), T(-0.03), T(0.06) } })),
            source(model, batch_size),
            external(static_cast<std::size_t>(6) * model.num_bodies() * batch_size),
            device_model(model),
            batch(device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config())
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int body_count = model.num_bodies();
            std::mt19937_64 generator(asset.name == "go2" ? 0x61f2a9c3ULL : 0xa13d7e29ULL);
            for (int environment = 0; environment < batch_size; ++environment) {
                const std::vector<T> q = environment == 0
                    ? articulus_test::robot_assets::representative_configuration(asset, model)
                    : articulus_test::robot_assets::random_configuration(model, generator);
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
                    articulus_test::set_batched_external_force(external, body, batch_size,
                        environment,
                        { { T(0.0008) * scale * T(body + 1), T(-0.0005) * scale,
                              T(0.0003) * T(body + 1) },
                            { T(-0.001) * scale, T(0.0007) * T(body + 1), T(0.0004) } });
                }
                articulus_test::expect(articulus::is_configuration_valid(model, q.data()),
                    std::string(asset.name) + " CUDA asset configuration is invalid");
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
                q[static_cast<std::size_t>(coordinate)] = source.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[static_cast<std::size_t>(coordinate)] = source.v_at(coordinate)[environment];
                a[static_cast<std::size_t>(coordinate)] = source.a_at(coordinate)[environment];
                tau[static_cast<std::size_t>(coordinate)] = source.tau_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                forces[body] = articulus_test::get_batched_external_force(
                    external, body, batch_size, environment);
            }
        }
    };

    // Body and frame poses, and velocities and accelerations in Local and LocalWorldAligned.
    template <class T> void test_asset_kinematics(const articulus_test::robot_assets::Asset& asset)
    {
        AssetBatch<T> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        constexpr int batch_size = AssetBatch<T>::batch_size;
        const T pose_tolerance = AssetBatch<T>::pose_tolerance;
        const T motion_tolerance = AssetBatch<T>::motion_tolerance;
        const std::size_t bodies = static_cast<std::size_t>(body_count) * batch_size;
        const std::size_t frames = static_cast<std::size_t>(frame_count) * batch_size;

        std::vector<articulus::SE3<T>> actual_body_poses(bodies);
        std::vector<articulus::SE3<T>> actual_frame_poses(frames);
        articulus::cuda::forward_frame_kinematics(fixture.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset FK synchronization");
        batch.download_body_poses(actual_body_poses);
        batch.download_frame_poses(actual_frame_poses);

        articulus::cuda::forward_frame_velocities(fixture.device_model, batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset velocity synchronization");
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

        articulus::cuda::forward_frame_accelerations(fixture.device_model, batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset acceleration synchronization");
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
                const std::size_t index = static_cast<std::size_t>(body) * batch_size + environment;
                articulus_test::expect_pose_near(actual_body_poses[index],
                    expected_body_poses[body], pose_tolerance,
                    fixture.name + " CUDA body FK mismatch");
                articulus_test::expect_motion_near(actual_body_velocities[index],
                    expected_body_velocities[body], motion_tolerance,
                    fixture.name + " CUDA body velocity mismatch");
                articulus_test::expect_motion_near(actual_world_body_velocities[index],
                    expected_world_body_velocities[body], motion_tolerance,
                    fixture.name + " CUDA world body velocity mismatch");
                articulus_test::expect_motion_near(actual_body_accelerations[index],
                    expected_body_accelerations[body], motion_tolerance,
                    fixture.name + " CUDA body acceleration mismatch");
                articulus_test::expect_motion_near(actual_world_body_accelerations[index],
                    expected_world_body_accelerations[body], motion_tolerance,
                    fixture.name + " CUDA world body acceleration mismatch");
            }
            for (int frame = 0; frame < frame_count; ++frame) {
                const std::size_t index
                    = static_cast<std::size_t>(frame) * batch_size + environment;
                articulus_test::expect_pose_near(actual_frame_poses[index],
                    expected_frame_poses[frame], pose_tolerance,
                    fixture.name + " CUDA frame FK mismatch");
                articulus_test::expect_motion_near(actual_frame_velocities[index],
                    expected_frame_velocities[frame], motion_tolerance,
                    fixture.name + " CUDA frame velocity mismatch");
                articulus_test::expect_motion_near(actual_world_frame_velocities[index],
                    expected_world_frame_velocities[frame], motion_tolerance,
                    fixture.name + " CUDA world frame velocity mismatch");
                articulus_test::expect_motion_near(actual_frame_accelerations[index],
                    expected_frame_accelerations[frame], motion_tolerance,
                    fixture.name + " CUDA frame acceleration mismatch");
                articulus_test::expect_motion_near(actual_world_frame_accelerations[index],
                    expected_world_frame_accelerations[frame], motion_tolerance,
                    fixture.name + " CUDA world frame acceleration mismatch");
            }
        }
    }

    // RNEA and ABA with the external forces applied.
    template <class T> void test_asset_dynamics(const articulus_test::robot_assets::Asset& asset)
    {
        AssetBatch<T> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int nv = model.nv();
        constexpr int batch_size = AssetBatch<T>::batch_size;
        const T tolerance = AssetBatch<T>::dynamics_tolerance;
        const std::vector<T> input_tau = fixture.source.tau;
        articulus::cuda::rnea(fixture.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset RNEA synchronization");
        articulus::BatchState<T> rnea_output(model, batch_size);
        batch.download_tau(rnea_output);
        batch.upload_tau(fixture.source);
        articulus::cuda::aba(fixture.device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA asset ABA synchronization");
        articulus::BatchState<T> aba_output(model, batch_size);
        batch.download_accelerations(aba_output);

        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q, v, a, tau;
            std::vector<articulus::SpatialForce<T>> forces;
            fixture.lane(environment, q, v, a, tau, forces);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                tau[static_cast<std::size_t>(coordinate)]
                    = input_tau[static_cast<std::size_t>(coordinate) * batch_size + environment];
            }
            std::vector<T> expected_tau(static_cast<std::size_t>(nv));
            std::vector<T> expected_a(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q.data(), v.data(), a.data(), forces.data(),
                expected_tau.data());
            articulus::aba(model, reference_workspace, q.data(), v.data(), tau.data(),
                forces.data(), expected_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                articulus_test::expect_near(rnea_output.tau_at(coordinate)[environment],
                    expected_tau[coordinate], tolerance, fixture.name + " CUDA RNEA mismatch");
                articulus_test::expect_near(aba_output.a_at(coordinate)[environment],
                    expected_a[coordinate], tolerance, fixture.name + " CUDA ABA mismatch");
            }
        }
    }

    // The LocalWorldAligned Jacobian of the last body and the Local Jacobian of the tip frame.
    template <class T> void test_asset_jacobians(const articulus_test::robot_assets::Asset& asset)
    {
        AssetBatch<T> fixture(asset);
        const auto& model = fixture.model;
        auto& batch = fixture.batch;
        const int nv = model.nv();
        constexpr int batch_size = AssetBatch<T>::batch_size;
        const T jacobian_tolerance = AssetBatch<T>::jacobian_tolerance;
        articulus::cuda::body_jacobian(fixture.device_model, batch, fixture.target_body,
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset body Jacobian synchronization");
        std::vector<T> actual_body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        batch.download_jacobian(actual_body_jacobian);
        articulus::cuda::frame_jacobian(
            fixture.device_model, batch, fixture.target_frame, articulus::ReferenceFrame::Local);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA asset frame Jacobian synchronization");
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
                        = (static_cast<std::size_t>(6 * column + row) * batch_size) + environment;
                    articulus_test::expect_near(actual_body_jacobian[index],
                        expected_body_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance, fixture.name + " CUDA body Jacobian mismatch");
                    articulus_test::expect_near(actual_frame_jacobian[index],
                        expected_frame_jacobian[static_cast<std::size_t>(6 * column + row)],
                        jacobian_tolerance, fixture.name + " CUDA frame Jacobian mismatch");
                }
            }
        }
    }

} // namespace

articulus_test::TestCases cuda_asset_cases()
{
    articulus_test::TestCases cases;
    for (const auto& asset : articulus_test::robot_assets::representative_assets) {
        const std::string name = "[" + std::string(asset.name) + "]";
        cases.push_back(
            { "kinematics<float>" + name, [asset] { test_asset_kinematics<float>(asset); } });
        cases.push_back(
            { "kinematics<double>" + name, [asset] { test_asset_kinematics<double>(asset); } });
        cases.push_back(
            { "dynamics<float>" + name, [asset] { test_asset_dynamics<float>(asset); } });
        cases.push_back(
            { "dynamics<double>" + name, [asset] { test_asset_dynamics<double>(asset); } });
        cases.push_back(
            { "jacobians<float>" + name, [asset] { test_asset_jacobians<float>(asset); } });
        cases.push_back(
            { "jacobians<double>" + name, [asset] { test_asset_jacobians<double>(asset); } });
    }
    return cases;
}
