#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/cuda.hpp>

#include <cmath>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_ball_free_chain.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/principal_axis_model.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect;
using articulus_test::expect_motion_near;
using articulus_test::expect_near;
using articulus_test::expect_pose_near;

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
                aligned_state.q_of(robot)[coordinate] = value;
                general_state.q_of(robot)[coordinate] = value;
            }
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const T v = static_cast<T>(1.5 * unit(generator));
                const T a = static_cast<T>(1.5 * unit(generator));
                const T tau = static_cast<T>(1.5 * unit(generator));
                aligned_state.v_of(robot)[coordinate] = v;
                general_state.v_of(robot)[coordinate] = v;
                aligned_state.a_of(robot)[coordinate] = a;
                general_state.a_of(robot)[coordinate] = a;
                aligned_state.tau_of(robot)[coordinate] = tau;
                general_state.tau_of(robot)[coordinate] = tau;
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
                    = 1.0 + std::abs(static_cast<double>(tau_g.tau_of(robot)[coordinate]));
                articulus_test::expect_near(tau_a.tau_of(robot)[coordinate],
                    tau_g.tau_of(robot)[coordinate], tolerance * tau_scale,
                    "CUDA axis-aligned RNEA matches the general path");
                const double acc_scale
                    = 1.0 + std::abs(static_cast<double>(acc_g.a_of(robot)[coordinate]));
                articulus_test::expect_near(acc_a.a_of(robot)[coordinate],
                    acc_g.a_of(robot)[coordinate], tolerance * acc_scale,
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

// Every test below runs on the shared ball/free chain fixture and compares the device results with
// the scalar CPU implementation robot by robot.
template <class T> using Chain = articulus_test::CudaBallFreeChain<T>;

template <class T> void test_cuda_state_roundtrip()
{
    Chain<T> chain;
    articulus::BatchState<T> roundtrip_state(chain.model, Chain<T>::batch_size);
    chain.batch.download_state(roundtrip_state);
    for (std::size_t index = 0; index < chain.state.q.size(); ++index) {
        expect_near(roundtrip_state.q[index], chain.state.q[index], T(0), "CUDA state q roundtrip");
    }
    for (std::size_t index = 0; index < chain.state.v.size(); ++index) {
        expect_near(roundtrip_state.v[index], chain.state.v[index], T(0), "CUDA state v roundtrip");
    }
    for (std::size_t index = 0; index < chain.state.a.size(); ++index) {
        expect_near(roundtrip_state.a[index], chain.state.a[index], T(0), "CUDA state a roundtrip");
    }
}

// Combined body/frame FK against the split path (FK, then frame update) and the CPU.
template <class T> void test_cuda_forward_kinematics()
{
    Chain<T> chain;
    const auto& model = chain.model;
    constexpr int batch_size = Chain<T>::batch_size;
    articulus::cuda::forward_frame_kinematics(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame FK");
    std::vector<articulus::SE3<T>> device_frame_poses(
        static_cast<std::size_t>(model.num_frames()) * batch_size);
    chain.batch.download_frame_poses(device_frame_poses);
    std::vector<articulus::SE3<T>> device_body_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    chain.batch.download_body_poses(device_body_poses);

    std::vector<articulus::SE3<T>> split_body_poses(device_body_poses.size());
    std::vector<articulus::SE3<T>> split_frame_poses(device_frame_poses.size());
    articulus::cuda::forward_kinematics(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA split FK");
    chain.batch.download_body_poses(split_body_poses);
    articulus::cuda::update_frames(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame update");
    chain.batch.download_frame_poses(split_frame_poses);
    for (std::size_t index = 0; index < device_body_poses.size(); ++index) {
        expect_pose_near(split_body_poses[index], device_body_poses[index],
            Chain<T>::split_tolerance, "CUDA split and combined body poses differ");
    }
    for (std::size_t index = 0; index < device_frame_poses.size(); ++index) {
        expect_pose_near(split_frame_poses[index], device_frame_poses[index],
            Chain<T>::split_tolerance, "CUDA split and combined frame poses differ");
    }

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        articulus::forward_kinematics(model, host_workspace, q);
        articulus::update_frames(model, host_workspace);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_pose_near(device_body_poses[chain.body_index(body, env)],
                host_workspace.pose[body], Chain<T>::pose_tolerance,
                "CUDA body pose differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_pose_near(device_frame_poses[chain.frame_index(frame, env)],
                host_workspace.frame_pose[frame], Chain<T>::pose_tolerance,
                "CUDA frame pose differs from CPU");
        }
    }
}

// Body and frame velocities in Local and LocalWorldAligned: combined against split (velocities,
// then frame update), a single target frame against all frames, and all of them against the CPU.
template <class T> void test_cuda_velocities()
{
    Chain<T> chain;
    const auto& model = chain.model;
    const int tool = chain.tool;
    constexpr int batch_size = Chain<T>::batch_size;
    constexpr T split_tolerance = Chain<T>::split_tolerance;
    constexpr T motion_tolerance = Chain<T>::motion_tolerance;
    const std::size_t body_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
    const std::size_t frame_count = static_cast<std::size_t>(model.num_frames()) * batch_size;

    articulus::cuda::forward_frame_velocities(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame velocities");
    std::vector<articulus::SpatialMotion<T>> device_body_velocities(body_count);
    std::vector<articulus::SpatialMotion<T>> device_world_body_velocities(body_count);
    std::vector<articulus::SpatialMotion<T>> device_frame_velocities(frame_count);
    std::vector<articulus::SpatialMotion<T>> device_world_frame_velocities(frame_count);
    chain.batch.download_body_velocities(device_body_velocities);
    chain.batch.download_body_velocities(
        device_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    chain.batch.download_frame_velocities(device_frame_velocities);
    chain.batch.download_frame_velocities(
        device_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);

    std::vector<articulus::SpatialMotion<T>> split_body_velocities(body_count);
    std::vector<articulus::SpatialMotion<T>> split_world_body_velocities(body_count);
    std::vector<articulus::SpatialMotion<T>> split_frame_velocities(frame_count);
    std::vector<articulus::SpatialMotion<T>> split_world_frame_velocities(frame_count);
    articulus::cuda::forward_velocities(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA split velocities");
    chain.batch.download_body_velocities(split_body_velocities);
    chain.batch.download_body_velocities(
        split_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    articulus::cuda::update_frame_velocities(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame velocity update");
    chain.batch.download_frame_velocities(split_frame_velocities);
    chain.batch.download_frame_velocities(
        split_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);
    for (std::size_t index = 0; index < body_count; ++index) {
        expect_motion_near(split_body_velocities[index], device_body_velocities[index],
            split_tolerance, "CUDA split and combined body velocities differ");
        expect_motion_near(split_world_body_velocities[index], device_world_body_velocities[index],
            split_tolerance, "CUDA split and combined world body velocities differ");
    }
    for (std::size_t index = 0; index < frame_count; ++index) {
        expect_motion_near(split_frame_velocities[index], device_frame_velocities[index],
            split_tolerance, "CUDA split and combined frame velocities differ");
        expect_motion_near(split_world_frame_velocities[index],
            device_world_frame_velocities[index], split_tolerance,
            "CUDA split and combined world frame velocities differ");
    }

    std::vector<articulus::SpatialMotion<T>> target_frame_velocity(batch_size);
    std::vector<articulus::SpatialMotion<T>> target_world_frame_velocity(batch_size);
    articulus::cuda::frame_velocity(chain.device_model, chain.batch, tool);
    articulus_test::synchronize_device("CUDA target frame velocity");
    chain.batch.download_frame_velocity(tool, target_frame_velocity);
    articulus::cuda::frame_velocity(
        chain.device_model, chain.batch, tool, articulus::ReferenceFrame::LocalWorldAligned);
    articulus_test::synchronize_device("CUDA target world frame velocity");
    chain.batch.download_frame_velocity(
        tool, target_world_frame_velocity, articulus::ReferenceFrame::LocalWorldAligned);
    for (int env = 0; env < batch_size; ++env) {
        const std::size_t frame_index = chain.frame_index(tool, env);
        expect_motion_near(target_frame_velocity[env], device_frame_velocities[frame_index],
            split_tolerance, "CUDA target frame velocity differs from all-frame result");
        expect_motion_near(target_world_frame_velocity[env],
            device_world_frame_velocities[frame_index], split_tolerance,
            "CUDA target world frame velocity differs from all-frame result");
    }

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_world_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> expected_world_frame_velocities(
            model.num_frames());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_body_velocities.data(), expected_frame_velocities.data());
        articulus::forward_frame_velocities(model, host_workspace, q, v,
            expected_world_body_velocities.data(), expected_world_frame_velocities.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const std::size_t body_index = chain.body_index(body, env);
            expect_motion_near(device_body_velocities[body_index], expected_body_velocities[body],
                motion_tolerance, "CUDA body velocity differs from CPU");
            expect_motion_near(device_world_body_velocities[body_index],
                expected_world_body_velocities[body], motion_tolerance,
                "CUDA world body velocity differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            const std::size_t frame_index = chain.frame_index(frame, env);
            expect_motion_near(device_frame_velocities[frame_index],
                expected_frame_velocities[frame], motion_tolerance,
                "CUDA frame velocity differs from CPU");
            expect_motion_near(device_world_frame_velocities[frame_index],
                expected_world_frame_velocities[frame], motion_tolerance,
                "CUDA world frame velocity differs from CPU");
            if (frame == tool) {
                expect_motion_near(target_frame_velocity[env], expected_frame_velocities[frame],
                    motion_tolerance, "CUDA target frame velocity differs from CPU");
                expect_motion_near(target_world_frame_velocity[env],
                    expected_world_frame_velocities[frame], motion_tolerance,
                    "CUDA target world frame velocity differs from CPU");
            }
        }
    }
}

// The acceleration counterpart of test_cuda_velocities.
template <class T> void test_cuda_accelerations()
{
    Chain<T> chain;
    const auto& model = chain.model;
    const int tool = chain.tool;
    constexpr int batch_size = Chain<T>::batch_size;
    constexpr T split_tolerance = Chain<T>::split_tolerance;
    constexpr T motion_tolerance = Chain<T>::motion_tolerance;
    const std::size_t body_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
    const std::size_t frame_count = static_cast<std::size_t>(model.num_frames()) * batch_size;

    articulus::cuda::forward_frame_accelerations(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame accelerations");
    std::vector<articulus::SpatialMotion<T>> device_body_accelerations(body_count);
    std::vector<articulus::SpatialMotion<T>> device_world_body_accelerations(body_count);
    std::vector<articulus::SpatialMotion<T>> device_frame_accelerations(frame_count);
    std::vector<articulus::SpatialMotion<T>> device_world_frame_accelerations(frame_count);
    chain.batch.download_body_accelerations(device_body_accelerations);
    chain.batch.download_body_accelerations(
        device_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    chain.batch.download_frame_accelerations(device_frame_accelerations);
    chain.batch.download_frame_accelerations(
        device_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);

    std::vector<articulus::SpatialMotion<T>> split_body_accelerations(body_count);
    std::vector<articulus::SpatialMotion<T>> split_world_body_accelerations(body_count);
    std::vector<articulus::SpatialMotion<T>> split_frame_accelerations(frame_count);
    std::vector<articulus::SpatialMotion<T>> split_world_frame_accelerations(frame_count);
    articulus::cuda::forward_accelerations(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA split accelerations");
    chain.batch.download_body_accelerations(split_body_accelerations);
    chain.batch.download_body_accelerations(
        split_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    articulus::cuda::update_frame_accelerations(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA frame acceleration update");
    chain.batch.download_frame_accelerations(split_frame_accelerations);
    chain.batch.download_frame_accelerations(
        split_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
    for (std::size_t index = 0; index < body_count; ++index) {
        expect_motion_near(split_body_accelerations[index], device_body_accelerations[index],
            split_tolerance, "CUDA split and combined body accelerations differ");
        expect_motion_near(split_world_body_accelerations[index],
            device_world_body_accelerations[index], split_tolerance,
            "CUDA split and combined world body accelerations differ");
    }
    for (std::size_t index = 0; index < frame_count; ++index) {
        expect_motion_near(split_frame_accelerations[index], device_frame_accelerations[index],
            split_tolerance, "CUDA split and combined frame accelerations differ");
        expect_motion_near(split_world_frame_accelerations[index],
            device_world_frame_accelerations[index], split_tolerance,
            "CUDA split and combined world frame accelerations differ");
    }

    std::vector<articulus::SpatialMotion<T>> target_frame_acceleration(batch_size);
    std::vector<articulus::SpatialMotion<T>> target_world_frame_acceleration(batch_size);
    articulus::cuda::frame_acceleration(chain.device_model, chain.batch, tool);
    articulus_test::synchronize_device("CUDA target frame acceleration");
    chain.batch.download_frame_acceleration(tool, target_frame_acceleration);
    articulus::cuda::frame_acceleration(
        chain.device_model, chain.batch, tool, articulus::ReferenceFrame::LocalWorldAligned);
    articulus_test::synchronize_device("CUDA target world frame acceleration");
    chain.batch.download_frame_acceleration(
        tool, target_world_frame_acceleration, articulus::ReferenceFrame::LocalWorldAligned);
    for (int env = 0; env < batch_size; ++env) {
        const std::size_t frame_index = chain.frame_index(tool, env);
        expect_motion_near(target_frame_acceleration[env], device_frame_accelerations[frame_index],
            split_tolerance, "CUDA target frame acceleration differs from all-frame result");
        expect_motion_near(target_world_frame_acceleration[env],
            device_world_frame_accelerations[frame_index], split_tolerance,
            "CUDA target world frame acceleration differs from all-frame result");
    }

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_world_body_accelerations(
            model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> expected_world_frame_accelerations(
            model.num_frames());
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_body_accelerations.data(), expected_frame_accelerations.data());
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a,
            expected_world_body_accelerations.data(), expected_world_frame_accelerations.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const std::size_t body_index = chain.body_index(body, env);
            expect_motion_near(device_body_accelerations[body_index],
                expected_body_accelerations[body], motion_tolerance,
                "CUDA body acceleration differs from CPU");
            expect_motion_near(device_world_body_accelerations[body_index],
                expected_world_body_accelerations[body], motion_tolerance,
                "CUDA world body acceleration differs from CPU");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            const std::size_t frame_index = chain.frame_index(frame, env);
            expect_motion_near(device_frame_accelerations[frame_index],
                expected_frame_accelerations[frame], motion_tolerance,
                "CUDA frame acceleration differs from CPU");
            expect_motion_near(device_world_frame_accelerations[frame_index],
                expected_world_frame_accelerations[frame], motion_tolerance,
                "CUDA world frame acceleration differs from CPU");
            if (frame == tool) {
                expect_motion_near(target_frame_acceleration[env],
                    expected_frame_accelerations[frame], motion_tolerance,
                    "CUDA target frame acceleration differs from CPU");
                expect_motion_near(target_world_frame_acceleration[env],
                    expected_world_frame_accelerations[frame], motion_tolerance,
                    "CUDA target world frame acceleration differs from CPU");
            }
        }
    }
}

// True World (world axes, world origin) body/frame velocities, accelerations and the frame
// Jacobian against the CPU. Runs with an explicit launch configuration; the other cases use the
// automatic one.
template <class T> void test_cuda_world_reference_frame()
{
    Chain<T> chain;
    const auto& model = chain.model;
    const int tool = chain.tool;
    constexpr int batch_size = Chain<T>::batch_size;
    constexpr T motion_tolerance = Chain<T>::motion_tolerance;
    chain.batch.set_launch_config({ 64 });
    const std::size_t body_motion_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
    const std::size_t frame_motion_count
        = static_cast<std::size_t>(model.num_frames()) * batch_size;
    std::vector<articulus::SpatialMotion<T>> origin_body_velocities(body_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_frame_velocities(frame_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_body_accelerations(body_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_frame_accelerations(frame_motion_count);
    std::vector<articulus::SpatialMotion<T>> origin_target_velocity(batch_size);
    std::vector<articulus::SpatialMotion<T>> origin_target_acceleration(batch_size);
    articulus::cuda::forward_frame_velocities(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA World velocities");
    chain.batch.download_body_velocities(origin_body_velocities, articulus::ReferenceFrame::World);
    chain.batch.download_frame_velocities(
        origin_frame_velocities, articulus::ReferenceFrame::World);
    chain.batch.download_frame_velocity(
        tool, origin_target_velocity, articulus::ReferenceFrame::World);
    articulus::cuda::forward_frame_accelerations(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA World accelerations");
    chain.batch.download_body_accelerations(
        origin_body_accelerations, articulus::ReferenceFrame::World);
    chain.batch.download_frame_accelerations(
        origin_frame_accelerations, articulus::ReferenceFrame::World);
    chain.batch.download_frame_acceleration(
        tool, origin_target_acceleration, articulus::ReferenceFrame::World);
    articulus::cuda::frame_jacobian(
        chain.device_model, chain.batch, tool, articulus::ReferenceFrame::World);
    articulus_test::synchronize_device("CUDA World frame Jacobian");
    std::vector<T> origin_frame_jacobian(static_cast<std::size_t>(6) * model.nv() * batch_size);
    chain.batch.download_jacobian(origin_frame_jacobian);

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        std::vector<articulus::SpatialMotion<T>> origin_bodies(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> origin_frames(model.num_frames());
        articulus::forward_frame_velocities(model, host_workspace, q, v, origin_bodies.data(),
            origin_frames.data(), articulus::ReferenceFrame::World);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(origin_body_velocities[chain.body_index(body, env)],
                origin_bodies[body], motion_tolerance, "CUDA World body velocity differs");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(origin_frame_velocities[chain.frame_index(frame, env)],
                origin_frames[frame], motion_tolerance, "CUDA World frame velocity differs");
        }
        expect_motion_near(origin_target_velocity[env], origin_frames[tool], motion_tolerance,
            "CUDA World target frame velocity differs");
        articulus::forward_frame_accelerations(model, host_workspace, q, v, a, origin_bodies.data(),
            origin_frames.data(), articulus::ReferenceFrame::World);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(origin_body_accelerations[chain.body_index(body, env)],
                origin_bodies[body], motion_tolerance, "CUDA World body acceleration differs");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(origin_frame_accelerations[chain.frame_index(frame, env)],
                origin_frames[frame], motion_tolerance, "CUDA World frame acceleration differs");
        }
        expect_motion_near(origin_target_acceleration[env], origin_frames[tool], motion_tolerance,
            "CUDA World target frame acceleration differs");
        std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv());
        articulus::frame_jacobian(
            model, host_workspace, q, tool, jacobian.data(), articulus::ReferenceFrame::World);
        for (int column = 0; column < 6 * model.nv(); ++column) {
            expect_near(
                origin_frame_jacobian[static_cast<std::size_t>(env) * 6 * model.nv() + column],
                jacobian[column], Chain<T>::jacobian_tolerance,
                "CUDA World frame Jacobian differs");
        }
    }
}

// Mimic model: Body poses.
template <class T> void test_cuda_mimic_kinematics(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int bodies = m.model.num_bodies();
    constexpr int batch_size = articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
    articulus::Workspace<T> workspace(m.model);
    std::vector<articulus::SE3<T>> e_pose(static_cast<std::size_t>(bodies) * batch_size);
    for (int environment = 0; environment < batch_size; ++environment) {
        std::vector<articulus::SE3<T>> pose(static_cast<std::size_t>(bodies));
        articulus::forward_kinematics(m.model, workspace, m.q[environment].data(), pose.data());
        for (int body = 0; body < bodies; ++body) {
            e_pose[static_cast<std::size_t>(environment) * bodies + body] = pose[body];
        }
    }
    articulus::cuda::forward_kinematics(m.device_model, m.batch);
    m.sync();
    std::vector<articulus::SE3<T>> poses(e_pose.size());
    m.batch.download_body_poses(poses);
    const T tolerance = articulus_test::cuda_mimic::MimicBatch<T>::tolerance;
    for (std::size_t index = 0; index < poses.size(); ++index) {
        expect_near(poses[index].translation.x, e_pose[index].translation.x, tolerance,
            "CUDA mimic pose x");
        expect_near(poses[index].translation.y, e_pose[index].translation.y, tolerance,
            "CUDA mimic pose y");
        expect_near(poses[index].translation.z, e_pose[index].translation.z, tolerance,
            "CUDA mimic pose z");
    }
}

articulus_test::TestCases cuda_kinematics_cases()
{
    return {
        { "state_roundtrip<float>", [] { test_cuda_state_roundtrip<float>(); } },
        { "state_roundtrip<double>", [] { test_cuda_state_roundtrip<double>(); } },
        { "forward_kinematics<float>", [] { test_cuda_forward_kinematics<float>(); } },
        { "forward_kinematics<double>", [] { test_cuda_forward_kinematics<double>(); } },
        { "velocities<float>", [] { test_cuda_velocities<float>(); } },
        { "velocities<double>", [] { test_cuda_velocities<double>(); } },
        { "accelerations<float>", [] { test_cuda_accelerations<float>(); } },
        { "accelerations<double>", [] { test_cuda_accelerations<double>(); } },
        { "body_states<double>",
            [] {
                const auto model = articulus_test::models::floating_hinge<double>();
                constexpr int batch_size = 9;
                const int nb = model.num_bodies(), nq = model.nq(), nv = model.nv();
                articulus::BatchState<double> state(model, batch_size);
                std::mt19937_64 rng(7409);
                std::uniform_real_distribution<double> dist(-0.6, 0.6);
                for (int r = 0; r < batch_size; ++r) {
                    articulus::random_configuration(model, rng, state.q.data() + r * nq);
                }
                for (double& x : state.v) {
                    x = dist(rng);
                }
                for (double& x : state.a) {
                    x = dist(rng);
                }
                articulus::cuda::DeviceModel<double> device(model);
                articulus::cuda::Batch<double> batch(device, batch_size);
                batch.upload_state(state);
                articulus::cuda::forward_kinematics(device, batch);
                articulus::cuda::forward_velocities(device, batch);
                articulus::cuda::forward_accelerations(device, batch);
                articulus::Workspace<double> ws(model);
                for (const auto ref : { articulus::ReferenceFrame::Local,
                         articulus::ReferenceFrame::LocalWorldAligned,
                         articulus::ReferenceFrame::World }) {
                    articulus_test::DeviceArray<double> d_pose(batch_size * nb * 12),
                        d_vel(batch_size * nb * 6), d_acc(batch_size * nb * 6);
                    articulus::cuda::body_states(
                        device, batch, d_pose.data, d_vel.data, d_acc.data, ref, nullptr);
                    std::vector<double> r_pose(batch_size * nb * 12), r_vel(batch_size * nb * 6),
                        r_acc(batch_size * nb * 6);
                    std::vector<articulus::SpatialMotion<double>> b_vels(
                        static_cast<std::size_t>(nb)),
                        b_accs(static_cast<std::size_t>(nb));
                    for (int r = 0; r < batch_size; ++r) {
                        articulus::forward_kinematics(model, ws, state.q.data() + r * nq);
                        articulus::forward_velocities(model, ws, state.q.data() + r * nq,
                            state.v.data() + r * nv, b_vels.data(), ref);
                        articulus::forward_accelerations(model, ws, state.q.data() + r * nq,
                            state.v.data() + r * nv, state.a.data() + r * nv, b_accs.data(), ref);
                        for (int b = 0; b < nb; ++b) {
                            const auto& p = ws.pose[static_cast<std::size_t>(b)];
                            const auto R = p.rotation.matrix();
                            const std::size_t pb = static_cast<std::size_t>(r * nb + b) * 12;
                            for (int k = 0; k < 9; ++k) {
                                r_pose[pb + k] = R.v[k];
                            }
                            r_pose[pb + 9] = p.translation.x;
                            r_pose[pb + 10] = p.translation.y;
                            r_pose[pb + 11] = p.translation.z;
                            const auto& v_b = b_vels[static_cast<std::size_t>(b)];
                            const auto& a_b = b_accs[static_cast<std::size_t>(b)];
                            const std::size_t mb = static_cast<std::size_t>(r * nb + b) * 6;
                            r_vel[mb + 0] = v_b.angular.x;
                            r_vel[mb + 1] = v_b.angular.y;
                            r_vel[mb + 2] = v_b.angular.z;
                            r_vel[mb + 3] = v_b.linear.x;
                            r_vel[mb + 4] = v_b.linear.y;
                            r_vel[mb + 5] = v_b.linear.z;
                            r_acc[mb + 0] = a_b.angular.x;
                            r_acc[mb + 1] = a_b.angular.y;
                            r_acc[mb + 2] = a_b.angular.z;
                            r_acc[mb + 3] = a_b.linear.x;
                            r_acc[mb + 4] = a_b.linear.y;
                            r_acc[mb + 5] = a_b.linear.z;
                        }
                    }
                    articulus_test::expect_all_near_relative(
                        d_pose.download(), r_pose, 1e-10, "cuda body_states pose");
                    articulus_test::expect_all_near_relative(
                        d_vel.download(), r_vel, 1e-10, "cuda body_states velocity");
                    articulus_test::expect_all_near_relative(
                        d_acc.download(), r_acc, 1e-10, "cuda body_states acceleration");
                }
            } },
        { "world_reference_frame<float>", [] { test_cuda_world_reference_frame<float>(); } },
        { "world_reference_frame<double>", [] { test_cuda_world_reference_frame<double>(); } },
        { "batch_matches_tilted<float>", [] { check_batch_matches_tilted<float>(2e-3); } },
        { "batch_matches_tilted<double>", [] { check_batch_matches_tilted<double>(1e-6); } },
        { "mimic<float>", [] { test_cuda_mimic_kinematics<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_kinematics<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_kinematics<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_kinematics<double>(true); } },
    };
}
