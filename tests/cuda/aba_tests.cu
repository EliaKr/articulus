#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/cuda_ball_free_chain.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

template <class T> void test_cuda_one_dof_aba()
{
    articulus::Model<T> model;
    model.add_root();
    const auto inertia
        = articulus::SpatialInertia<T>::from_com(T(1.4), { T(0.1), -T(0.02), T(0.03) },
            articulus::Mat3<T>(T(0.2), T(0), T(0), T(0), T(0.25), T(0), T(0), T(0), T(0.3)));
    model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ T(0.2), T(0.4), T(0.7) }),
        articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
            { T(0.3), -T(0.1), T(0.2) } },
        inertia);
    model = model.with_gravity({ T(0.3), -T(0.4), -T(9.6) });

    constexpr int batch_size = 5;
    articulus::BatchState<T> host_state(model, batch_size);
    std::vector<T> external_forces(static_cast<std::size_t>(6) * model.num_bodies() * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const T scale = T(env + 1);
        host_state.q_of(env)[0] = T(0.15) * scale;
        host_state.v_of(env)[0] = -T(0.08) + T(0.01) * scale;
        host_state.tau_of(env)[0] = T(0.4) - T(0.03) * scale;
        articulus_test::set_batched_external_force(external_forces, 1, batch_size, env,
            { { T(0.02) * scale, -T(0.01), T(0.015) }, { T(0.1), -T(0.04), T(0.03) } });
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_tau(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA one-DoF ABA synchronization");
    device_batch.download_accelerations(host_state);

    articulus::Workspace<T> workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        const T q[] = { host_state.q_of(env)[0] };
        const T v[] = { host_state.v_of(env)[0] };
        const T tau[] = { host_state.tau_of(env)[0] };
        const articulus::SpatialForce<T> external[]
            = { articulus_test::get_batched_external_force(external_forces, 0, batch_size, env),
                  articulus_test::get_batched_external_force(external_forces, 1, batch_size, env) };
        T expected[1] { };
        articulus::aba(model, workspace, q, v, tau, external, expected);
        const T tolerance = std::is_same_v<T, float> ? T(4e-4) : T(4e-12);
        expect_near(
            host_state.a_of(env)[0], expected[0], tolerance, "CUDA one-DoF ABA differs from CPU");
    }
}

template <class T> void test_cuda_free_floating_base()
{
    articulus::Model<T> model;
    const auto base_inertia
        = articulus::SpatialInertia<T>::from_com(T(4.0), { T(0.08), -T(0.04), T(0.12) },
            { T(0.7), T(0.01), T(0.02), T(0.01), T(0.8), T(0.03), T(0.02), T(0.03), T(0.9) });
    const int base = model.add_free_floating_base("base", base_inertia);
    model.add_body("hinge", base, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
        { articulus::SO3<T>::identity(), { T(0.35), T(0), T(0.15) } },
        articulus::SpatialInertia<T>::from_com(T(1.2), { T(0.2), T(0), T(0) },
            { T(0.2), T(0), T(0), T(0), T(0.25), T(0.01), T(0), T(0.01), T(0.3) }));
    model = model.with_gravity({ T(0.4), -T(0.7), -T(9.6) });

    constexpr int batch_size = 5;
    articulus::BatchState<T> state(model, batch_size);
    std::vector<T> input_tau(state.tau.size());
    std::vector<T> expected_tau(state.tau.size());
    std::vector<T> expected_accelerations(state.a.size());
    std::vector<articulus::SE3<T>> expected_poses(
        static_cast<std::size_t>(model.num_bodies()) * batch_size);
    articulus::Workspace<T> scalar_workspace(model);
    for (int environment = 0; environment < batch_size; ++environment) {
        const T scale = T(environment + 1);
        T q[8] { };
        T v[7] { };
        T a[7] { };
        T tau[7] { };
        articulus::zero(model, q);
        const auto rotation
            = articulus::Quaternion<T>::exp({ T(0.03) * scale, -T(0.02) * scale, T(0.01) * scale });
        q[0] = rotation.w;
        q[1] = rotation.x;
        q[2] = rotation.y;
        q[3] = rotation.z;
        q[4] = T(0.1) * scale;
        q[5] = -T(0.05) * scale;
        q[6] = T(0.6) + T(0.02) * scale;
        q[7] = T(0.15) * scale;
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = T(0.02) * (T(coordinate) - T(2)) + T(0.003) * scale;
            a[coordinate] = -T(0.015) * (T(coordinate) - T(1)) + T(0.002) * scale;
            tau[coordinate] = T(0.06) * (T(coordinate) - T(3)) + T(0.01) * scale;
            state.v_of(environment)[coordinate] = v[coordinate];
            state.a_of(environment)[coordinate] = a[coordinate];
            state.tau_of(environment)[coordinate] = tau[coordinate];
            input_tau[static_cast<std::size_t>(environment) * model.nv() + coordinate]
                = tau[coordinate];
        }
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(model.num_bodies()));
        articulus::forward_kinematics(model, scalar_workspace, q, poses.data());
        articulus::rnea(model, scalar_workspace, q, v, a, tau);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expected_tau[static_cast<std::size_t>(environment) * model.nv() + coordinate]
                = tau[coordinate];
        }
        T expected_a[7] { };
        // input_tau is degree-of-freedom-major, so gather the lane for the
        // scalar reference rather than passing its strided storage directly.
        T lane_tau[7] { };
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            lane_tau[coordinate]
                = input_tau[static_cast<std::size_t>(environment) * model.nv() + coordinate];
        }
        articulus::aba(model, scalar_workspace, q, v, lane_tau, expected_a);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expected_accelerations[static_cast<std::size_t>(environment) * model.nv() + coordinate]
                = expected_a[coordinate];
        }
        for (int body = 0; body < model.num_bodies(); ++body) {
            expected_poses[static_cast<std::size_t>(environment) * model.num_bodies() + body]
                = poses[body];
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(state);
    articulus::cuda::forward_kinematics(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating FK synchronization");
    std::vector<articulus::SE3<T>> actual_poses(expected_poses.size());
    const T pose_tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    device_batch.download_body_poses(actual_poses);
    for (std::size_t index = 0; index < expected_poses.size(); ++index) {
        for (int entry = 0; entry < 9; ++entry) {
            expect_near(actual_poses[index].rotation.matrix().v[entry],
                expected_poses[index].rotation.matrix().v[entry], pose_tolerance,
                "CUDA free-floating FK rotation differs from CPU");
        }
        expect_near(actual_poses[index].translation.x, expected_poses[index].translation.x,
            pose_tolerance, "CUDA free-floating FK x differs from CPU");
        expect_near(actual_poses[index].translation.y, expected_poses[index].translation.y,
            pose_tolerance, "CUDA free-floating FK y differs from CPU");
        expect_near(actual_poses[index].translation.z, expected_poses[index].translation.z,
            pose_tolerance, "CUDA free-floating FK z differs from CPU");
    }

    articulus::cuda::rnea(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating RNEA synchronization");
    device_batch.download_tau(state);
    for (std::size_t index = 0; index < state.tau.size(); ++index) {
        expect_near(state.tau[index], expected_tau[index],
            std::is_same_v<T, float> ? T(4e-3) : T(4e-11),
            "CUDA free-floating RNEA differs from CPU");
    }

    state.tau = input_tau;
    device_batch.upload_tau(state);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA free-floating ABA synchronization");
    device_batch.download_accelerations(state);
    for (std::size_t index = 0; index < state.a.size(); ++index) {
        expect_near(state.a[index], expected_accelerations[index],
            std::is_same_v<T, float> ? T(5e-3) : T(5e-10),
            "CUDA free-floating ABA differs from CPU");
    }
}

template <class T> void test_cuda_two_dof_aba()
{
    articulus::Model<T> model;
    model.add_root();
    const auto inertia
        = articulus::SpatialInertia<T>::from_com(T(1.1), { -T(0.04), T(0.08), T(0.02) },
            articulus::Mat3<T>(T(0.18), T(0), T(0), T(0), T(0.22), T(0), T(0), T(0), T(0.27)));
    model.add_body("cylindrical", 0,
        articulus::JointModel<T>::cylindrical({ T(0.3), T(0.5), T(0.8) }),
        articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(-T(0.15))),
            { -T(0.2), T(0.25), T(0.1) } },
        inertia);
    model = model.with_gravity({ -T(0.2), T(0.35), -T(9.65) });

    constexpr int batch_size = 5;
    articulus::BatchState<T> host_state(model, batch_size);
    std::vector<T> external_forces(static_cast<std::size_t>(6) * model.num_bodies() * batch_size);
    for (int env = 0; env < batch_size; ++env) {
        const T scale = T(env + 1);
        host_state.q_of(env)[0] = -T(0.12) * scale;
        host_state.q_of(env)[1] = T(0.04) * scale;
        host_state.v_of(env)[0] = T(0.06) - T(0.01) * scale;
        host_state.v_of(env)[1] = -T(0.03) + T(0.015) * scale;
        host_state.tau_of(env)[0] = T(0.25) - T(0.02) * scale;
        host_state.tau_of(env)[1] = -T(0.15) + T(0.03) * scale;
        articulus_test::set_batched_external_force(external_forces, 1, batch_size, env,
            { { -T(0.01) * scale, T(0.02), T(0.03) }, { T(0.04), -T(0.05), T(0.02) } });
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_tau(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA two-DoF ABA synchronization");
    device_batch.download_accelerations(host_state);

    articulus::Workspace<T> workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        const T q[] = { host_state.q_of(env)[0], host_state.q_of(env)[1] };
        const T v[] = { host_state.v_of(env)[0], host_state.v_of(env)[1] };
        const T tau[] = { host_state.tau_of(env)[0], host_state.tau_of(env)[1] };
        const articulus::SpatialForce<T> external[]
            = { articulus_test::get_batched_external_force(external_forces, 0, batch_size, env),
                  articulus_test::get_batched_external_force(external_forces, 1, batch_size, env) };
        T expected[2] { };
        articulus::aba(model, workspace, q, v, tau, external, expected);
        const T tolerance = std::is_same_v<T, float> ? T(5e-4) : T(5e-12);
        for (int coordinate = 0; coordinate < 2; ++coordinate) {
            expect_near(host_state.a_of(env)[coordinate], expected[coordinate], tolerance,
                "CUDA two-DoF ABA differs from CPU");
        }
    }
}

template <class T> void test_cuda_aba_positive_definite_edge_cases()
{
    auto run = [](const articulus::Model<T>& model) {
        constexpr int batch_size = 3;
        articulus::BatchState<T> state(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> device_batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        device_batch.upload_state(state);
        device_batch.upload_tau(state);
        articulus::cuda::aba(device_model, device_batch);
        articulus::cuda::detail::check(
            cudaDeviceSynchronize(), "CUDA edge-case ABA synchronization");
        device_batch.download_accelerations(state);
        return state.a;
    };

    {
        const T small_mass = articulus::math::constants<T>::epsilon * T(1024);
        articulus::Model<T> model;
        model.add_root();
        model.add_body("small_translation", 0, articulus::JointModel<T>::translation3(),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                small_mass, { 0, 0, 0 }, articulus::Mat3<T>::identity()));
        const std::vector<T> acceleration = run(model);
        for (const T value : acceleration) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("CUDA small positive-definite ABA returned non-finite");
            }
        }
    }

    {
        // A negative mass is rejected when the body is added; an indefinite rotational inertia
        // (positive mass) reaches the multi-DoF block.
        articulus::Model<T> model;
        model.add_root();
        bool rejected = false;
        try {
            model.add_body("negative_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    T(-1), { 0, 0, 0 }, articulus::Mat3<T>::identity()));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            throw std::runtime_error("CUDA test: negative mass accepted by add_body");
        }
        model.add_body("indefinite_rotation", 0, articulus::JointModel<T>::so3(),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(1), { 0, 0, 0 },
                articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))),
            articulus::JointInfo<T> { }, false);
        const std::vector<T> acceleration = run(model);
        for (const T value : acceleration) {
            if (std::isfinite(value)) {
                throw std::runtime_error("CUDA indefinite rotational inertia was accepted");
            }
        }
    }
}

template <class T> void test_cuda_aba_scale_aware_tolerance()
{
    constexpr int batch_size = 3;

    // Light links stay valid in float: the old absolute floor rejected joint-space
    // inertias below about 1.5e-5.
    for (const double inertia_zz : { 1e-3, 1e-5, 1e-6, 1e-7 }) {
        const T izz = static_cast<T>(inertia_zz);
        articulus::Model<T> model;
        model.add_root();
        model.add_body("light", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(0.05), { T(0), T(0), T(0) },
                articulus::Mat3<T>(izz, T(0), T(0), T(0), izz, T(0), T(0), T(0), izz)));
        articulus::BatchState<T> state(model, batch_size);
        for (int robot = 0; robot < batch_size; ++robot) {
            state.tau_of(robot)[0] = T(1e-3);
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> device_batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        device_batch.upload_state(state);
        device_batch.upload_tau(state);
        articulus::cuda::aba(device_model, device_batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA light-link ABA");
        device_batch.download_accelerations(state);
        const T expected = T(1e-3) / izz;
        const T rel_tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);
        for (int robot = 0; robot < batch_size; ++robot) {
            expect_near(state.a_of(robot)[0], expected, std::abs(expected) * rel_tol,
                "CUDA light-link ABA acceleration mismatch");
        }
    }

    // A massless body followed by a collinear joint is singular and must be
    // reported as non-finite output for the failing joint.
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
        model.add_body("tip", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T> {
                articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.3))), { T(0), T(0), T(0.3) } },
            articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
                articulus::Mat3<T>(T(0.01), T(0), T(0), T(0), T(0.02), T(0), T(0), T(0), T(0.03))));
        articulus::BatchState<T> state(model, batch_size);
        for (int c = 0; c < model.nv(); ++c) {
            for (int robot = 0; robot < batch_size; ++robot) {
                state.a_of(robot)[c] = T(555);
            }
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> device_batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        device_batch.upload_state(state);
        device_batch.upload_tau(state);
        articulus::cuda::aba(device_model, device_batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA singular ABA");
        device_batch.download_accelerations(state);
        // The failing joint is the first, the other joint is healthy on its own:
        // both must be NaN so no joint keeps a stale or plausible value.
        for (int c = 0; c < model.nv(); ++c) {
            for (int robot = 0; robot < batch_size; ++robot) {
                if (!std::isnan(state.a_of(robot)[c])) {
                    throw std::runtime_error(
                        "CUDA singular collinear-joint robot kept a non-NaN acceleration");
                }
            }
        }
    }
}

// A robot with a non-finite state must not disturb any other robot: the healthy
// robots match scalar ABA and the failed ones are entirely NaN.
template <class T> void test_cuda_aba_failure_is_per_robot()
{
    articulus::Model<T> model;
    model.add_root();
    const articulus::Vec3<T> axes[3]
        = { { T(0), T(0), T(1) }, { T(0), T(1), T(0) }, { T(1), T(0), T(0) } };
    int parent = 0;
    for (int i = 0; i < 3; ++i) {
        parent = model.add_body("link" + std::to_string(i), parent,
            articulus::JointModel<T>::revolute(axes[i]),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0) } },
            articulus::SpatialInertia<T>::from_com(T(1), { T(0.15), T(0), T(0) },
                articulus::Mat3<T>(T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04))));
    }

    constexpr int batch_size = 70; // more than one block, not a multiple of a warp
    const std::vector<int> bad = { 0, 31, 32, batch_size - 1 };
    const auto is_bad
        = [&](int robot) { return std::find(bad.begin(), bad.end(), robot) != bad.end(); };

    articulus::BatchState<T> state(model, batch_size);
    for (int robot = 0; robot < batch_size; ++robot) {
        for (int c = 0; c < 3; ++c) {
            state.q_of(robot)[c] = T(0.1) * T(c + 1) + T(0.01) * T(robot);
            state.v_of(robot)[c] = T(0.05) * T(c + 1);
            state.tau_of(robot)[c] = T(0.5) - T(0.005) * T(robot);
            state.a_of(robot)[c] = T(555);
        }
    }
    for (const int robot : bad) {
        state.q_of(robot)[2] = std::numeric_limits<T>::quiet_NaN();
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(state);
    device_batch.upload_tau(state);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA mixed-batch ABA");
    articulus::BatchState<T> result = state;
    device_batch.download_accelerations(result);

    articulus::Workspace<T> workspace(model);
    const T relative = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
    for (int robot = 0; robot < batch_size; ++robot) {
        if (is_bad(robot)) {
            for (int c = 0; c < 3; ++c) {
                if (!std::isnan(result.a_of(robot)[c])) {
                    throw std::runtime_error("CUDA failed robot has a non-NaN acceleration");
                }
            }
            continue;
        }
        std::vector<T> q(3), v(3), tau(3), a(3);
        for (int c = 0; c < 3; ++c) {
            q[c] = state.q_of(robot)[c];
            v[c] = state.v_of(robot)[c];
            tau[c] = state.tau_of(robot)[c];
        }
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
        for (int c = 0; c < 3; ++c) {
            expect_near(result.a_of(robot)[c], a[c], relative * (T(1) + std::abs(a[c])),
                "CUDA healthy robot disturbed by a failed robot in the batch");
        }
    }
}

// Mixed failing + healthy lanes inside the same CUDA warp via per-robot inertia overrides:
// failing robots receive a singular (massless) leaf inertia, while neighboring warp lanes keep
// varied valid inertias and must match scalar ABA cleanly on both workspace and block-scratch
// paths.
template <class T> void test_cuda_aba_mixed_warp_singular_inertia()
{
    articulus::Model<T> model;
    model.add_root();
    const articulus::Vec3<T> axes[3]
        = { { T(0), T(0), T(1) }, { T(0), T(1), T(0) }, { T(1), T(0), T(0) } };
    int parent = 0;
    for (int i = 0; i < 3; ++i) {
        parent = model.add_body("link" + std::to_string(i), parent,
            articulus::JointModel<T>::revolute(axes[i]),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0) } },
            articulus::SpatialInertia<T>::from_com(T(1), { T(0.15), T(0), T(0) },
                articulus::Mat3<T>(T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04))));
    }

    const int bodies = model.num_bodies();
    constexpr int batch_size = 70; // spans 3 warps, non-multiple of warp size
    const std::vector<int> bad = { 0, 1, 15, 31, 32, 33, batch_size - 1 };
    const auto is_bad
        = [&](int robot) { return std::find(bad.begin(), bad.end(), robot) != bad.end(); };

    articulus::BatchState<T> state(model, batch_size);
    std::vector<articulus::SpatialInertia<T>> inertias(
        static_cast<std::size_t>(bodies) * batch_size);
    std::vector<std::vector<T>> reference(static_cast<std::size_t>(batch_size));
    for (int robot = 0; robot < batch_size; ++robot) {
        for (int c = 0; c < 3; ++c) {
            state.q_of(robot)[c] = T(0.15) * T(c + 1) + T(0.01) * T(robot % 11);
            state.v_of(robot)[c] = T(0.2) * T(c + 1) - T(0.02) * T(robot % 7);
            state.tau_of(robot)[c] = T(0.6) - T(0.01) * T(robot % 13) + T(0.1) * T(c);
            state.a_of(robot)[c] = T(555);
        }
        std::vector<articulus::SpatialInertia<T>> own(static_cast<std::size_t>(bodies));
        for (int body = 0; body < bodies; ++body) {
            own[static_cast<std::size_t>(body)]
                = articulus_test::per_robot::varied_inertia(model.inertia()[body], body, robot);
            if (is_bad(robot) && body == bodies - 1) {
                own[static_cast<std::size_t>(body)] = articulus::SpatialInertia<T> { };
            }
            inertias[static_cast<std::size_t>(robot) * bodies + body]
                = own[static_cast<std::size_t>(body)];
        }
        if (!is_bad(robot)) {
            const articulus::Model<T> robot_model = model.with_inertias(own);
            articulus::Workspace<T> scalar_ws(robot_model);
            std::vector<T> a(3);
            articulus::aba(robot_model, scalar_ws, state.q_of(robot), state.v_of(robot),
                state.tau_of(robot), a.data());
            reference[static_cast<std::size_t>(robot)] = a;
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    const T relative = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
    for (const bool block_scratch : { false, true }) {
        auto config = articulus::cuda::LaunchConfig::automatic_config();
        config.block_scratch = block_scratch;
        articulus::cuda::Batch<T> device_batch(device_model, batch_size, config);
        device_batch.upload_inertias(inertias);
        device_batch.upload_state(state);
        device_batch.upload_tau(state);
        articulus::cuda::aba(device_model, device_batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA mixed-warp singular ABA");
        articulus::BatchState<T> result = state;
        device_batch.download_accelerations(result);

        for (int robot = 0; robot < batch_size; ++robot) {
            for (int c = 0; c < 3; ++c) {
                const T value = result.a_of(robot)[c];
                if (is_bad(robot)) {
                    if (!std::isnan(value)) {
                        throw std::runtime_error(
                            "CUDA singular-inertia robot kept a non-NaN acceleration");
                    }
                } else {
                    const T expected = reference[static_cast<std::size_t>(robot)][c];
                    expect_near(value, expected, relative * (T(1) + std::abs(expected)),
                        "CUDA healthy warp neighbor corrupted by singular-inertia lane");
                }
            }
        }
    }
}

// High mass-ratio (1e4:1) chain with eccentric off-diagonal inertias at non-zero velocity.
template <class T> void test_cuda_aba_high_mass_ratio_nonzero_velocity()
{
    const auto model = articulus_test::models::high_mass_ratio_chain<T>();
    constexpr int batch_size = 7;
    articulus::BatchState<T> state(model, batch_size);
    for (int robot = 0; robot < batch_size; ++robot) {
        const T s = T(robot + 1);
        state.q_of(robot)[0] = T(0.35) + T(0.08) * s;
        state.q_of(robot)[1] = T(-0.45) + T(0.06) * s;
        state.q_of(robot)[2] = T(0.25) - T(0.05) * s;
        state.v_of(robot)[0] = T(1.2) - T(0.15) * s;
        state.v_of(robot)[1] = T(-1.8) + T(0.2) * s;
        state.v_of(robot)[2] = T(2.4) - T(0.25) * s;
        state.tau_of(robot)[0] = T(15) + T(1.5) * s;
        state.tau_of(robot)[1] = T(-2.5) + T(0.3) * s;
        state.tau_of(robot)[2] = T(0.02) * s;
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(state);
    device_batch.upload_tau(state);
    articulus::cuda::aba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA 1e4:1 high mass-ratio ABA");
    device_batch.download_accelerations(state);

    articulus::Workspace<T> scalar_ws(model);
    const T rel_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
    for (int robot = 0; robot < batch_size; ++robot) {
        T expected_a[3] { };
        articulus::aba(model, scalar_ws, state.q_of(robot), state.v_of(robot), state.tau_of(robot),
            expected_a);
        T roundtrip_tau[3] { };
        articulus::rnea(model, scalar_ws, state.q_of(robot), state.v_of(robot), state.a_of(robot),
            roundtrip_tau);
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(state.a_of(robot)[c])) {
                throw std::runtime_error("CUDA 1e4:1 high mass-ratio ABA returned non-finite");
            }
            expect_near(state.a_of(robot)[c], expected_a[c],
                rel_tol * std::max(T(1), std::abs(expected_a[c])),
                "CUDA 1e4:1 high mass-ratio ABA mismatch");
            expect_near(roundtrip_tau[c], state.tau_of(robot)[c],
                rel_tol * std::max(T(1), std::abs(state.tau_of(robot)[c])),
                "CUDA 1e4:1 high mass-ratio RNEA(ABA) roundtrip mismatch");
        }
    }
}

// ABA with external forces on the ball/free chain against the CPU, driven by the torques of the
// device RNEA on the same states.
template <class T> void test_cuda_aba_external_forces_match_cpu()
{
    articulus_test::CudaBallFreeChain<T> chain;
    using Chain = articulus_test::CudaBallFreeChain<T>;
    const auto& model = chain.model;
    constexpr int batch_size = Chain::batch_size;
    chain.batch.upload_external_forces(chain.external_forces);
    articulus::cuda::rnea(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA RNEA");
    chain.batch.download_tau(chain.state);
    chain.batch.upload_tau(chain.state);
    articulus::cuda::aba(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA ABA");
    articulus::BatchState<T> result(model, batch_size);
    chain.batch.download_accelerations(result);

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        T tau[9] { };
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            tau[coordinate] = chain.state.tau_of(env)[coordinate];
        }
        articulus::SpatialForce<T> external_force_at_body[3] { };
        chain.forces(env, external_force_at_body);
        T expected_a[9] { };
        articulus::aba(model, host_workspace, q, v, tau, external_force_at_body, expected_a);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(result.a_of(env)[coordinate], expected_a[coordinate],
                Chain::motion_tolerance,
                "CUDA ABA differs from CPU at environment " + std::to_string(env) + ", coordinate "
                    + std::to_string(coordinate));
        }
    }
}

// Mimic model: ABA with an external force on the last body.
template <class T> void test_cuda_mimic_aba(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int nv = m.model.nv();
    constexpr int batch_size = articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
    articulus::Workspace<T> workspace(m.model);
    std::vector<T> e_aba(static_cast<std::size_t>(nv) * batch_size);
    for (int environment = 0; environment < batch_size; ++environment) {
        std::vector<T> aba(static_cast<std::size_t>(nv));
        articulus::aba(m.model, workspace, m.q[environment].data(), m.v[environment].data(),
            m.tau[environment].data(), m.external_env[environment].data(), aba.data());
        m.scatter(e_aba, aba, environment);
    }
    articulus::cuda::aba(m.device_model, m.batch);
    m.sync();
    articulus::BatchState<T> acceleration_state(m.model, batch_size);
    m.batch.download_accelerations(acceleration_state);
    for (int dof = 0; dof < nv; ++dof) {
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_near(acceleration_state.a_of(environment)[dof],
                e_aba[static_cast<std::size_t>(environment) * nv + dof],
                articulus_test::cuda_mimic::MimicBatch<T>::tolerance,
                "CUDA mimic ABA differs from CPU");
        }
    }
}

// Small batches run ABA and its JVP/VJP with the per-body scratch in shared memory
// (LaunchConfig::block_scratch); the arithmetic is the same, so every output must equal the
// workspace kernels' bit for bit, with shared and per-robot inertias.
template <class T> void test_cuda_block_scratch_matches_workspace()
{
    articulus_test::CudaBallFreeChain<T> chain;
    constexpr int batch_size = articulus_test::CudaBallFreeChain<T>::batch_size;
    const std::size_t nv = static_cast<std::size_t>(chain.model.nv());
    const auto direction = [&](T scale) {
        std::vector<T> values(nv * batch_size);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = scale * std::sin(T(0.37) * T(i) + scale);
        }
        return values;
    };
    std::vector<articulus::SpatialInertia<T>> inertias;
    for (int env = 0; env < batch_size; ++env) {
        for (int body = 0; body < chain.model.num_bodies(); ++body) {
            auto inertia = chain.model.inertia()[body];
            inertia.mass *= T(1) + T(0.05) * T(env);
            inertias.push_back(inertia);
        }
    }

    for (const bool per_robot : { false, true }) {
        const auto run = [&](bool block_scratch) {
            auto config = articulus::cuda::LaunchConfig::automatic_config();
            config.block_scratch = block_scratch;
            articulus::cuda::Batch<T> batch(chain.device_model, batch_size, config);
            if (per_robot) {
                batch.upload_inertias(inertias);
            }
            batch.upload_state(chain.state);
            batch.upload_tau(chain.state);
            batch.upload_external_forces(chain.external_forces);
            batch.upload_dq(direction(T(0.3)));
            batch.upload_dv(direction(T(-0.2)));
            batch.upload_dtau(direction(T(0.5)));
            batch.upload_a_bar(direction(T(0.7)));
            std::vector<std::vector<T>> outputs(6);
            articulus::cuda::aba(chain.device_model, batch);
            batch.download(batch.a_data(), outputs[0]);
            articulus::cuda::aba_jvp(chain.device_model, batch);
            batch.download(batch.aba_jvp_da_device(), outputs[1]);
            articulus::cuda::aba_vjp(chain.device_model, batch);
            batch.download(batch.a_data(), outputs[2]);
            batch.download(batch.aba_vjp_tau_bar_device(), outputs[3]);
            batch.download(batch.aba_vjp_q_bar_device(), outputs[4]);
            batch.download(batch.aba_vjp_v_bar_device(), outputs[5]);
            return outputs;
        };
        const auto block = run(true);
        const auto workspace = run(false);
        for (std::size_t output = 0; output < block.size(); ++output) {
            if (block[output].empty() || block[output] != workspace[output]) {
                throw std::runtime_error("block-scratch output " + std::to_string(output)
                    + " differs from the workspace kernel's"
                    + (per_robot ? " (per-robot inertias)" : ""));
            }
        }
    }
}

// One batch switching from shared to per-robot inertias between two block-scratch ABA calls:
// the two calls launch different kernel instantiations, and each must get its own robots per
// block and shared memory limit. A chain long enough for blocks of more than the default 48 KB
// of shared memory (about 160 * sizeof(T) bytes per body and robot: one double robot, or two
// float robots, per multiprocessor) takes the block-scratch path, where a count cached for the
// other kernel once failed the launch.
template <class T> void test_cuda_block_scratch_inertia_switch()
{
    articulus::Model<T> model;
    model.add_root();
    int parent = 0;
    constexpr bool single = std::is_same_v<T, float>;
    const int bodies = single ? 48 : 56;
    for (int body = 0; body < bodies; ++body) {
        const articulus::Vec3<T> axis = body % 3 == 0 ? articulus::Vec3<T> { T(0), T(0), T(1) }
            : body % 3 == 1                           ? articulus::Vec3<T> { T(0), T(1), T(0) }
                                                      : articulus::Vec3<T> { T(1), T(0), T(0) };
        parent = model.add_body("link" + std::to_string(body), parent,
            articulus::JointModel<T>::revolute(axis),
            articulus::SE3<T>(articulus::SO3<T>::identity(), { T(0), T(0), T(0.1) }),
            articulus::SpatialInertia<T>::from_com(
                T(1), { T(0), T(0), T(0.05) }, T(0.01) * articulus::Mat3<T>::identity()));
    }
    const articulus::cuda::DeviceModel<T> device_model(model);
    int device = 0;
    int multiprocessors = 0;
    if (cudaGetDevice(&device) != cudaSuccess
        || cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device)
            != cudaSuccess) {
        throw std::runtime_error("cannot query the CUDA device");
    }
    const int batch_size = (single ? 2 : 1) * multiprocessors;
    articulus::BatchState<T> state(model, batch_size);
    for (int env = 0; env < batch_size; ++env) {
        for (int i = 0; i < model.nv(); ++i) {
            state.q_of(env)[i] = T(0.3) * std::sin(T(0.7) * T(i) + T(env));
            state.v_of(env)[i] = T(0.2) * std::cos(T(0.3) * T(i) + T(env));
            state.tau_of(env)[i] = T(0.1) * std::sin(T(1.3) * T(i) - T(env));
        }
    }
    std::vector<articulus::SpatialInertia<T>> inertias;
    for (int env = 0; env < batch_size; ++env) {
        for (int body = 0; body < model.num_bodies(); ++body) {
            inertias.push_back(model.inertia()[static_cast<std::size_t>(body)]);
        }
    }
    const auto run = [&](bool block_scratch) {
        auto config = articulus::cuda::LaunchConfig::automatic_config();
        config.block_scratch = block_scratch;
        articulus::cuda::Batch<T> batch(device_model, batch_size, config);
        batch.upload_state(state);
        batch.upload_tau(state);
        std::vector<std::vector<T>> outputs(2);
        articulus::cuda::aba(device_model, batch);
        batch.download(batch.a_data(), outputs[0]);
        batch.upload_inertias(inertias);
        articulus::cuda::aba(device_model, batch);
        batch.download(batch.a_data(), outputs[1]);
        return outputs;
    };
    const auto block = run(true);
    const auto workspace = run(false);
    for (std::size_t output = 0; output < block.size(); ++output) {
        for (const T value : workspace[output]) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("the inertia-switch test chain gives a non-finite ABA");
            }
        }
        if (block[output].empty() || block[output] != workspace[output]) {
            throw std::runtime_error("block-scratch ABA " + std::to_string(output)
                + " differs from the workspace kernel's after an inertia switch");
        }
    }
}

articulus_test::TestCases cuda_aba_cases()
{
    return {
        { "one_dof_aba<float>", [] { test_cuda_one_dof_aba<float>(); } },
        { "one_dof_aba<double>", [] { test_cuda_one_dof_aba<double>(); } },
        { "free_floating_base<float>", [] { test_cuda_free_floating_base<float>(); } },
        { "free_floating_base<double>", [] { test_cuda_free_floating_base<double>(); } },
        { "two_dof_aba<float>", [] { test_cuda_two_dof_aba<float>(); } },
        { "two_dof_aba<double>", [] { test_cuda_two_dof_aba<double>(); } },
        { "aba_positive_definite_edge_cases<float>",
            [] { test_cuda_aba_positive_definite_edge_cases<float>(); } },
        { "aba_positive_definite_edge_cases<double>",
            [] { test_cuda_aba_positive_definite_edge_cases<double>(); } },
        { "aba_scale_aware_tolerance<float>",
            [] { test_cuda_aba_scale_aware_tolerance<float>(); } },
        { "aba_scale_aware_tolerance<double>",
            [] { test_cuda_aba_scale_aware_tolerance<double>(); } },
        { "aba_failure_is_per_robot<float>", [] { test_cuda_aba_failure_is_per_robot<float>(); } },
        { "aba_failure_is_per_robot<double>",
            [] { test_cuda_aba_failure_is_per_robot<double>(); } },
        { "aba_mixed_warp_singular_inertia<float>",
            [] { test_cuda_aba_mixed_warp_singular_inertia<float>(); } },
        { "aba_mixed_warp_singular_inertia<double>",
            [] { test_cuda_aba_mixed_warp_singular_inertia<double>(); } },
        { "aba_high_mass_ratio_nonzero_velocity<float>",
            [] { test_cuda_aba_high_mass_ratio_nonzero_velocity<float>(); } },
        { "aba_high_mass_ratio_nonzero_velocity<double>",
            [] { test_cuda_aba_high_mass_ratio_nonzero_velocity<double>(); } },
        { "aba_external_forces_match_cpu<float>",
            [] { test_cuda_aba_external_forces_match_cpu<float>(); } },
        { "aba_external_forces_match_cpu<double>",
            [] { test_cuda_aba_external_forces_match_cpu<double>(); } },
        { "block_scratch_matches_workspace<float>",
            [] { test_cuda_block_scratch_matches_workspace<float>(); } },
        { "block_scratch_matches_workspace<double>",
            [] { test_cuda_block_scratch_matches_workspace<double>(); } },
        { "block_scratch_inertia_switch<float>",
            [] { test_cuda_block_scratch_inertia_switch<float>(); } },
        { "block_scratch_inertia_switch<double>",
            [] { test_cuda_block_scratch_inertia_switch<double>(); } },
        { "mimic<float>", [] { test_cuda_mimic_aba<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_aba<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_aba<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_aba<double>(true); } },
    };
}
