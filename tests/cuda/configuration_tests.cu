#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/configuration_derivative_cases.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/small_rotation_case.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

// A revolute (limited to [-1.25, 1.5]) -> SO(3) -> SE(2) -> SE(3) chain, a batch of 7 pairs of
// configurations and velocities with the scalar integrate/difference/interpolate/distance/zero/
// neutral results, and device buffers for the batched configuration functions.
template <class T> struct ConfigurationBatch
{
    static constexpr int batch_size = 7;
    static constexpr T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);

    articulus::Model<T> model;
    int nq;
    int nv;
    std::size_t q_count;
    std::size_t v_count;
    std::vector<T> q_from;
    std::vector<T> q_to;
    std::vector<T> v;
    std::vector<T> expected;
    std::vector<T> expected_difference;
    std::vector<T> expected_interpolation;
    std::vector<T> expected_zero;
    std::vector<T> expected_neutral;
    std::vector<T> expected_distance;
    articulus::cuda::DeviceModel<T> device_model;
    articulus::cuda::Batch<T> device_batch;
    T* d_q_from = nullptr;
    T* d_q_to = nullptr;
    T* d_v = nullptr;
    T* d_q_output = nullptr;
    T* d_difference = nullptr;
    T* d_distance = nullptr;
    T* d_random = nullptr;
    std::uint8_t* d_valid = nullptr;

    ConfigurationBatch() :
        model(build_model()),
        nq(model.nq()),
        nv(model.nv()),
        q_count(static_cast<std::size_t>(nq) * batch_size),
        v_count(static_cast<std::size_t>(nv) * batch_size),
        device_model(model),
        device_batch(device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config())
    {
        q_from.resize(q_count);
        q_to.resize(q_count);
        v.resize(v_count);
        expected.resize(q_count);
        expected_difference.resize(v_count);
        expected_interpolation.resize(q_count);
        expected_zero.resize(nq);
        expected_neutral.resize(nq);
        expected_distance.resize(batch_size);

        articulus::zero(model, expected_zero.data());
        articulus::neutral(model, expected_neutral.data());
        for (int env = 0; env < batch_size; ++env) {
            T q_env[15] { };
            T v_env[13] { };
            const T scale = T(env + 1);
            q_env[0] = T(0.1) * scale;
            const auto ball_rotation = articulus::Quaternion<T>::exp(
                { T(0.02) * scale, -T(0.01) * scale, T(0.015) * scale });
            q_env[1] = ball_rotation.w;
            q_env[2] = ball_rotation.x;
            q_env[3] = ball_rotation.y;
            q_env[4] = ball_rotation.z;
            q_env[5] = T(0.03) * scale;
            q_env[6] = -T(0.02) * scale;
            q_env[7] = T(0.04) * scale;
            const auto free_rotation = articulus::Quaternion<T>::exp(
                { -T(0.01) * scale, T(0.015) * scale, T(0.02) * scale });
            q_env[8] = free_rotation.w;
            q_env[9] = free_rotation.x;
            q_env[10] = free_rotation.y;
            q_env[11] = free_rotation.z;
            q_env[12] = T(0.05) * scale;
            q_env[13] = -T(0.03) * scale;
            q_env[14] = T(0.02) * scale;
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_from[static_cast<std::size_t>(env) * nq + coordinate] = q_env[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_env[coordinate] = T(0.01) * (T(coordinate) - T(4)) + T(0.002) * scale;
                v[static_cast<std::size_t>(env) * nv + coordinate] = v_env[coordinate];
            }
            T q_to_env[15] { };
            articulus::integrate(model, q_env, v_env, T(0.025), q_to_env);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_to[static_cast<std::size_t>(env) * nq + coordinate] = q_to_env[coordinate];
            }
            T difference_env[13] { };
            articulus::difference(model, q_env, q_to_env, difference_env);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_difference[static_cast<std::size_t>(env) * nv + coordinate]
                    = difference_env[coordinate];
            }
            expected_distance[env] = articulus::distance(model, q_env, q_to_env);
            T interpolation_env[15] { };
            articulus::interpolate(model, q_env, q_to_env, T(0.5), interpolation_env);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expected_interpolation[static_cast<std::size_t>(env) * nq + coordinate]
                    = interpolation_env[coordinate];
            }
        }

        // Recompute the expected integrated configurations into the same layout
        // without relying on a temporary pointer with a non-contiguous stride.
        for (int env = 0; env < batch_size; ++env) {
            T q_env[15] { };
            T v_env[13] { };
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_env[coordinate] = q_from[static_cast<std::size_t>(env) * nq + coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_env[coordinate] = v[static_cast<std::size_t>(env) * nv + coordinate];
            }
            articulus::integrate(model, q_env, v_env, T(0.025), q_env);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expected[static_cast<std::size_t>(env) * nq + coordinate] = q_env[coordinate];
            }
        }
        d_q_from = articulus::cuda::detail::allocate<T>(q_count);
        d_q_to = articulus::cuda::detail::allocate<T>(q_count);
        d_v = articulus::cuda::detail::allocate<T>(v_count);
        d_q_output = articulus::cuda::detail::allocate<T>(q_count);
        d_difference = articulus::cuda::detail::allocate<T>(v_count);
        d_distance = articulus::cuda::detail::allocate<T>(batch_size);
        d_random = articulus::cuda::detail::allocate<T>(q_count);
        d_valid = articulus::cuda::detail::allocate<std::uint8_t>(batch_size);
        articulus::cuda::detail::copy_to_device(d_q_from, q_from.data(), q_count);
        articulus::cuda::detail::copy_to_device(d_q_to, q_to.data(), q_count);
        articulus::cuda::detail::copy_to_device(d_v, v.data(), v_count);
    }

    ~ConfigurationBatch()
    {
        cudaFree(d_q_from);
        cudaFree(d_q_to);
        cudaFree(d_v);
        cudaFree(d_q_output);
        cudaFree(d_difference);
        cudaFree(d_distance);
        cudaFree(d_random);
        cudaFree(d_valid);
    }

    ConfigurationBatch(const ConfigurationBatch&) = delete;
    ConfigurationBatch& operator=(const ConfigurationBatch&) = delete;

private:
    static articulus::Model<T> build_model()
    {
        articulus::Model<T> model;
        model.add_root();
        articulus::JointInfo<T> hinge_info;
        hinge_info.limits = { true, T(-1.25), T(1.5), false, T(0), false, T(0) };
        model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { }, hinge_info);
        model.add_body("ball", 1, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        model.add_body("planar", 2, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        model.add_body("free", 3, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        return model;
    }
};

// Batched integrate and interpolate against the scalar results.
template <class T> void test_cuda_integrate_and_interpolate()
{
    ConfigurationBatch<T> f;
    const T tolerance = ConfigurationBatch<T>::tolerance;
    const auto& expected = f.expected;
    const auto& expected_interpolation = f.expected_interpolation;
    const auto d_q_from = f.d_q_from;
    const auto d_q_to = f.d_q_to;
    const auto d_v = f.d_v;
    const auto d_q_output = f.d_q_output;
    const auto& device_model = f.device_model;
    auto& device_batch = f.device_batch;
    const auto q_count = f.q_count;
    articulus::cuda::integrate(device_model, device_batch, d_q_from, d_v, T(0.025), d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA integrate synchronization");
    std::vector<T> actual(q_count);
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA integrate output D2H");
    for (std::size_t index = 0; index < q_count; ++index) {
        expect_near(actual[index], expected[index], tolerance,
            "CUDA configuration integrate differs from CPU");
    }

    articulus::cuda::interpolate(device_model, device_batch, d_q_from, d_q_to, T(0.5), d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA interpolate synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA interpolate output D2H");
    for (std::size_t index = 0; index < q_count; ++index) {
        expect_near(actual[index], expected_interpolation[index], tolerance,
            "CUDA configuration interpolate differs from CPU");
    }
}

// Batched difference and distance against the scalar results.
template <class T> void test_cuda_difference_and_distance()
{
    ConfigurationBatch<T> f;
    constexpr int batch_size = ConfigurationBatch<T>::batch_size;
    const T tolerance = ConfigurationBatch<T>::tolerance;
    const auto& expected_difference = f.expected_difference;
    const auto& expected_distance = f.expected_distance;
    const auto d_q_from = f.d_q_from;
    const auto d_q_to = f.d_q_to;
    const auto d_difference = f.d_difference;
    const auto d_distance = f.d_distance;
    const auto& device_model = f.device_model;
    auto& device_batch = f.device_batch;
    const auto v_count = f.v_count;
    articulus::cuda::difference(device_model, device_batch, d_q_from, d_q_to, d_difference);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA difference synchronization");
    std::vector<T> actual_difference(v_count);
    articulus::cuda::detail::check(cudaMemcpy(actual_difference.data(), d_difference,
                                       v_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA difference output D2H");
    for (std::size_t index = 0; index < v_count; ++index) {
        expect_near(actual_difference[index], expected_difference[index], tolerance,
            "CUDA configuration difference differs from CPU");
    }

    articulus::cuda::distance(device_model, device_batch, d_q_from, d_q_to, d_distance);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA distance synchronization");
    std::vector<T> actual_distance(batch_size);
    articulus::cuda::detail::check(cudaMemcpy(actual_distance.data(), d_distance,
                                       batch_size * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA distance output D2H");
    for (int env = 0; env < batch_size; ++env) {
        expect_near(actual_distance[env], expected_distance[env], tolerance,
            "CUDA configuration distance differs from CPU");
    }
}

// Every lane of the batched zero and neutral configurations.
template <class T> void test_cuda_zero_and_neutral()
{
    ConfigurationBatch<T> f;
    constexpr int batch_size = ConfigurationBatch<T>::batch_size;
    const T tolerance = ConfigurationBatch<T>::tolerance;
    const auto& expected_zero = f.expected_zero;
    const auto& expected_neutral = f.expected_neutral;
    const auto d_q_output = f.d_q_output;
    const auto& device_model = f.device_model;
    auto& device_batch = f.device_batch;
    const auto nq = f.nq;
    const auto q_count = f.q_count;
    std::vector<T> actual(f.q_count);
    articulus::cuda::zero(device_model, device_batch, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA zero synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA zero output D2H");
    for (int env = 0; env < batch_size; ++env) {
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expect_near(actual[static_cast<std::size_t>(env) * nq + coordinate],
                expected_zero[coordinate], tolerance, "CUDA zero configuration differs from CPU");
        }
    }

    articulus::cuda::neutral(device_model, device_batch, d_q_output);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA neutral synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_q_output, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA neutral output D2H");
    for (int env = 0; env < batch_size; ++env) {
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            expect_near(actual[static_cast<std::size_t>(env) * nq + coordinate],
                expected_neutral[coordinate], tolerance,
                "CUDA neutral configuration differs from CPU");
        }
    }
}

// Batched random configurations are valid and within the scalar limits, and validity rejects a
// non-unit quaternion.
template <class T> void test_cuda_random_and_validity()
{
    ConfigurationBatch<T> f;
    constexpr int batch_size = ConfigurationBatch<T>::batch_size;
    const T tolerance = ConfigurationBatch<T>::tolerance;
    const auto d_random = f.d_random;
    const auto d_valid = f.d_valid;
    const auto& model = f.model;
    const auto& device_model = f.device_model;
    auto& device_batch = f.device_batch;
    const auto nq = f.nq;
    const auto q_count = f.q_count;
    std::vector<T> actual(f.q_count);
    articulus::cuda::random_configuration(
        device_model, device_batch, 0x12345678ULL, d_random, T(1));
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA random synchronization");
    articulus::cuda::detail::check(
        cudaMemcpy(actual.data(), d_random, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA random output D2H");
    for (int env = 0; env < batch_size; ++env) {
        T q_env[15] { };
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            q_env[coordinate] = actual[static_cast<std::size_t>(env) * nq + coordinate];
        }
        if (!articulus::is_configuration_valid(model, q_env, tolerance)) {
            throw std::runtime_error("CUDA random configuration is invalid");
        }
        if (q_env[0] < T(-1.25) || q_env[0] > T(1.5)) {
            throw std::runtime_error("CUDA random configuration violates scalar limits");
        }
    }
    articulus::cuda::is_configuration_valid(device_model, device_batch, d_random, d_valid);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA validity synchronization");
    std::vector<std::uint8_t> validity(batch_size);
    articulus::cuda::detail::check(cudaMemcpy(validity.data(), d_valid,
                                       batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost),
        "CUDA validity output D2H");
    for (std::uint8_t value : validity) {
        if (value != 1) {
            throw std::runtime_error("CUDA validity rejects a valid random configuration");
        }
    }
    std::vector<T> invalid_configuration = actual;
    invalid_configuration[1] = T(2);
    articulus::cuda::detail::copy_to_device(d_random, invalid_configuration.data(), q_count);
    articulus::cuda::is_configuration_valid(device_model, device_batch, d_random, d_valid);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA invalidity synchronization");
    articulus::cuda::detail::check(cudaMemcpy(validity.data(), d_valid,
                                       batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost),
        "CUDA invalidity output D2H");
    if (validity[0] != 0) {
        throw std::runtime_error("CUDA validity accepts an invalid quaternion");
    }
}

// The device SE(3)/SE(2) logarithms must be as accurate as the host ones (a few
// eps against a long-double reference). They share the scalar templates, so this
// also guards against the device math library reintroducing the 1 - cos(theta)
// cancellation (about 200 float eps near 1.7 degrees).
template <class T> void test_cuda_small_rotation_difference_accuracy()
{
    constexpr int batch = 70; // more than one block, not a multiple of a warp
    const articulus::Model<T> model = articulus_test::make_small_rotation_model<T>();
    const auto reference = articulus_test::make_small_rotation_case<T>(batch);
    const std::size_t q_count = reference.q_from.size();
    const std::size_t v_count = reference.reference.size();

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch, articulus::cuda::LaunchConfig::automatic_config());
    T* d_q_from = articulus::cuda::detail::allocate<T>(q_count);
    T* d_q_to = articulus::cuda::detail::allocate<T>(q_count);
    T* d_difference = articulus::cuda::detail::allocate<T>(v_count);
    articulus::cuda::detail::copy_to_device(d_q_from, reference.q_from.data(), q_count);
    articulus::cuda::detail::copy_to_device(d_q_to, reference.q_to.data(), q_count);
    articulus::cuda::difference(device_model, device_batch, d_q_from, d_q_to, d_difference);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA small-rotation difference");
    std::vector<T> difference(v_count);
    articulus::cuda::detail::check(
        cudaMemcpy(difference.data(), d_difference, v_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA small-rotation difference D2H");
    cudaFree(d_q_from);
    cudaFree(d_q_to);
    cudaFree(d_difference);
    articulus_test::expect_small_rotation_result(difference, reference, "CUDA difference()");
}

// Device integration shares the scalar joint code, so it must give the same
// quaternion coefficients (including the sign) as the long-double reference.
template <class T> void test_cuda_integrate_matches_reference()
{
    constexpr int batch = 70;
    const articulus::Model<T> model = articulus_test::make_small_rotation_model<T>();
    const auto reference = articulus_test::make_integrate_case<T>(batch);
    const std::size_t q_count = reference.q.size();
    const std::size_t v_count = reference.v.size();

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch, articulus::cuda::LaunchConfig::automatic_config());
    T* d_q = articulus::cuda::detail::allocate<T>(q_count);
    T* d_v = articulus::cuda::detail::allocate<T>(v_count);
    T* d_next = articulus::cuda::detail::allocate<T>(q_count);
    articulus::cuda::detail::copy_to_device(d_q, reference.q.data(), q_count);
    articulus::cuda::detail::copy_to_device(d_v, reference.v.data(), v_count);
    articulus::cuda::integrate(device_model, device_batch, d_q, d_v, reference.dt, d_next);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA integrate reference");
    std::vector<T> next(q_count);
    articulus::cuda::detail::check(
        cudaMemcpy(next.data(), d_next, q_count * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA integrate reference D2H");
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_next);
    articulus_test::expect_integrate_result(next, reference, "CUDA integrate()");
}

// The device JVPs, VJPs and dense Jacobians of integrate, difference and interpolate match the
// scalar ones robot by robot (one thread per robot through the same per-joint code), on more than
// one block of robots and a model with every joint type, a fixed and a mimic joint.
template <class T> void test_cuda_configuration_derivatives_match_scalar()
{
    namespace cd = articulus_test::configuration_derivatives;
    using Array = articulus_test::DeviceArray<T>;
    constexpr int robots = 70;
    const articulus::Model<T> model = cd::make_model<T>();
    const auto states = cd::make_states<T>(robots, 0xc0da5U);
    const auto r = cd::scalar_results(model, states);
    const int nq = model.nq();
    const int nv = model.nv();
    const T tolerance = std::is_same_v<T, float> ? T(5e-5) : T(1e-11);
    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, robots, articulus::cuda::LaunchConfig::automatic_config());
    const auto upload = [&](const std::vector<T>& rows, int dims) {
        (void)dims;
        return std::make_unique<Array>(rows);
    };
    const auto output = [&](int dims) {
        return std::make_unique<Array>(static_cast<std::size_t>(dims) * robots);
    };
    const auto expect_columns = [&](const Array& actual, const std::vector<T>& expected, int dims,
                                    const std::string& message) {
        (void)dims;
        const std::vector<T> rows = actual.download();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            expect_near(rows[i], expected[i], tolerance * (T(1) + std::abs(expected[i])),
                "CUDA " + message);
        }
    };
    const auto q_from = upload(states.q_from, nq), q_to = upload(states.q_to, nq),
               v = upload(states.v, nv), dq_from = upload(states.dq_from, nv),
               dq_to = upload(states.dq_to, nv), dv = upload(states.dv, nv),
               bar = upload(states.bar, nv);
    const auto q_next = output(nq), first = output(nv), second = output(nv),
               dense_first = output(nv * nv), dense_second = output(nv * nv), alpha_bar = output(1);
    namespace cu = articulus::cuda;

    cu::integrate_jvp(device_model, batch, q_from->data, v->data, T(cd::dt), dq_from->data,
        dv->data, q_next->data, first->data);
    expect_columns(*q_next, r.q_next, nq, "integrate_jvp value");
    expect_columns(*first, r.dq_next, nv, "integrate_jvp");
    cu::integrate_vjp(device_model, batch, q_from->data, v->data, T(cd::dt), bar->data, first->data,
        second->data);
    expect_columns(*first, r.integrate_q_bar, nv, "integrate_vjp q_bar");
    expect_columns(*second, r.integrate_v_bar, nv, "integrate_vjp v_bar");
    cu::integrate_derivatives(device_model, batch, q_from->data, v->data, T(cd::dt),
        dense_first->data, dense_second->data);
    expect_columns(*dense_first, r.dq_next_dq, nv * nv, "integrate_derivatives d/dq");
    expect_columns(*dense_second, r.dq_next_dv, nv * nv, "integrate_derivatives d/dv");

    cu::difference_jvp(device_model, batch, q_from->data, q_to->data, dq_from->data, dq_to->data,
        first->data, second->data);
    expect_columns(*first, r.difference, nv, "difference_jvp value");
    expect_columns(*second, r.ddifference, nv, "difference_jvp");
    cu::difference_vjp(
        device_model, batch, q_from->data, q_to->data, bar->data, first->data, second->data);
    expect_columns(*first, r.difference_from_bar, nv, "difference_vjp q_from_bar");
    expect_columns(*second, r.difference_to_bar, nv, "difference_vjp q_to_bar");
    cu::difference_derivatives(
        device_model, batch, q_from->data, q_to->data, dense_first->data, dense_second->data);
    expect_columns(*dense_first, r.dv_dq_from, nv * nv, "difference_derivatives d/dq_from");
    expect_columns(*dense_second, r.dv_dq_to, nv * nv, "difference_derivatives d/dq_to");

    cu::interpolate_jvp(device_model, batch, q_from->data, q_to->data, T(cd::alpha), dq_from->data,
        dq_to->data, T(cd::dalpha), q_next->data, first->data);
    expect_columns(*q_next, r.interpolated, nq, "interpolate_jvp value");
    expect_columns(*first, r.dinterpolated, nv, "interpolate_jvp");
    cu::interpolate_vjp(device_model, batch, q_from->data, q_to->data, T(cd::alpha), bar->data,
        first->data, second->data, alpha_bar->data);
    expect_columns(*first, r.interpolate_from_bar, nv, "interpolate_vjp q_from_bar");
    expect_columns(*second, r.interpolate_to_bar, nv, "interpolate_vjp q_to_bar");
    expect_columns(*alpha_bar, r.alpha_bar, 1, "interpolate_vjp alpha_bar");
    cu::interpolate_derivatives(device_model, batch, q_from->data, q_to->data, T(cd::alpha),
        dense_first->data, dense_second->data, first->data);
    expect_columns(*dense_first, r.dq_dq_from, nv * nv, "interpolate_derivatives d/dq_from");
    expect_columns(*dense_second, r.dq_dq_to, nv * nv, "interpolate_derivatives d/dq_to");
    expect_columns(*first, r.dq_dalpha, nv, "interpolate_derivatives d/dalpha");

    // The value outputs may be null.
    cu::difference_jvp(device_model, batch, q_from->data, q_to->data, dq_from->data, dq_to->data,
        static_cast<T*>(nullptr), second->data);
    expect_columns(*second, r.ddifference, nv, "difference_jvp without its value");
}

template <class T> void test_cuda_configuration_tangent_group()
{
    namespace cd = articulus_test::configuration_derivatives;
    namespace cu = articulus::cuda;
    using Array = articulus_test::DeviceArray<T>;
    const auto model = cd::make_model<T>();
    const int nq = model.nq(), nv = model.nv();
    const int robots = 5;
    const int k = 3;
    const auto primals = cd::make_states<T>(robots, 0x51a7U);
    const auto tangents = cd::make_states<T>(robots * k, 0x7a96U);

    cu::DeviceModel<T> device_model(model);
    cu::Batch<T> batch(device_model, robots);
    Array q_from(primals.q_from), q_to(primals.q_to), v(primals.v);
    Array dq_from(tangents.dq_from), dq_to(tangents.dq_to), dv(tangents.dv);
    Array q_out(static_cast<std::size_t>(robots) * nq);
    Array v_out(static_cast<std::size_t>(robots) * nv);
    Array tan_out(static_cast<std::size_t>(robots) * k * nv);

    const T tol = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
    const auto check_buf = [&](const Array& device, const std::vector<T>& expected,
                               const char* label) {
        const std::vector<T> actual = device.download();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(actual[i], expected[i], tol * (T(1) + std::abs(expected[i])), label);
        }
    };

    std::vector<T> ref_q_next(static_cast<std::size_t>(robots) * nq);
    std::vector<T> ref_dq_next(static_cast<std::size_t>(robots) * k * nv);
    std::vector<T> ref_diff(static_cast<std::size_t>(robots) * nv);
    std::vector<T> ref_ddiff(static_cast<std::size_t>(robots) * k * nv);
    std::vector<T> ref_interp(static_cast<std::size_t>(robots) * nq);
    std::vector<T> ref_dinterp(static_cast<std::size_t>(robots) * k * nv);
    for (int r = 0; r < robots; ++r) {
        const std::size_t q_off = static_cast<std::size_t>(r) * nq;
        const std::size_t v_off = static_cast<std::size_t>(r) * nv;
        const std::size_t t_off = static_cast<std::size_t>(r) * k * nv;
        articulus::integrate_jvp(model, primals.q_from.data() + q_off, primals.v.data() + v_off,
            T(cd::dt),
            articulus::TangentGroup<T>(k)
                .with_dq(tangents.dq_from.data() + t_off)
                .with_dv(tangents.dv.data() + t_off),
            ref_q_next.data() + q_off, ref_dq_next.data() + t_off);
        articulus::difference_jvp(model, primals.q_from.data() + q_off,
            primals.q_to.data() + q_off,
            articulus::TangentGroup<T>(k)
                .with_dq_from(tangents.dq_from.data() + t_off)
                .with_dq_to(tangents.dq_to.data() + t_off),
            ref_diff.data() + v_off, ref_ddiff.data() + t_off);
        articulus::interpolate_jvp(model, primals.q_from.data() + q_off,
            primals.q_to.data() + q_off, T(cd::alpha),
            articulus::TangentGroup<T>(k)
                .with_dq_from(tangents.dq_from.data() + t_off)
                .with_dq_to(tangents.dq_to.data() + t_off)
                .with_dalpha(T(cd::dalpha)),
            ref_interp.data() + q_off, ref_dinterp.data() + t_off);
    }

    cu::integrate_jvp(device_model, batch, q_from.data, v.data, T(cd::dt),
        cu::TangentGroup<T>(k).with_dq(dq_from.data).with_dv(dv.data), q_out.data, tan_out.data);
    check_buf(q_out, ref_q_next, "CUDA integrate_jvp group primal");
    check_buf(tan_out, ref_dq_next, "CUDA integrate_jvp group tangent");

    cu::difference_jvp(device_model, batch, q_from.data, q_to.data,
        cu::TangentGroup<T>(k).with_dq_from(dq_from.data).with_dq_to(dq_to.data), v_out.data,
        tan_out.data);
    check_buf(v_out, ref_diff, "CUDA difference_jvp group primal");
    check_buf(tan_out, ref_ddiff, "CUDA difference_jvp group tangent");

    cu::interpolate_jvp(device_model, batch, q_from.data, q_to.data, T(cd::alpha),
        cu::TangentGroup<T>(k)
            .with_dq_from(dq_from.data)
            .with_dq_to(dq_to.data)
            .with_dalpha(T(cd::dalpha)),
        q_out.data, tan_out.data);
    check_buf(q_out, ref_interp, "CUDA interpolate_jvp group primal");
    check_buf(tan_out, ref_dinterp, "CUDA interpolate_jvp group tangent");
}

articulus_test::TestCases cuda_configuration_cases()
{
    return {
        { "integrate_and_interpolate<float>",
            [] { test_cuda_integrate_and_interpolate<float>(); } },
        { "integrate_and_interpolate<double>",
            [] { test_cuda_integrate_and_interpolate<double>(); } },
        { "difference_and_distance<float>", [] { test_cuda_difference_and_distance<float>(); } },
        { "difference_and_distance<double>", [] { test_cuda_difference_and_distance<double>(); } },
        { "zero_and_neutral<float>", [] { test_cuda_zero_and_neutral<float>(); } },
        { "zero_and_neutral<double>", [] { test_cuda_zero_and_neutral<double>(); } },
        { "random_and_validity<float>", [] { test_cuda_random_and_validity<float>(); } },
        { "random_and_validity<double>", [] { test_cuda_random_and_validity<double>(); } },
        { "small_rotation_difference_accuracy<float>",
            [] { test_cuda_small_rotation_difference_accuracy<float>(); } },
        { "small_rotation_difference_accuracy<double>",
            [] { test_cuda_small_rotation_difference_accuracy<double>(); } },
        { "integrate_matches_reference<float>",
            [] { test_cuda_integrate_matches_reference<float>(); } },
        { "integrate_matches_reference<double>",
            [] { test_cuda_integrate_matches_reference<double>(); } },
        { "derivatives_match_scalar<float>",
            [] { test_cuda_configuration_derivatives_match_scalar<float>(); } },
        { "derivatives_match_scalar<double>",
            [] { test_cuda_configuration_derivatives_match_scalar<double>(); } },
        { "tangent_group<float>", [] { test_cuda_configuration_tangent_group<float>(); } },
        { "tangent_group<double>", [] { test_cuda_configuration_tangent_group<double>(); } },
    };
}
