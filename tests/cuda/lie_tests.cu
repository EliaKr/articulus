#include <articulus/cuda.hpp>

#include <articulus/manifold/se3.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

template <class T> void test_cuda_se3_exp()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> xi(static_cast<std::size_t>(6) * batch);
    std::vector<T> dxi(static_cast<std::size_t>(6) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(6) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 6; ++c) {
            xi[static_cast<std::size_t>(i) * 6 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dxi[static_cast<std::size_t>(i) * 6 + c] = T(0.05) * scale - T(0.02) * T(c);
            tau_bar[static_cast<std::size_t>(i) * 6 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    // Host reference, computed directly from the same (already ARTICULUS_HD) SE3<T> methods the
    // kernel calls -- this test checks the CUDA launch/packing plumbing, not the math itself
    // (that is already covered by tests/pinocchio/manifold_tests.cpp).
    std::vector<T> expected_pose(static_cast<std::size_t>(7) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(6) * batch);
    std::vector<T> expected_xi_bar(static_cast<std::size_t>(6) * batch);
    for (int i = 0; i < batch; ++i) {
        const articulus::Twist6<T> xi_i {
            { xi[static_cast<std::size_t>(i) * 6 + 0], xi[static_cast<std::size_t>(i) * 6 + 1],
                xi[static_cast<std::size_t>(i) * 6 + 2] },
            { xi[static_cast<std::size_t>(i) * 6 + 3], xi[static_cast<std::size_t>(i) * 6 + 4],
                xi[static_cast<std::size_t>(i) * 6 + 5] },
        };
        const articulus::Twist6<T> dxi_i {
            { dxi[static_cast<std::size_t>(i) * 6 + 0], dxi[static_cast<std::size_t>(i) * 6 + 1],
                dxi[static_cast<std::size_t>(i) * 6 + 2] },
            { dxi[static_cast<std::size_t>(i) * 6 + 3], dxi[static_cast<std::size_t>(i) * 6 + 4],
                dxi[static_cast<std::size_t>(i) * 6 + 5] },
        };
        const articulus::Twist6<T> tau_bar_i {
            { tau_bar[static_cast<std::size_t>(i) * 6 + 0],
                tau_bar[static_cast<std::size_t>(i) * 6 + 1],
                tau_bar[static_cast<std::size_t>(i) * 6 + 2] },
            { tau_bar[static_cast<std::size_t>(i) * 6 + 3],
                tau_bar[static_cast<std::size_t>(i) * 6 + 4],
                tau_bar[static_cast<std::size_t>(i) * 6 + 5] },
        };
        const auto pose = articulus::SE3<T>::exp(xi_i);
        const auto quaternion = pose.rotation.quaternion();
        expected_pose[static_cast<std::size_t>(i) * 7 + 0] = quaternion.w;
        expected_pose[static_cast<std::size_t>(i) * 7 + 1] = quaternion.x;
        expected_pose[static_cast<std::size_t>(i) * 7 + 2] = quaternion.y;
        expected_pose[static_cast<std::size_t>(i) * 7 + 3] = quaternion.z;
        expected_pose[static_cast<std::size_t>(i) * 7 + 4] = pose.translation.x;
        expected_pose[static_cast<std::size_t>(i) * 7 + 5] = pose.translation.y;
        expected_pose[static_cast<std::size_t>(i) * 7 + 6] = pose.translation.z;

        const auto dtau = articulus::SE3<T>::exp_right_jacobian_action(xi_i, dxi_i);
        expected_dtau[static_cast<std::size_t>(i) * 6 + 0] = dtau.angular.x;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 1] = dtau.angular.y;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 2] = dtau.angular.z;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 3] = dtau.linear.x;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 4] = dtau.linear.y;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 5] = dtau.linear.z;

        const auto xi_bar = articulus::SE3<T>::exp_right_jacobian_transpose_action(xi_i, tau_bar_i);
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 0] = xi_bar.angular.x;
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 1] = xi_bar.angular.y;
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 2] = xi_bar.angular.z;
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 3] = xi_bar.linear.x;
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 4] = xi_bar.linear.y;
        expected_xi_bar[static_cast<std::size_t>(i) * 6 + 5] = xi_bar.linear.z;
    }

    T* d_xi = articulus::cuda::detail::allocate<T>(xi.size());
    T* d_dxi = articulus::cuda::detail::allocate<T>(dxi.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_xi_bar = articulus::cuda::detail::allocate<T>(expected_xi_bar.size());
    articulus::cuda::detail::copy_to_device(d_xi, xi.data(), xi.size());
    articulus::cuda::detail::copy_to_device(d_dxi, dxi.data(), dxi.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::se3_exp(d_pose, d_xi, batch, nullptr);
    articulus::cuda::se3_exp_jvp(d_dtau, d_xi, d_dxi, batch, nullptr);
    articulus::cuda::se3_exp_vjp(d_xi_bar, d_xi, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA se3_exp synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_xi_bar(expected_xi_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_exp pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_exp_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_xi_bar.data(), d_xi_bar,
                                       actual_xi_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_exp_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(actual_pose[i], expected_pose[i], tolerance, "CUDA se3_exp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(
            actual_dtau[i], expected_dtau[i], tolerance, "CUDA se3_exp_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_xi_bar.size(); ++i) {
        expect_near(
            actual_xi_bar[i], expected_xi_bar[i], tolerance, "CUDA se3_exp_vjp differs from CPU");
    }
}

template <class T> void test_cuda_se3_gram_schmidt()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> z(static_cast<std::size_t>(9) * batch);
    std::vector<T> dz(static_cast<std::size_t>(9) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(6) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 9; ++c) {
            z[static_cast<std::size_t>(i) * 9 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dz[static_cast<std::size_t>(i) * 9 + c] = T(0.05) * scale - T(0.02) * T(c);
        }
        z[static_cast<std::size_t>(i) * 9 + 0] += T(2); // keep a, b away from collinearity
        z[static_cast<std::size_t>(i) * 9 + 3] += T(2);
        for (int c = 0; c < 6; ++c) {
            tau_bar[static_cast<std::size_t>(i) * 6 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    std::vector<T> expected_pose(static_cast<std::size_t>(7) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(6) * batch);
    std::vector<T> expected_z_bar(static_cast<std::size_t>(9) * batch);
    for (int i = 0; i < batch; ++i) {
        const auto unpack9 = [&](const std::vector<T>& v, int base) {
            return articulus::GramSchmidtTangent<T> {
                { v[static_cast<std::size_t>(base) + 0], v[static_cast<std::size_t>(base) + 1],
                    v[static_cast<std::size_t>(base) + 2] },
                { v[static_cast<std::size_t>(base) + 3], v[static_cast<std::size_t>(base) + 4],
                    v[static_cast<std::size_t>(base) + 5] },
                { v[static_cast<std::size_t>(base) + 6], v[static_cast<std::size_t>(base) + 7],
                    v[static_cast<std::size_t>(base) + 8] },
            };
        };
        const auto unpack6 = [&](const std::vector<T>& v, int base) {
            return articulus::Twist6<T> {
                { v[static_cast<std::size_t>(base) + 0], v[static_cast<std::size_t>(base) + 1],
                    v[static_cast<std::size_t>(base) + 2] },
                { v[static_cast<std::size_t>(base) + 3], v[static_cast<std::size_t>(base) + 4],
                    v[static_cast<std::size_t>(base) + 5] },
            };
        };
        const auto z_i = unpack9(z, i * 9);
        const auto dz_i = unpack9(dz, i * 9);
        const auto tau_bar_i = unpack6(tau_bar, i * 6);

        const auto pose = articulus::SE3<T>::from_gram_schmidt(z_i);
        const auto quaternion = pose.rotation.quaternion();
        expected_pose[static_cast<std::size_t>(i) * 7 + 0] = quaternion.w;
        expected_pose[static_cast<std::size_t>(i) * 7 + 1] = quaternion.x;
        expected_pose[static_cast<std::size_t>(i) * 7 + 2] = quaternion.y;
        expected_pose[static_cast<std::size_t>(i) * 7 + 3] = quaternion.z;
        expected_pose[static_cast<std::size_t>(i) * 7 + 4] = pose.translation.x;
        expected_pose[static_cast<std::size_t>(i) * 7 + 5] = pose.translation.y;
        expected_pose[static_cast<std::size_t>(i) * 7 + 6] = pose.translation.z;

        const auto dtau = articulus::SE3<T>::from_gram_schmidt_jvp(z_i, dz_i);
        expected_dtau[static_cast<std::size_t>(i) * 6 + 0] = dtau.angular.x;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 1] = dtau.angular.y;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 2] = dtau.angular.z;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 3] = dtau.linear.x;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 4] = dtau.linear.y;
        expected_dtau[static_cast<std::size_t>(i) * 6 + 5] = dtau.linear.z;

        const auto z_bar = articulus::SE3<T>::from_gram_schmidt_vjp(z_i, tau_bar_i);
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 0] = z_bar.a.x;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 1] = z_bar.a.y;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 2] = z_bar.a.z;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 3] = z_bar.b.x;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 4] = z_bar.b.y;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 5] = z_bar.b.z;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 6] = z_bar.t.x;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 7] = z_bar.t.y;
        expected_z_bar[static_cast<std::size_t>(i) * 9 + 8] = z_bar.t.z;
    }

    T* d_z = articulus::cuda::detail::allocate<T>(z.size());
    T* d_dz = articulus::cuda::detail::allocate<T>(dz.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_z_bar = articulus::cuda::detail::allocate<T>(expected_z_bar.size());
    articulus::cuda::detail::copy_to_device(d_z, z.data(), z.size());
    articulus::cuda::detail::copy_to_device(d_dz, dz.data(), dz.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::se3_gram_schmidt(d_pose, d_z, batch, nullptr);
    articulus::cuda::se3_gram_schmidt_jvp(d_dtau, d_z, d_dz, batch, nullptr);
    articulus::cuda::se3_gram_schmidt_vjp(d_z_bar, d_z, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA se3_gram_schmidt synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_z_bar(expected_z_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_gram_schmidt pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_gram_schmidt_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_z_bar.data(), d_z_bar,
                                       actual_z_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se3_gram_schmidt_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(
            actual_pose[i], expected_pose[i], tolerance, "CUDA se3_gram_schmidt differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(actual_dtau[i], expected_dtau[i], tolerance,
            "CUDA se3_gram_schmidt_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_z_bar.size(); ++i) {
        expect_near(actual_z_bar[i], expected_z_bar[i], tolerance,
            "CUDA se3_gram_schmidt_vjp differs from CPU");
    }
}

template <class T> void test_cuda_so3_exp()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> xi(static_cast<std::size_t>(3) * batch);
    std::vector<T> dxi(static_cast<std::size_t>(3) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 3; ++c) {
            xi[static_cast<std::size_t>(i) * 3 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dxi[static_cast<std::size_t>(i) * 3 + c] = T(0.05) * scale - T(0.02) * T(c);
            tau_bar[static_cast<std::size_t>(i) * 3 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    std::vector<T> expected_pose(static_cast<std::size_t>(4) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_xi_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const articulus::Vec3<T> xi_i { xi[static_cast<std::size_t>(i) * 3 + 0],
            xi[static_cast<std::size_t>(i) * 3 + 1], xi[static_cast<std::size_t>(i) * 3 + 2] };
        const articulus::Vec3<T> dxi_i { dxi[static_cast<std::size_t>(i) * 3 + 0],
            dxi[static_cast<std::size_t>(i) * 3 + 1], dxi[static_cast<std::size_t>(i) * 3 + 2] };
        const articulus::Vec3<T> tau_bar_i { tau_bar[static_cast<std::size_t>(i) * 3 + 0],
            tau_bar[static_cast<std::size_t>(i) * 3 + 1],
            tau_bar[static_cast<std::size_t>(i) * 3 + 2] };

        const auto pose = articulus::SO3<T>::exp(xi_i);
        const auto quaternion = pose.quaternion();
        expected_pose[static_cast<std::size_t>(i) * 4 + 0] = quaternion.w;
        expected_pose[static_cast<std::size_t>(i) * 4 + 1] = quaternion.x;
        expected_pose[static_cast<std::size_t>(i) * 4 + 2] = quaternion.y;
        expected_pose[static_cast<std::size_t>(i) * 4 + 3] = quaternion.z;

        const auto dtau = articulus::SO3<T>::exp_right_jacobian_action(xi_i, dxi_i);
        expected_dtau[static_cast<std::size_t>(i) * 3 + 0] = dtau.x;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 1] = dtau.y;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 2] = dtau.z;

        const auto xi_bar = articulus::SO3<T>::exp_right_jacobian_transpose_action(xi_i, tau_bar_i);
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 0] = xi_bar.x;
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 1] = xi_bar.y;
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 2] = xi_bar.z;
    }

    T* d_xi = articulus::cuda::detail::allocate<T>(xi.size());
    T* d_dxi = articulus::cuda::detail::allocate<T>(dxi.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_xi_bar = articulus::cuda::detail::allocate<T>(expected_xi_bar.size());
    articulus::cuda::detail::copy_to_device(d_xi, xi.data(), xi.size());
    articulus::cuda::detail::copy_to_device(d_dxi, dxi.data(), dxi.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::so3_exp(d_pose, d_xi, batch, nullptr);
    articulus::cuda::so3_exp_jvp(d_dtau, d_xi, d_dxi, batch, nullptr);
    articulus::cuda::so3_exp_vjp(d_xi_bar, d_xi, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA so3_exp synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_xi_bar(expected_xi_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_exp pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_exp_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_xi_bar.data(), d_xi_bar,
                                       actual_xi_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_exp_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(actual_pose[i], expected_pose[i], tolerance, "CUDA so3_exp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(
            actual_dtau[i], expected_dtau[i], tolerance, "CUDA so3_exp_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_xi_bar.size(); ++i) {
        expect_near(
            actual_xi_bar[i], expected_xi_bar[i], tolerance, "CUDA so3_exp_vjp differs from CPU");
    }
}

template <class T> void test_cuda_so3_gram_schmidt()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> z(static_cast<std::size_t>(6) * batch);
    std::vector<T> dz(static_cast<std::size_t>(6) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 6; ++c) {
            z[static_cast<std::size_t>(i) * 6 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dz[static_cast<std::size_t>(i) * 6 + c] = T(0.05) * scale - T(0.02) * T(c);
        }
        z[static_cast<std::size_t>(i) * 6 + 0] += T(2); // keep a, b away from collinearity
        z[static_cast<std::size_t>(i) * 6 + 3] += T(2);
        for (int c = 0; c < 3; ++c) {
            tau_bar[static_cast<std::size_t>(i) * 3 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    std::vector<T> expected_pose(static_cast<std::size_t>(4) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_z_bar(static_cast<std::size_t>(6) * batch);
    for (int i = 0; i < batch; ++i) {
        const auto unpack6 = [&](const std::vector<T>& v, int base) {
            return articulus::RotationGramSchmidtTangent<T> {
                { v[static_cast<std::size_t>(base) + 0], v[static_cast<std::size_t>(base) + 1],
                    v[static_cast<std::size_t>(base) + 2] },
                { v[static_cast<std::size_t>(base) + 3], v[static_cast<std::size_t>(base) + 4],
                    v[static_cast<std::size_t>(base) + 5] },
            };
        };
        const auto z_i = unpack6(z, i * 6);
        const auto dz_i = unpack6(dz, i * 6);
        const articulus::Vec3<T> tau_bar_i { tau_bar[static_cast<std::size_t>(i) * 3 + 0],
            tau_bar[static_cast<std::size_t>(i) * 3 + 1],
            tau_bar[static_cast<std::size_t>(i) * 3 + 2] };

        const auto pose = articulus::SO3<T>::from_gram_schmidt(z_i);
        const auto quaternion = pose.quaternion();
        expected_pose[static_cast<std::size_t>(i) * 4 + 0] = quaternion.w;
        expected_pose[static_cast<std::size_t>(i) * 4 + 1] = quaternion.x;
        expected_pose[static_cast<std::size_t>(i) * 4 + 2] = quaternion.y;
        expected_pose[static_cast<std::size_t>(i) * 4 + 3] = quaternion.z;

        const auto dtau = articulus::SO3<T>::from_gram_schmidt_jvp(z_i, dz_i);
        expected_dtau[static_cast<std::size_t>(i) * 3 + 0] = dtau.x;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 1] = dtau.y;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 2] = dtau.z;

        const auto z_bar = articulus::SO3<T>::from_gram_schmidt_vjp(z_i, tau_bar_i);
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 0] = z_bar.a.x;
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 1] = z_bar.a.y;
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 2] = z_bar.a.z;
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 3] = z_bar.b.x;
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 4] = z_bar.b.y;
        expected_z_bar[static_cast<std::size_t>(i) * 6 + 5] = z_bar.b.z;
    }

    T* d_z = articulus::cuda::detail::allocate<T>(z.size());
    T* d_dz = articulus::cuda::detail::allocate<T>(dz.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_z_bar = articulus::cuda::detail::allocate<T>(expected_z_bar.size());
    articulus::cuda::detail::copy_to_device(d_z, z.data(), z.size());
    articulus::cuda::detail::copy_to_device(d_dz, dz.data(), dz.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::so3_gram_schmidt(d_pose, d_z, batch, nullptr);
    articulus::cuda::so3_gram_schmidt_jvp(d_dtau, d_z, d_dz, batch, nullptr);
    articulus::cuda::so3_gram_schmidt_vjp(d_z_bar, d_z, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA so3_gram_schmidt synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_z_bar(expected_z_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_gram_schmidt pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_gram_schmidt_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_z_bar.data(), d_z_bar,
                                       actual_z_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA so3_gram_schmidt_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(
            actual_pose[i], expected_pose[i], tolerance, "CUDA so3_gram_schmidt differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(actual_dtau[i], expected_dtau[i], tolerance,
            "CUDA so3_gram_schmidt_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_z_bar.size(); ++i) {
        expect_near(actual_z_bar[i], expected_z_bar[i], tolerance,
            "CUDA so3_gram_schmidt_vjp differs from CPU");
    }
}

template <class T> void test_cuda_se2_exp()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> xi(static_cast<std::size_t>(3) * batch);
    std::vector<T> dxi(static_cast<std::size_t>(3) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 3; ++c) {
            xi[static_cast<std::size_t>(i) * 3 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dxi[static_cast<std::size_t>(i) * 3 + c] = T(0.05) * scale - T(0.02) * T(c);
            tau_bar[static_cast<std::size_t>(i) * 3 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    std::vector<T> expected_pose(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_xi_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const articulus::Twist3<T> xi_i { xi[static_cast<std::size_t>(i) * 3 + 0],
            { xi[static_cast<std::size_t>(i) * 3 + 1], xi[static_cast<std::size_t>(i) * 3 + 2] } };
        const articulus::Twist3<T> dxi_i { dxi[static_cast<std::size_t>(i) * 3 + 0],
            { dxi[static_cast<std::size_t>(i) * 3 + 1],
                dxi[static_cast<std::size_t>(i) * 3 + 2] } };
        const articulus::Twist3<T> tau_bar_i { tau_bar[static_cast<std::size_t>(i) * 3 + 0],
            { tau_bar[static_cast<std::size_t>(i) * 3 + 1],
                tau_bar[static_cast<std::size_t>(i) * 3 + 2] } };

        const auto pose = articulus::SE2<T>::exp(xi_i);
        expected_pose[static_cast<std::size_t>(i) * 3 + 0] = pose.rotation.angle;
        expected_pose[static_cast<std::size_t>(i) * 3 + 1] = pose.translation.x;
        expected_pose[static_cast<std::size_t>(i) * 3 + 2] = pose.translation.y;

        const auto dtau = articulus::SE2<T>::exp_right_jacobian_action(xi_i, dxi_i);
        expected_dtau[static_cast<std::size_t>(i) * 3 + 0] = dtau.angular;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 1] = dtau.linear.x;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 2] = dtau.linear.y;

        const auto xi_bar = articulus::SE2<T>::exp_right_jacobian_transpose_action(xi_i, tau_bar_i);
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 0] = xi_bar.angular;
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 1] = xi_bar.linear.x;
        expected_xi_bar[static_cast<std::size_t>(i) * 3 + 2] = xi_bar.linear.y;
    }

    T* d_xi = articulus::cuda::detail::allocate<T>(xi.size());
    T* d_dxi = articulus::cuda::detail::allocate<T>(dxi.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_xi_bar = articulus::cuda::detail::allocate<T>(expected_xi_bar.size());
    articulus::cuda::detail::copy_to_device(d_xi, xi.data(), xi.size());
    articulus::cuda::detail::copy_to_device(d_dxi, dxi.data(), dxi.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::se2_exp(d_pose, d_xi, batch, nullptr);
    articulus::cuda::se2_exp_jvp(d_dtau, d_xi, d_dxi, batch, nullptr);
    articulus::cuda::se2_exp_vjp(d_xi_bar, d_xi, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA se2_exp synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_xi_bar(expected_xi_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_exp pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_exp_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_xi_bar.data(), d_xi_bar,
                                       actual_xi_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_exp_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(actual_pose[i], expected_pose[i], tolerance, "CUDA se2_exp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(
            actual_dtau[i], expected_dtau[i], tolerance, "CUDA se2_exp_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_xi_bar.size(); ++i) {
        expect_near(
            actual_xi_bar[i], expected_xi_bar[i], tolerance, "CUDA se2_exp_vjp differs from CPU");
    }
}

template <class T> void test_cuda_se2_gram_schmidt()
{
    constexpr int batch = 7; // not a multiple of the 256-thread block size
    std::vector<T> z(static_cast<std::size_t>(4) * batch);
    std::vector<T> dz(static_cast<std::size_t>(4) * batch);
    std::vector<T> tau_bar(static_cast<std::size_t>(3) * batch);
    for (int i = 0; i < batch; ++i) {
        const T scale = T(i + 1);
        for (int c = 0; c < 4; ++c) {
            z[static_cast<std::size_t>(i) * 4 + c] = T(0.1) * scale * T(c + 1) - T(0.3);
            dz[static_cast<std::size_t>(i) * 4 + c] = T(0.05) * scale - T(0.02) * T(c);
        }
        z[static_cast<std::size_t>(i) * 4 + 0] += T(2); // keep a away from the zero-norm case
        for (int c = 0; c < 3; ++c) {
            tau_bar[static_cast<std::size_t>(i) * 3 + c] = T(0.2) - T(0.03) * scale * T(c + 1);
        }
    }

    std::vector<T> expected_pose(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_dtau(static_cast<std::size_t>(3) * batch);
    std::vector<T> expected_z_bar(static_cast<std::size_t>(4) * batch);
    for (int i = 0; i < batch; ++i) {
        const auto unpack4 = [&](const std::vector<T>& v, int base) {
            return articulus::PlanarGramSchmidtTangent<T> {
                { v[static_cast<std::size_t>(base) + 0], v[static_cast<std::size_t>(base) + 1] },
                { v[static_cast<std::size_t>(base) + 2], v[static_cast<std::size_t>(base) + 3] },
            };
        };
        const auto z_i = unpack4(z, i * 4);
        const auto dz_i = unpack4(dz, i * 4);
        const articulus::Twist3<T> tau_bar_i { tau_bar[static_cast<std::size_t>(i) * 3 + 0],
            { tau_bar[static_cast<std::size_t>(i) * 3 + 1],
                tau_bar[static_cast<std::size_t>(i) * 3 + 2] } };

        const auto pose = articulus::SE2<T>::from_gram_schmidt(z_i);
        expected_pose[static_cast<std::size_t>(i) * 3 + 0] = pose.rotation.angle;
        expected_pose[static_cast<std::size_t>(i) * 3 + 1] = pose.translation.x;
        expected_pose[static_cast<std::size_t>(i) * 3 + 2] = pose.translation.y;

        const auto dtau = articulus::SE2<T>::from_gram_schmidt_jvp(z_i, dz_i);
        expected_dtau[static_cast<std::size_t>(i) * 3 + 0] = dtau.angular;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 1] = dtau.linear.x;
        expected_dtau[static_cast<std::size_t>(i) * 3 + 2] = dtau.linear.y;

        const auto z_bar = articulus::SE2<T>::from_gram_schmidt_vjp(z_i, tau_bar_i);
        expected_z_bar[static_cast<std::size_t>(i) * 4 + 0] = z_bar.a.x;
        expected_z_bar[static_cast<std::size_t>(i) * 4 + 1] = z_bar.a.y;
        expected_z_bar[static_cast<std::size_t>(i) * 4 + 2] = z_bar.t.x;
        expected_z_bar[static_cast<std::size_t>(i) * 4 + 3] = z_bar.t.y;
    }

    T* d_z = articulus::cuda::detail::allocate<T>(z.size());
    T* d_dz = articulus::cuda::detail::allocate<T>(dz.size());
    T* d_tau_bar = articulus::cuda::detail::allocate<T>(tau_bar.size());
    T* d_pose = articulus::cuda::detail::allocate<T>(expected_pose.size());
    T* d_dtau = articulus::cuda::detail::allocate<T>(expected_dtau.size());
    T* d_z_bar = articulus::cuda::detail::allocate<T>(expected_z_bar.size());
    articulus::cuda::detail::copy_to_device(d_z, z.data(), z.size());
    articulus::cuda::detail::copy_to_device(d_dz, dz.data(), dz.size());
    articulus::cuda::detail::copy_to_device(d_tau_bar, tau_bar.data(), tau_bar.size());

    articulus::cuda::se2_gram_schmidt(d_pose, d_z, batch, nullptr);
    articulus::cuda::se2_gram_schmidt_jvp(d_dtau, d_z, d_dz, batch, nullptr);
    articulus::cuda::se2_gram_schmidt_vjp(d_z_bar, d_z, d_tau_bar, batch, nullptr);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA se2_gram_schmidt synchronization");

    std::vector<T> actual_pose(expected_pose.size());
    std::vector<T> actual_dtau(expected_dtau.size());
    std::vector<T> actual_z_bar(expected_z_bar.size());
    articulus::cuda::detail::check(cudaMemcpy(actual_pose.data(), d_pose,
                                       actual_pose.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_gram_schmidt pose D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_dtau.data(), d_dtau,
                                       actual_dtau.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_gram_schmidt_jvp D2H");
    articulus::cuda::detail::check(cudaMemcpy(actual_z_bar.data(), d_z_bar,
                                       actual_z_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA se2_gram_schmidt_vjp D2H");

    const T tolerance = std::is_same_v<T, float> ? T(3e-5) : T(3e-12);
    for (std::size_t i = 0; i < expected_pose.size(); ++i) {
        expect_near(
            actual_pose[i], expected_pose[i], tolerance, "CUDA se2_gram_schmidt differs from CPU");
    }
    for (std::size_t i = 0; i < expected_dtau.size(); ++i) {
        expect_near(actual_dtau[i], expected_dtau[i], tolerance,
            "CUDA se2_gram_schmidt_jvp differs from CPU");
    }
    for (std::size_t i = 0; i < expected_z_bar.size(); ++i) {
        expect_near(actual_z_bar[i], expected_z_bar[i], tolerance,
            "CUDA se2_gram_schmidt_vjp differs from CPU");
    }
}

articulus_test::TestCases cuda_lie_cases()
{
    return {
        { "se3_exp<float>", [] { test_cuda_se3_exp<float>(); } },
        { "se3_exp<double>", [] { test_cuda_se3_exp<double>(); } },
        { "se3_gram_schmidt<float>", [] { test_cuda_se3_gram_schmidt<float>(); } },
        { "se3_gram_schmidt<double>", [] { test_cuda_se3_gram_schmidt<double>(); } },
        { "so3_exp<float>", [] { test_cuda_so3_exp<float>(); } },
        { "so3_exp<double>", [] { test_cuda_so3_exp<double>(); } },
        { "so3_gram_schmidt<float>", [] { test_cuda_so3_gram_schmidt<float>(); } },
        { "so3_gram_schmidt<double>", [] { test_cuda_so3_gram_schmidt<double>(); } },
        { "se2_exp<float>", [] { test_cuda_se2_exp<float>(); } },
        { "se2_exp<double>", [] { test_cuda_se2_exp<double>(); } },
        { "se2_gram_schmidt<float>", [] { test_cuda_se2_gram_schmidt<float>(); } },
        { "se2_gram_schmidt<double>", [] { test_cuda_se2_gram_schmidt<double>(); } },
    };
}
