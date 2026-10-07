#include <articulus/cuda.hpp>

#include <articulus/manifold/se3.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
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
    articulus::cuda::detail::check(
        cudaMemcpy(actual_pose.data(), d_pose, actual_pose.size() * sizeof(T),
            cudaMemcpyDeviceToHost),
        "CUDA se3_exp pose D2H");
    articulus::cuda::detail::check(
        cudaMemcpy(actual_dtau.data(), d_dtau, actual_dtau.size() * sizeof(T),
            cudaMemcpyDeviceToHost),
        "CUDA se3_exp_jvp D2H");
    articulus::cuda::detail::check(
        cudaMemcpy(actual_xi_bar.data(), d_xi_bar, actual_xi_bar.size() * sizeof(T),
            cudaMemcpyDeviceToHost),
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

void run_cuda_manifold_tests()
{
    test_cuda_se3_exp<float>();
    test_cuda_se3_exp<double>();
}
