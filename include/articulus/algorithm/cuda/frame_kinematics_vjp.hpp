#pragma once

// clang-format off
/**
 * @file frame_kinematics_vjp.hpp
 * @brief CUDA batch cotangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/cuda/frame_kinematics.hpp>

namespace articulus::cuda
{

    /**
     * @brief Cotangents of the uploaded `q`, `v` and `a`, written to
     * `Batch::rnea_vjp_q_bar_device`, `rnea_vjp_v_bar_device` and `rnea_vjp_a_bar_device`, from
     * cotangents on the frames' outputs, 6 entries per frame.
     */
    template <class T>
    void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, bool robot_major, cudaStream_t stream);

    /** @brief The `q` cotangent of a frame's local Jacobian, written to
     * `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream);

    /** @brief The `q` cotangent of a body's local Jacobian, written to
     * `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream);

    extern template void body_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, bool, cudaStream_t);
    extern template void body_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, int, const double*, bool, cudaStream_t);
    extern template void frame_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, bool, cudaStream_t);
    extern template void frame_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, int, const double*, bool, cudaStream_t);
    extern template void frame_kinematics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, const float*, const float*, bool, cudaStream_t);
    extern template void frame_kinematics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, const double*, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
