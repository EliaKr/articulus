#pragma once

// clang-format off
/**
 * @file frame_kinematics_jvp.hpp
 * @brief CUDA batch tangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/cuda/frame_kinematics.hpp>

namespace articulus::cuda
{

    /**
     * @brief The tangents of `frame_kinematics` along the uploaded `dq`, `dv` and `da`.
     *
     * A pose's tangent is the frame's local twist, 6 entries per frame.
     */
    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, bool robot_major, cudaStream_t stream);

    /**
     * @brief A frame's local Jacobian and its tangent along the uploaded `dq`, on device arrays of
     * `array[(column * 6 + component) * batch_size + robot]`, or with `robot_major`,
     * `array[robot * nv * 6 + column * 6 + component]`. Must be zero-initialized; either may be
     * null.
     */
    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream);

    /** @brief A body's local Jacobian and its tangent, with the layout of `frame_jacobian_jvp`. */
    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream);

    extern template void body_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, int, float*, float*, bool, cudaStream_t);
    extern template void body_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, int, double*, double*, bool, cudaStream_t);
    extern template void frame_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, int, float*, float*, bool, cudaStream_t);
    extern template void frame_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, int, double*, double*, bool, cudaStream_t);
    extern template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, cudaStream_t);
    extern template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, cudaStream_t);

} // namespace articulus::cuda
