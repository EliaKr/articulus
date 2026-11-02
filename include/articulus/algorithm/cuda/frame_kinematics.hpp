#pragma once

// clang-format off
/**
 * @file frame_kinematics.hpp
 * @brief CUDA batch frame poses, velocities and accelerations, and their JVPs and VJPs.
 *
 * @details The scalar `articulus::frame_kinematics`, `frame_kinematics_jvp` and
 * `frame_kinematics_vjp` with one thread per robot, on device arrays. Frame arrays hold 12 entries
 * per pose (rotation row-major, then translation) and 6 per motion (angular first), at
 * `array[(index * entries + entry) * batch_size + robot]`, or with `robot_major`,
 * `array[robot * frames.size() * entries + index * entries + entry]`. Passing a null array skips
 * that quantity.
 * @see articulus::frame_kinematics
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

#include <vector>

namespace articulus::cuda
{

    /** @brief Frame poses, velocities and accelerations from the uploaded `q`, `v` and `a`. */
    template <class T>
    void frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose, T* velocity, T* acceleration, bool robot_major,
        cudaStream_t stream);

    /**
     * @brief Their tangents along the uploaded `dq`, `dv` and `da`.
     *
     * A pose's tangent is the frame's local twist, 6 entries per frame.
     */
    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, bool robot_major, cudaStream_t stream);

    /**
     * @brief Cotangents of the uploaded `q`, `v` and `a`, written to
     * `Batch::rnea_vjp_q_bar_device`, `rnea_vjp_v_bar_device` and `rnea_vjp_a_bar_device`, from
     * cotangents on the frames' outputs, 6 entries per frame.
     */
    template <class T>
    void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, bool robot_major, cudaStream_t stream);

    /**
     * @brief The `q` cotangent of the center of mass of the uploaded `q`, written to
     * `Batch::rnea_vjp_q_bar_device`, from a device array `com_bar`, 3 entries per robot.
     */
    template <class T>
    void center_of_mass_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        bool robot_major, cudaStream_t stream);

    extern template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

    extern template void frame_kinematics<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, cudaStream_t);
    extern template void frame_kinematics<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, cudaStream_t);
    extern template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, cudaStream_t);
    extern template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, cudaStream_t);
    extern template void frame_kinematics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, const float*, const float*, bool, cudaStream_t);
    extern template void frame_kinematics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, const double*, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
