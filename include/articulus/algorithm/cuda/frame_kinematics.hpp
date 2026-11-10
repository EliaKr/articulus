#pragma once

// clang-format off
/**
 * @file frame_kinematics.hpp
 * @brief CUDA batch frame poses, velocities and accelerations; their JVPs and VJPs, and those of frame and body
 * Jacobians, are in `frame_kinematics_jvp.hpp` and `frame_kinematics_vjp.hpp`.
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
        ReferenceFrame reference, cudaStream_t stream);

    /** @brief The motions in the frames' own axes (`ReferenceFrame::Local`). */
    template <class T>
    inline void frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose, T* velocity, T* acceleration, bool robot_major,
        cudaStream_t stream)
    {
        frame_kinematics(model, batch, frames, pose, velocity, acceleration, robot_major,
            ReferenceFrame::Local, stream);
    }

    extern template void frame_kinematics<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, ReferenceFrame, cudaStream_t);
    extern template void frame_kinematics<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
