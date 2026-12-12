#pragma once

// clang-format off
/** @file kinematics.hpp @brief CUDA batch kinematics and frame motion entry points. */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void forward_kinematics(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void update_frames(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void forward_frame_kinematics(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void forward_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void update_frame_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void frame_velocity(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);
    template <class T>
    void forward_frame_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void forward_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void update_frame_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void frame_acceleration(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);
    template <class T>
    void forward_frame_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> inline void forward_kinematics(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_kinematics(model, batch, nullptr);
    }

    template <class T> inline void update_frames(const DeviceModel<T>& model, Batch<T>& batch)
    {
        update_frames(model, batch, nullptr);
    }

    template <class T>
    inline void forward_frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_frame_kinematics(model, batch, nullptr);
    }

    template <class T> inline void forward_velocities(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_velocities(model, batch, nullptr);
    }

    template <class T>
    inline void update_frame_velocities(const DeviceModel<T>& model, Batch<T>& batch)
    {
        update_frame_velocities(model, batch, nullptr);
    }

    template <class T>
    inline void frame_velocity(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity(model, batch, frame, reference, nullptr);
    }

    template <class T>
    inline void forward_frame_velocities(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_frame_velocities(model, batch, nullptr);
    }

    template <class T>
    inline void forward_accelerations(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_accelerations(model, batch, nullptr);
    }

    template <class T>
    inline void update_frame_accelerations(const DeviceModel<T>& model, Batch<T>& batch)
    {
        update_frame_accelerations(model, batch, nullptr);
    }

    template <class T>
    inline void frame_acceleration(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration(model, batch, frame, reference, nullptr);
    }

    template <class T>
    inline void forward_frame_accelerations(const DeviceModel<T>& model, Batch<T>& batch)
    {
        forward_frame_accelerations(model, batch, nullptr);
    }

    extern template void forward_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void update_frame_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void update_frame_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void frame_velocity<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_velocity<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    extern template void forward_frame_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_frame_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void forward_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

    // clang-format off
    /**
     * @brief The body poses, velocities and accelerations the batch holds, those of the last
     * `forward_kinematics`, `forward_velocities` and `forward_accelerations`, into device arrays: 12
     * entries per pose (rotation row-major, then translation) and 6 per motion (angular first), the
     * motions expressed in `reference` (as `Batch::download_body_velocities` does), at
     * `array[(robot * num_bodies + body) * entries + entry]`. A null array is skipped.
     * @throws std::logic_error With runtime validation, when an array is asked for that the batch
     * has not computed.
     */
    // clang-format on
    template <class T>
    void body_states(const DeviceModel<T>& model, Batch<T>& batch, T* pose, T* velocity,
        T* acceleration, ReferenceFrame reference = ReferenceFrame::Local,
        cudaStream_t stream = nullptr);

    extern template void body_states<float>(const DeviceModel<float>&, Batch<float>&, float*,
        float*, float*, ReferenceFrame, cudaStream_t);
    extern template void body_states<double>(const DeviceModel<double>&, Batch<double>&, double*,
        double*, double*, ReferenceFrame, cudaStream_t);
    extern template void update_frame_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void update_frame_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void frame_acceleration<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_acceleration<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    extern template void forward_frame_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_frame_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
