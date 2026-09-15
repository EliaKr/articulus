#pragma once

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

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

    extern template void forward_kinematics<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void update_frames<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void update_frames<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void forward_frame_kinematics<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void forward_frame_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
