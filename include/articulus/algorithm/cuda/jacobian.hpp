#pragma once

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T>
    inline void body_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int body)
    {
        body_jacobian(model, batch, body, ReferenceFrame::Local, nullptr);
    }

    template <class T>
    inline void body_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, int body, ReferenceFrame reference)
    {
        body_jacobian(model, batch, body, reference, nullptr);
    }

    template <class T>
    inline void frame_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int frame)
    {
        frame_jacobian(model, batch, frame, ReferenceFrame::Local, nullptr);
    }

    template <class T>
    inline void frame_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, int frame, ReferenceFrame reference)
    {
        frame_jacobian(model, batch, frame, reference, nullptr);
    }

    extern template void body_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
