#pragma once

// clang-format off
/**
 * @file jacobian_time_derivative.hpp
 * @brief CUDA batch time derivatives of the body and frame geometric Jacobians.
 *
 * Same conventions as the scalar `algorithm/jacobian_time_derivative.hpp`, one robot per thread.
 * The state comes from the batch (`q` and `v`); the result stays on the device and is read
 * back with `Batch::download_jacobian_time_derivative`, column-major and environment-fastest
 * like `download_jacobian` (`out[(6 * column + row) * batch + robot]`). Cached body poses and
 * velocities are reused when valid.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // Compute and cache the time derivative of every joint's world-expressed column (the
    // counterpart of `compute_jacobians`, which it builds when the joint Jacobian cache is not
    // valid), from the batch's `q` and `v`. Later `body_`/`frame_jacobian_time_derivative` and
    // `center_of_mass_jacobian_time_derivative` calls reuse the cache while the poses and
    // velocities are unchanged.
    template <class T>
    void compute_jacobians_time_derivative(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T>
    inline void compute_jacobians_time_derivative(const DeviceModel<T>& model, Batch<T>& batch)
    {
        compute_jacobians_time_derivative(model, batch, nullptr);
    }

    template <class T>
    void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch, int body,
        ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        int body, ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_jacobian_time_derivative(model, batch, body, reference, nullptr);
    }

    template <class T>
    void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian_time_derivative(model, batch, frame, reference, nullptr);
    }

    extern template void compute_jacobians_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void compute_jacobians_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void body_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
