#pragma once

// clang-format off
/**
 * @file jacobian_time_derivative.hpp
 * @brief CUDA batch time derivatives of the body and frame geometric Jacobians.
 *
 * Same conventions as the scalar `algorithm/jacobian_time_derivative.hpp`, one robot per thread.
 * The state comes from the batch (`q` and `v`); the result stays on the device and is read
 * back with `Batch::download_jacobian_time_derivative`, robot-major and column-major per robot
 * like `download_jacobian` (`out[(robot * nv + column) * 6 + row]`). Cached body poses and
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

    /**
     * @brief Time derivatives of several bodies' Jacobians in `reference` in one pass, on a device
     * array `output[((robot * body_count + b) * nv + column) * 6 + row]`. Reuses cached poses,
     * velocities, joint Jacobians and joint Jacobian rates when valid.
     */
    template <class T>
    void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* output, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* output, cudaStream_t stream)
    {
        body_jacobian_time_derivative(
            model, batch, bodies, output, ReferenceFrame::Local, stream);
    }

    template <class T>
    inline void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_jacobian_time_derivative(model, batch, bodies, output, reference, nullptr);
    }

    /**
     * @brief Time derivatives of several registered frames' Jacobians in `reference` in one pass,
     * layout `output[((robot * frame_count + f) * nv + column) * 6 + row]`.
     */
    template <class T>
    void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* output, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* output, cudaStream_t stream)
    {
        frame_jacobian_time_derivative(
            model, batch, frames, output, ReferenceFrame::Local, stream);
    }

    template <class T>
    inline void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian_time_derivative(model, batch, frames, output, reference, nullptr);
    }

    /**
     * @brief Dense velocity derivatives @f$\partial V/\partial q@f$ and @f$\partial V/\partial v@f$
     * of a body in `reference`, on device arrays `out[(robot * nv + column) * 6 + row]`. Either
     * output pointer may be null. Reuses cached poses, velocities and joint Jacobians when valid.
     */
    template <class T>
    void body_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int body, T* dv_dq,
        T* dv_dv, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int body,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_velocity_derivatives(model, batch, body, dv_dq, dv_dv, reference, nullptr);
    }

    /**
     * @brief Dense velocity derivatives @f$\partial V/\partial q@f$ and @f$\partial V/\partial v@f$
     * of a registered frame in `reference`, layout of `body_velocity_derivatives`.
     */
    template <class T>
    void frame_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        T* dv_dq, T* dv_dv, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity_derivatives(model, batch, frame, dv_dq, dv_dv, reference, nullptr);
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
    extern template void body_jacobian_time_derivative<float>(const DeviceModel<float>&,
        Batch<float>&, const std::vector<int>&, float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_time_derivative<double>(const DeviceModel<double>&,
        Batch<double>&, const std::vector<int>&, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_time_derivative<float>(const DeviceModel<float>&,
        Batch<float>&, const std::vector<int>&, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_time_derivative<double>(const DeviceModel<double>&,
        Batch<double>&, const std::vector<int>&, double*, ReferenceFrame, cudaStream_t);
    extern template void body_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&,
        int, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void body_velocity_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, int, double*, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&,
        int, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_velocity_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, int, double*, double*, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
