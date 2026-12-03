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
     * cotangents on the frames' outputs, 6 entries per frame, with `velocity_bar` and
     * `acceleration_bar` expressed in `reference`.
     */
    template <class T>
    void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, cudaStream_t stream)
    {
        frame_kinematics_vjp(model, batch, frames, pose_bar, velocity_bar, acceleration_bar,
            ReferenceFrame::Local, stream);
    }

    /** @brief The `q` cotangent of a frame's Jacobian in `reference`, written to
     * `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const T* jacobian_bar, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const T* jacobian_bar, cudaStream_t stream)
    {
        frame_jacobian_vjp(model, batch, frame, jacobian_bar, ReferenceFrame::Local, stream);
    }

    /** @brief The `q` cotangent of several frames' Jacobians in `reference` in one support pass,
     * written to `Batch::rnea_vjp_q_bar_device`; layout
     * `jacobian_bar[((robot * frame_count + f) * nv + column) * 6 + component]`. */
    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* jacobian_bar, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* jacobian_bar, cudaStream_t stream)
    {
        frame_jacobian_vjp(model, batch, frames, jacobian_bar, ReferenceFrame::Local, stream);
    }

    /** @brief The `q` cotangent of a body's Jacobian in `reference`, written to
     * `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const T* jacobian_bar, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const T* jacobian_bar, cudaStream_t stream)
    {
        body_jacobian_vjp(model, batch, body, jacobian_bar, ReferenceFrame::Local, stream);
    }

    /** @brief The `q` cotangent of several bodies' Jacobians in `reference` in one support pass,
     * written to `Batch::rnea_vjp_q_bar_device`; layout
     * `jacobian_bar[((robot * body_count + b) * nv + column) * 6 + component]`. */
    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, const T* jacobian_bar, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    inline void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, const T* jacobian_bar, cudaStream_t stream)
    {
        body_jacobian_vjp(model, batch, bodies, jacobian_bar, ReferenceFrame::Local, stream);
    }

    extern template void body_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const double*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, ReferenceFrame, cudaStream_t);
    extern template void frame_kinematics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, const float*, const float*, ReferenceFrame,
        cudaStream_t);
    extern template void frame_kinematics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, const double*, const double*, ReferenceFrame,
        cudaStream_t);

} // namespace articulus::cuda
