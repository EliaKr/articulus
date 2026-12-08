#pragma once

// clang-format off
/**
 * @file frame_kinematics_jvp.hpp
 * @brief CUDA batch tangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    /**
     * @brief The tangents of `frame_kinematics` along the uploaded `dq`, `dv` and `da`, with
     * optional primal outputs computed in the same pass and motions expressed in `reference`.
     *
     * A pose's tangent is the frame's local twist, 6 entries per frame.
     */
    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, T* pose, T* velocity, T* acceleration, ReferenceFrame reference,
        cudaStream_t stream);

    /** @brief Multi-tangent JVP of `frame_kinematics` along `tangents.count` directions per robot.
     */
    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const TangentGroup<T>& tangents, T* pose_tangent,
        T* velocity_tangent, T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
        ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, cudaStream_t stream)
    {
        frame_kinematics_jvp(model, batch, frames, pose_tangent, velocity_tangent,
            acceleration_tangent, static_cast<T*>(nullptr), static_cast<T*>(nullptr),
            static_cast<T*>(nullptr), ReferenceFrame::Local, stream);
    }

    /**
     * @brief A frame's Jacobian in `reference` and its tangent along the uploaded `dq`, on device
     * arrays of `array[(robot * nv + column) * 6 + component]`. Must be zero-initialized; either
     * may be null.
     */
    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        T* jacobian, T* jacobian_tangent, cudaStream_t stream)
    {
        frame_jacobian_jvp(
            model, batch, frame, jacobian, jacobian_tangent, ReferenceFrame::Local, stream);
    }

    /**
     * @brief Jacobians in `reference` and optional tangents of several frames in one support pass,
     * on device arrays of `array[((robot * frame_count + f) * nv + column) * 6 + component]`.
     * Zero-initialized by the call; either output may be null.
     */
    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    inline void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* jacobian, T* jacobian_tangent, cudaStream_t stream)
    {
        frame_jacobian_jvp(
            model, batch, frames, jacobian, jacobian_tangent, ReferenceFrame::Local, stream);
    }

    /** @brief A body's Jacobian in `reference` and its tangent, with the layout of
     * `frame_jacobian_jvp`. */
    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        T* jacobian, T* jacobian_tangent, cudaStream_t stream)
    {
        body_jacobian_jvp(
            model, batch, body, jacobian, jacobian_tangent, ReferenceFrame::Local, stream);
    }

    /**
     * @brief Jacobians in `reference` and optional tangents of several bodies in one support pass,
     * on device arrays of `array[((robot * body_count + b) * nv + column) * 6 + component]`.
     * Zero-initialized by the call; either output may be null.
     */
    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const TangentGroup<T>& tangents, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream);

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, const TangentGroup<T>& tangents, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream);

    template <class T>
    inline void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* jacobian, T* jacobian_tangent, cudaStream_t stream)
    {
        body_jacobian_jvp(
            model, batch, bodies, jacobian, jacobian_tangent, ReferenceFrame::Local, stream);
    }

    extern template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        float*, float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        double*, double*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        float*, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        double*, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, ReferenceFrame, cudaStream_t);
    /** @brief Dense derivatives of frame spatial velocity in `(q, v)` for one or more frames.
     * Output matrices use `((robot * frame_count + f) * nv + col) * 6 + component`, zeroed by the
     * call.
     */
    template <class T>
    void frame_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* dv_dq, T* dv_dv, T* velocity, ReferenceFrame reference,
        cudaStream_t stream);

    /** @brief Dense derivatives of frame spatial acceleration in `(q, v, a)` for one or more
     * frames. Output matrices use `((robot * frame_count + f) * nv + col) * 6 + component`, zeroed
     * by the call.
     */
    template <class T>
    void frame_acceleration_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* da_dq, T* da_dv, T* da_da, T* acceleration,
        ReferenceFrame reference, cudaStream_t stream);

    extern template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, float*, float*, float*, ReferenceFrame,
        cudaStream_t);
    extern template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, double*, double*, double*,
        ReferenceFrame, cudaStream_t);
    extern template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, float*, float*, float*,
        float*, ReferenceFrame, cudaStream_t);
    extern template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, double*, double*,
        double*, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        const TangentGroup<float>&, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const TangentGroup<double>&, double*, double*, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, ReferenceFrame,
        cudaStream_t);
    extern template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, ReferenceFrame,
        cudaStream_t);
    extern template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        const TangentGroup<float>&, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const TangentGroup<double>&, double*, double*, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, ReferenceFrame,
        cudaStream_t);
    extern template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, ReferenceFrame,
        cudaStream_t);

    extern template void frame_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, ReferenceFrame, cudaStream_t);
    extern template void frame_velocity_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, const std::vector<int>&, double*, double*, double*, ReferenceFrame,
        cudaStream_t);
    extern template void frame_acceleration_derivatives<float>(const DeviceModel<float>&,
        Batch<float>&, const std::vector<int>&, float*, float*, float*, float*, ReferenceFrame,
        cudaStream_t);
    extern template void frame_acceleration_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, const std::vector<int>&, double*, double*, double*, double*, ReferenceFrame,
        cudaStream_t);

} // namespace articulus::cuda
