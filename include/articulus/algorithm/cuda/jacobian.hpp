#pragma once

// clang-format off
/**
 * @file jacobian.hpp
 * @brief CUDA batch body/frame geometric Jacobians.
 *
 * @details
 * @math
 * Same equations as the scalar/SIMD Jacobians (`articulus::body_jacobian`,
 * `articulus::simd::body_jacobian`): for a target body or frame @f$T@f$,
 * @f[ {}^{T}V_T=J_T(q)\,v, \qquad {}^{T}J_{T,k}={}^{T}X_j\;{}^{j}S_k @f]
 * for a coordinate @f$k@f$ of the joint body @f$j@f$ on the target's support path;
 * columns off the support path are zero.
 *
 * @frames
 * `ReferenceFrame::Local`, `LocalWorldAligned`, and `World` have the same meaning as the
 * scalar/SIMD Jacobians: `Local` keeps target axes and origin; `LocalWorldAligned` rotates to
 * world axes but keeps the target origin; `World` additionally moves the linear part to the
 * world origin.
 *
 * @impl
 * `compute_jacobians` launches one kernel that computes and caches a world-expressed
 * motion-subspace block per joint; a later `body_jacobian`/`frame_jacobian` call then
 * transforms only the requested support path, matching the scalar and SIMD implementations.
 * Without a prior `compute_jacobians` call, a target query with already-cached body poses
 * still walks only the support path; a target query without cached poses launches the
 * support-path kinematics first. Results stay on the device; fetch them with
 * `Batch::download_jacobian` or the `Batch::jacobian_device()` pointer.
 *
 * @layout Robot-major, each robot's Jacobian column-major: `output[(robot * nv + column) * 6 + row]`.
 *
 * @failure
 * Argument, model/batch, index, and launch-configuration checks run synchronously before
 * kernel launch; an unknown `ReferenceFrame` or out-of-range body/frame index throws
 * `std::invalid_argument`/`std::out_of_range` from the host wrapper. Kernel execution itself
 * is asynchronous with respect to the host; synchronize the stream/device before reading
 * results.
 *
 * @see articulus::body_jacobian, articulus::simd::body_jacobian
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void compute_jacobians(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void body_jacobian(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);
    template <class T>
    void frame_jacobian(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute the body Jacobian of `body` on the default stream.
     * @layout See the file-level `@layout`.
     * @impl Convenience overload equivalent to `body_jacobian(model, batch, body,
     * ReferenceFrame::Local, nullptr)`.
     */
    // clang-format on
    template <class T>
    inline void body_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int body)
    {
        body_jacobian(model, batch, body, ReferenceFrame::Local, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute the body Jacobian of `body` in the given reference frame, on the default
     * stream.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T>
    inline void body_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, int body, ReferenceFrame reference)
    {
        body_jacobian(model, batch, body, reference, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute the frame Jacobian of `frame` on the default stream.
     * @layout See the file-level `@layout`.
     * @impl Convenience overload equivalent to `frame_jacobian(model, batch, frame,
     * ReferenceFrame::Local, nullptr)`.
     */
    // clang-format on
    template <class T>
    inline void frame_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int frame)
    {
        frame_jacobian(model, batch, frame, ReferenceFrame::Local, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute the frame Jacobian of `frame` in the given reference frame, on the default
     * stream.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T>
    inline void frame_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, int frame, ReferenceFrame reference)
    {
        frame_jacobian(model, batch, frame, reference, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute and cache one world-expressed motion-subspace block per joint, on the
     * default stream.
     * @impl A subsequent body/frame query transforms only the requested support path, matching
     * the scalar and SIMD implementations.
     * @complexity @f$O(N_b)@f$.
     */
    // clang-format on
    template <class T> inline void compute_jacobians(const DeviceModel<T>& model, Batch<T>& batch)
    {
        compute_jacobians(model, batch, nullptr);
    }

    extern template void compute_jacobians<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void compute_jacobians<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void body_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void body_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    extern template void frame_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
