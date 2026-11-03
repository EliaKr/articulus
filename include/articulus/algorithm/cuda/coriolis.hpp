#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief CUDA batch Coriolis matrix and its matrix-free products.
 *
 * Same quantities and conventions as the scalar `algorithm/coriolis.hpp`, one robot per thread.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief The dense Coriolis matrix at the batch's `q` and `v`, written to
     * `Batch::dtau_dq_device`, `(row * nv + column) * batch + robot`.
     */
    // clang-format on
    template <class T>
    void coriolis_matrix(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T> inline void coriolis_matrix(const DeviceModel<T>& model, Batch<T>& batch)
    {
        coriolis_matrix(model, batch, nullptr);
    }

    // clang-format off
    /**
     * @brief @f$y=C(q,v)x@f$ without forming @f$C@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=C(q,v)^{\mathsf T}x@f$ without forming @f$C@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v,x)@f$; @f$\bar x=C^{\mathsf T}\bar y@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`); `y_bar` from `vjp_tau_bar_data`. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and the cotangents of @f$\bar y@f$: since @f$\bar y\cdot C^{\mathsf T}x=x\cdot C\bar y@f$ this is `coriolis_matvec_vjp` with the two swapped, and @f$\bar x=C\bar y@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`); `y_bar` from `vjp_tau_bar_data`. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::coriolis_matrix_jvp`, at the batch's `q` and `v` along its `dq_data` and
     * `dv_data`, into device arrays `(row * nv + column) * batch + robot`, or with `robot_major`
     * `robot * nv * nv + row * nv + column` (`C` may be null).
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* C, T* dC,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::coriolis_matrix_vjp`, at the batch's `q` and `v`, for a device cotangent laid
     * out as in `coriolis_matrix_jvp`; @f$\bar q@f$ and @f$\bar v@f$ go to
     * `Batch::rnea_vjp_q_bar_device` and `rnea_vjp_v_bar_device`.
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* C_bar,
        bool robot_major, cudaStream_t stream = nullptr);

    extern template void coriolis_matrix_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void coriolis_matrix_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void coriolis_matrix_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void coriolis_matrix_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void coriolis_matrix<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_matrix<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
