#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief CUDA batch Coriolis matrix and its matrix-free products.
 *
 * Same quantities and conventions as the scalar `algorithm/coriolis.hpp`, one robot per thread.
 *
 * The tangents are in `coriolis_jvp.hpp` and the cotangents in `coriolis_vjp.hpp`.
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

} // namespace articulus::cuda
