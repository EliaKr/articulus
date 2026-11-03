#pragma once

// clang-format off
/**
 * @file coriolis_jvp.hpp
 * @brief CUDA batch tangents: see `algorithm/coriolis_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/coriolis.hpp>

namespace articulus::cuda
{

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
     * @brief See `articulus::coriolis_matrix_jvp`, at the batch's `q` and `v` along its `dq_data` and
     * `dv_data`, into device arrays `(row * nv + column) * batch + robot`, or with `robot_major`
     * `robot * nv * nv + row * nv + column` (`C` may be null).
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* C, T* dC,
        bool robot_major, cudaStream_t stream = nullptr);

    extern template void coriolis_matrix_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void coriolis_matrix_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void coriolis_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void coriolis_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
