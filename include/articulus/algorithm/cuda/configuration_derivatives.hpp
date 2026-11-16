#pragma once

// clang-format off
/**
 * @file configuration_derivatives.hpp
 * @brief CUDA batch dense Jacobians of `integrate`, `difference` and `interpolate`: see
 * `articulus/algorithm/configuration_derivatives.hpp`.
 *
 * @details Device arrays in the batch layout. Matrices are @f$n_v\times n_v@f$, row-major per
 * robot like `rnea_derivatives`': entry @f$(r,c)@f$ of a robot at
 * `[(r * nv + c) * batch_size + robot]`; `dq_dalpha` is `(nv, batch_size)`. The calls are
 * asynchronous on `stream`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /** @brief @f$\partial q'/\partial q@f$ and @f$\partial q'/\partial v@f$ of `integrate` (`q` does not enter). */
    // clang-format on
    template <class T>
    void integrate_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v,
        T dt, T* dq_next_dq, T* dq_next_dv, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief @f$\partial v/\partial q_{\mathrm{from}}@f$ and @f$\partial v/\partial q_{\mathrm{to}}@f$ of `difference`. */
    // clang-format on
    template <class T>
    void difference_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T* dv_dq_from, T* dv_dq_to, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The Jacobians of `interpolate` with respect to `q_from`, `q_to` and `alpha`. */
    // clang-format on
    template <class T>
    void interpolate_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha,
        cudaStream_t stream = nullptr);

#define ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_EXTERN(T)                                         \
    extern template void integrate_derivatives<T>(                                                 \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, T*, cudaStream_t);            \
    extern template void difference_derivatives<T>(                                                \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, T*, cudaStream_t);               \
    extern template void interpolate_derivatives<T>(                                               \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, T*, T*, cudaStream_t);
    ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_EXTERN(float)
    ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_EXTERN(double)
#undef ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_EXTERN

} // namespace articulus::cuda
