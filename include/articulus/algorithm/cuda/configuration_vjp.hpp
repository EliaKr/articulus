#pragma once

// clang-format off
/**
 * @file configuration_vjp.hpp
 * @brief CUDA batch reverse-mode (vector-Jacobian product) companions to `integrate`,
 * `difference` and `interpolate`: see `articulus/algorithm/configuration_vjp.hpp`.
 *
 * @details Device arrays in the batch layout, cotangents of a configuration in the tangent layout
 * of `v`; `interpolate_vjp`'s `alpha_bar` holds one cotangent per robot (`batch_size` entries).
 * Tangent and cotangent inputs may be null (zero). The calls are asynchronous on `stream`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /** @brief The cotangents of `integrate(q, v, dt)`'s inputs for `q_next_bar` (`q` does not enter). */
    // clang-format on
    template <class T>
    void integrate_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const T* q_next_bar, T* q_bar, T* v_bar, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The cotangents of `difference(q_from, q_to)`'s inputs for `v_bar`. */
    // clang-format on
    template <class T>
    void difference_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The cotangents of `interpolate(q_from, q_to, alpha)`'s inputs for `q_bar`. */
    // clang-format on
    template <class T>
    void interpolate_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar,
        cudaStream_t stream = nullptr);

#define ARTICULUS_CUDA_CONFIGURATION_VJP_EXTERN(T)                                                 \
    extern template void integrate_vjp<T>(                                                         \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, const T*, T*, T*, cudaStream_t);  \
    extern template void difference_vjp<T>(                                                        \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, const T*, T*, T*, cudaStream_t);     \
    extern template void interpolate_vjp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,  \
        T, const T*, T*, T*, T*, cudaStream_t);
    ARTICULUS_CUDA_CONFIGURATION_VJP_EXTERN(float)
    ARTICULUS_CUDA_CONFIGURATION_VJP_EXTERN(double)
#undef ARTICULUS_CUDA_CONFIGURATION_VJP_EXTERN

} // namespace articulus::cuda
