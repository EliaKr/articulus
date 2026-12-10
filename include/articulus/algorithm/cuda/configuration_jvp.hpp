#pragma once

// clang-format off
/**
 * @file configuration_jvp.hpp
 * @brief CUDA batch forward-mode (Jacobian-vector product) companions to `integrate`,
 * `difference` and `interpolate`: see `articulus/algorithm/configuration_jvp.hpp`.
 *
 * @details The scalar maps on every robot of the batch, one thread per robot through the same
 * per-joint code (`articulus::detail::algorithm_core`). Arrays are device pointers of the caller
 * in the batch layout, `q[robot * nq + coordinate]`, tangents of a configuration in the
 * tangent layout of `v`; `dt`, `alpha` and `dalpha` are shared by the batch. Tangent inputs and
 * the value outputs (`q_next`, `v`, `q`) may be null (zero, not computed), and outputs may alias
 * the matching inputs. The calls are asynchronous on `stream`.
 */
// clang-format on

#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /** @brief `integrate(q, v, dt)` and its tangent along `(dq, dv)` for every robot. */
    // clang-format on
    template <class T>
    void integrate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const T* dq, const T* dv, T* q_next, T* dq_next, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief `difference(q_from, q_to)` and its tangent along `(dq_from, dq_to)` for every robot. */
    // clang-format on
    template <class T>
    void difference_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv,
        cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief `interpolate(q_from, q_to, alpha)` and its tangent along `(dq_from, dq_to, dalpha)`. */
    // clang-format on
    template <class T>
    void interpolate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq,
        cudaStream_t stream = nullptr);

    /**
     * @brief Multi-tangent `integrate_jvp` for `tangents.count` directions per robot.
     *
     * `q_next` has `(batch, nq)` entries (nullable); `dq_next` has `(batch * count, nv)` entries.
     */
    template <class T>
    void integrate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* dq_next, cudaStream_t stream = nullptr);

    /**
     * @brief Multi-tangent `difference_jvp` for `tangents.count` directions per robot.
     *
     * Uses `tangents.dq_from` and `tangents.dq_to`; `v` has `(batch, nv)` entries (nullable) and
     * `dv` has `(batch * count, nv)` entries.
     */
    template <class T>
    void difference_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const TangentGroup<T>& tangents, T* v, T* dv,
        cudaStream_t stream = nullptr);

    /**
     * @brief Multi-tangent `interpolate_jvp` for `tangents.count` directions per robot.
     *
     * Uses `tangents.dq_from`, `tangents.dq_to`, and `tangents.dalpha`; `q` has `(batch, nq)`
     * entries (nullable) and `dq` has `(batch * count, nv)` entries.
     */
    template <class T>
    void interpolate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const TangentGroup<T>& tangents, T* q, T* dq,
        cudaStream_t stream = nullptr);

#define ARTICULUS_CUDA_CONFIGURATION_JVP_EXTERN(T)                                                 \
    extern template void integrate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, \
        const T*, const T*, T*, T*, cudaStream_t);                                                 \
    extern template void difference_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,   \
        const T*, const T*, T*, T*, cudaStream_t);                                                 \
    extern template void interpolate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,  \
        T, const T*, const T*, T, T*, T*, cudaStream_t);                                           \
    extern template void integrate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, \
        const TangentGroup<T>&, T*, T*, cudaStream_t);                                             \
    extern template void difference_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,   \
        const TangentGroup<T>&, T*, T*, cudaStream_t);                                             \
    extern template void interpolate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,  \
        T, const TangentGroup<T>&, T*, T*, cudaStream_t);
    ARTICULUS_CUDA_CONFIGURATION_JVP_EXTERN(float)
    ARTICULUS_CUDA_CONFIGURATION_JVP_EXTERN(double)
#undef ARTICULUS_CUDA_CONFIGURATION_JVP_EXTERN

} // namespace articulus::cuda
