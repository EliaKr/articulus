#pragma once

// clang-format off
/**
 * @file layout.hpp
 * @brief CUDA batch-major <-> coordinate-major layout conversion.
 *
 * @details `Batch<T>`'s own buffers (`q_data()`, `v_data()`, ...) are coordinate-major,
 * environment-fastest: element (coord, env) lives at `coord * batch + env`, i.e. bit-identical to
 * a row-major `(dims, batch)` array. A framework tensor of shape `(batch, dims)` (PyTorch's
 * default layout) is row-major in the opposite axis order -- not a reinterpretation, a genuine
 * transpose. These two functions do that transpose entirely on the device (no host round trip),
 * one thread per (coord, env) pair.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    /**
     * @brief `dst[coord * batch + env] = src[env * dims + coord]`.
     *
     * A `(batch, dims)` row-major source (e.g. a PyTorch CUDA tensor) into `Batch`'s own
     * `(dims, batch)` coordinate-major layout.
     * @impl One thread per element, asynchronous on `stream`.
     */
    template <class T>
    void batch_major_to_coordinate_major(
        T* dst, const T* src, int dims, int batch, cudaStream_t stream);

    /**
     * @brief `dst[env * dims + coord] = src[coord * batch + env]`. The inverse of
     * `batch_major_to_coordinate_major`.
     */
    template <class T>
    void coordinate_major_to_batch_major(
        T* dst, const T* src, int dims, int batch, cudaStream_t stream);

    extern template void batch_major_to_coordinate_major<float>(
        float*, const float*, int, int, cudaStream_t);
    extern template void batch_major_to_coordinate_major<double>(
        double*, const double*, int, int, cudaStream_t);
    extern template void coordinate_major_to_batch_major<float>(
        float*, const float*, int, int, cudaStream_t);
    extern template void coordinate_major_to_batch_major<double>(
        double*, const double*, int, int, cudaStream_t);

} // namespace articulus::cuda
