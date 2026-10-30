#pragma once

// clang-format off
/**
 * @file inverse_mass_matrix.hpp
 * @brief CUDA batch inverse mass matrices.
 *
 * @details The three-pass articulated-body recursion of `articulus::inverse_mass_matrix` with one
 * thread per robot. The per-robot working matrices live in device scratch that is zero-initialized
 * and allocated on the first call.
 * @failure As `aba`: gated by `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; failed robots produce NaN.
 * @see articulus::inverse_mass_matrix
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute the joint-space inverse mass matrix @f$M(q)^{-1}@f$ for every environment.
     *
     * Position-only (like `crba`). Read with `Batch::download_inverse_mass_matrix` or
     * `Batch::inverse_mass_matrix_device`.
     *
     * @layout Entry-major, environment-fastest, symmetric, fully written.
     * @hint The first call allocates the scratch; call once before timing.
     */
    // clang-format on
    template <class T> inline void inverse_mass_matrix(const DeviceModel<T>& model, Batch<T>& batch)
    {
        inverse_mass_matrix(model, batch, nullptr);
    }

    extern template void inverse_mass_matrix<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void inverse_mass_matrix<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
