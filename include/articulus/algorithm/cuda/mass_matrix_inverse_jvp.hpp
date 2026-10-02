#pragma once

// clang-format off
/**
 * @file mass_matrix_inverse_jvp.hpp
 * @brief CUDA batch inverse mass matrix applied to a vector, without assembling it.
 *
 * @details The scalar `articulus::mass_matrix_inverse_jvp` (@f$M(q)^{-1}x@f$ via `aba_jvp`'s
 * own matrix-free solve, with @f$\delta q=\delta v=0@f$ so no primal `aba`/`rnea` pass runs at
 * all) with one thread per robot.
 * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot with a
 * non-positive joint-space inertia gets NaN. Nothing is thrown.
 * @see articulus::mass_matrix_inverse_jvp
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)^{-1}x@f$ for every environment in `batch`, given `x` uploaded
     * via `Batch::upload_dtau`.
     *
     * Reads uploaded `q` and `dtau` (== `x`), writes to `Batch::minv_jvp_Mx_device`.
     *
     * @layout Coordinate-major, environment-fastest, like `mass_matrix_inverse`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only. Mimic
     * joints are supported through the same constraint-embedding cluster factorization
     * `mass_matrix_inverse` itself builds.
     * @see articulus::mass_matrix_inverse_jvp
     */
    // clang-format on
    template <class T>
    inline void mass_matrix_inverse_jvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        mass_matrix_inverse_jvp(model, batch, nullptr);
    }

    extern template void mass_matrix_inverse_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void mass_matrix_inverse_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
