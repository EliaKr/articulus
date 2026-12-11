#pragma once

// clang-format off
/**
 * @file inverse_mass_matvec.hpp
 * @brief CUDA batch inverse mass matrix applied to a vector, without assembling it.
 *
 * @details The scalar `articulus::inverse_mass_matvec` (@f$M(q)^{-1}x@f$ via `aba_jvp`'s
 * own matrix-free solve, with @f$\delta q=\delta v=0@f$ so no primal `aba`/`rnea` pass runs at
 * all) with one thread per robot.
 * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot with a
 * non-positive joint-space inertia gets NaN. Nothing is thrown.
 * @see articulus::inverse_mass_matvec
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void inverse_mass_matvec(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ for every environment in `batch`, given `x` uploaded
     * via `Batch::upload_dtau`.
     *
     * Reads uploaded `q` and `dtau` (== `x`), writes to `Batch::inverse_mass_matvec_z_device`.
     *
     * @layout Robot-major, like `inverse_mass_matrix`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only. Mimic
     * joints are supported through the same constraint-embedding cluster factorization
     * `inverse_mass_matrix` itself builds.
     * @see articulus::inverse_mass_matvec
     */
    // clang-format on
    template <class T> inline void inverse_mass_matvec(const DeviceModel<T>& model, Batch<T>& batch)
    {
        inverse_mass_matvec(model, batch, nullptr);
    }

    extern template void inverse_mass_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void inverse_mass_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
