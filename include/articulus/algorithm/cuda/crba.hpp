#pragma once

/** @file crba.hpp @brief CUDA batch dense mass-matrix entry points. */

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    /**
     * @brief Compute a dense \f$n_v\times n_v\f$ mass matrix for every environment.
     *
     * Results are read with `Batch::download_mass_matrix` in row-major,
     * environment-fastest layout.
     */
    // Dense nv x nv joint-space mass matrix M(q) for every robot in the
    // batch. Position-only, like the scalar and SIMD backends: CRBA does not
    // need v. Read the result with Batch::download_mass_matrix (row-major
    // per robot, environment-fastest across robots).
    template <class T> inline void crba(const DeviceModel<T>& model, Batch<T>& batch)
    {
        crba(model, batch, nullptr);
    }

    extern template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
