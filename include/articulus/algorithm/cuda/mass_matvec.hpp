#pragma once

// clang-format off
/**
 * @file mass_matvec.hpp
 * @brief CUDA batch mass matrix applied to a vector, without assembling it.
 *
 * @details The scalar `articulus::mass_matvec` (@f$M(q)x@f$, never assembling @f$M@f$) with one
 * thread per robot.
 * @see articulus::mass_matvec
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void mass_matvec(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)x@f$ for every environment in `batch`, given `x` uploaded via
     * `Batch::upload_da`.
     *
     * Reads uploaded `q` and `da` (== `x`), writes to `Batch::mass_matvec_Mx_device`.
     *
     * @layout Robot-major, like `crba`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only (no `v`,
     * bias, gravity, or external-force state). Mimic joints are supported directly, no tree
     * expansion.
     * @see articulus::mass_matvec
     */
    // clang-format on
    template <class T> inline void mass_matvec(const DeviceModel<T>& model, Batch<T>& batch)
    {
        mass_matvec(model, batch, nullptr);
    }

    extern template void mass_matvec<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void mass_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
