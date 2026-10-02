#pragma once

// clang-format off
/**
 * @file crba_mvp.hpp
 * @brief CUDA batch mass matrix applied to a vector, without assembling it.
 *
 * @details The scalar `articulus::crba_mvp` (@f$M(q)x@f$, never assembling @f$M@f$) with one
 * thread per robot.
 * @see articulus::crba_mvp
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)x@f$ for every environment in `batch`, given `x` uploaded via
     * `Batch::upload_da`.
     *
     * Reads uploaded `q` and `da` (== `x`), writes to `Batch::crba_mvp_Mx_device`.
     *
     * @layout Coordinate-major, environment-fastest, like `crba`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only (no `v`,
     * bias, gravity, or external-force state). Mimic joints are supported directly, no tree
     * expansion.
     * @see articulus::crba_mvp
     */
    // clang-format on
    template <class T> inline void crba_mvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        crba_mvp(model, batch, nullptr);
    }

    extern template void crba_mvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void crba_mvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
