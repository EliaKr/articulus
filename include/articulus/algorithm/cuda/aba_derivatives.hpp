#pragma once

// clang-format off
/**
 * @file aba_derivatives.hpp
 * @brief CUDA batch analytical ABA derivatives.
 *
 * @details Fused ABA + RNEA-derivative + Minv + chain rule per robot; the chain-rule kernel keeps
 * a register block of output rows for both matrices. Other results' validity flags are preserved.
 * @failure Gated by `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a failing robot's outputs are NaN.
 * @see articulus::aba_derivatives
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void aba_derivatives(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute dense @f$\partial a/\partial q@f$, @f$\partial a/\partial v@f$, and
     * @f$\partial a/\partial\tau=M^{-1}@f$ per environment.
     *
     * Evaluated at the batch's `q`, `v`, `tau` (and external forces); the primal accelerations are
     * also written, as `aba` would. Read with `Batch::download_aba_derivatives` or the `*_device`
     * accessors.
     *
     * It uses the batch's `dtau_dq` and `dtau_dv` arrays as scratch, so a previous
     * `rnea_derivatives` result, or the memory bound in their place (`Batch::bind`), is
     * overwritten.
     *
     * @math @f$\partial a/\partial x=-M^{-1}\,\partial\tau/\partial x\big|_{a=a^{*}}@f$ for
     * @f$x\in\{q,v\}@f$.
     * @layout Robot-major, dense: robot `r`'s row-major `nv x nv` block at `r * nv * nv`.
     */
    // clang-format on
    template <class T> inline void aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba_derivatives(model, batch, nullptr);
    }

    extern template void aba_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
