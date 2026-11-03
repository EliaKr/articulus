#pragma once

// clang-format off
/**
 * @file nonlinear_effects_vjp.hpp
 * @brief CUDA batch cotangents of the nonlinear effects.
 */
// clang-format on

#include <articulus/algorithm/cuda/nonlinear_effects.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$h@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v)@f$.
     * The state is read from the batch; `y_bar` from `vjp_tau_bar_data`. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void nonlinear_effects_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    extern template void nonlinear_effects_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void nonlinear_effects_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
