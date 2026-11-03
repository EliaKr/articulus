#pragma once

// clang-format off
/**
 * @file nonlinear_effects_jvp.hpp
 * @brief CUDA batch tangent of the nonlinear effects along @f$(\delta q,\delta v)@f$.
 */
// clang-format on

#include <articulus/algorithm/cuda/nonlinear_effects.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$h@f$ and its tangent along @f$(\delta q,\delta v)@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void nonlinear_effects_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    extern template void nonlinear_effects_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void nonlinear_effects_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
