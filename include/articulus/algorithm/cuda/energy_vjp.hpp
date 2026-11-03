#pragma once

// clang-format off
/**
 * @file energy_vjp.hpp
 * @brief CUDA batch cotangents: see `algorithm/energy_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/energy.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$g(q)@f$ into `tau_data` and the gradient of `vjp_tau_bar_data` . g into `rnea_vjp_q_bar_device`.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    extern template void generalized_gravity_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void generalized_gravity_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
