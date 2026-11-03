#pragma once

// clang-format off
/**
 * @file nonlinear_effects.hpp
 * @brief CUDA batch nonlinear effects; their JVP and VJP are in `nonlinear_effects_jvp.hpp` and
 * `nonlinear_effects_vjp.hpp`.
 *
 * Same quantities and conventions as the scalar `algorithm/nonlinear_effects.hpp`, one robot per
 * thread, with the batch's external forces, as `cuda::rnea`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief `articulus::nonlinear_effects` for every robot: RNEA at @f$a=0@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void nonlinear_effects(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    extern template void nonlinear_effects<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void nonlinear_effects<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
