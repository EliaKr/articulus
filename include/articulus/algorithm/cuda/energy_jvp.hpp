#pragma once

// clang-format off
/**
 * @file energy_jvp.hpp
 * @brief CUDA batch tangents: see `algorithm/energy_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/energy.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$g(q)@f$ into `tau_data` and its tangent along the batch's `dq_data` into `rnea_jvp_dtau_device`.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    template <class T>
    void generalized_gravity_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dg, cudaStream_t stream = nullptr);

    extern template void generalized_gravity_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void generalized_gravity_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void generalized_gravity_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void generalized_gravity_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
