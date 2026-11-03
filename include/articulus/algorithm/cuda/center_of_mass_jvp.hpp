#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief CUDA batch tangents: see `algorithm/center_of_mass_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/center_of_mass.hpp>

namespace articulus::cuda
{

    /**
     * @brief The center-of-mass Jacobian and its tangent along the uploaded `dq`, on device arrays
     * of `array[(column * 3 + component) * batch_size + robot]`, or with `robot_major`,
     * `array[robot * nv * 3 + column * 3 + component]`. Must be zero-initialized; either may be
     * null.
     */
    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream);

    extern template void center_of_mass_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);

} // namespace articulus::cuda
