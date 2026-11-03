#pragma once

// clang-format off
/**
 * @file center_of_mass_vjp.hpp
 * @brief CUDA batch cotangents: see `algorithm/center_of_mass_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/center_of_mass.hpp>

namespace articulus::cuda
{

    /**
     * @brief The `q` cotangent of the center of mass of the uploaded `q`, written to
     * `Batch::rnea_vjp_q_bar_device`, from a device array `com_bar`, 3 entries per robot.
     */
    template <class T>
    void center_of_mass_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        bool robot_major, cudaStream_t stream);

    /** @brief Its `q` cotangent, written to `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void center_of_mass_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream);

    extern template void center_of_mass_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void center_of_mass_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
