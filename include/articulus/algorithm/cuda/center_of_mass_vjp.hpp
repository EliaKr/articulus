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
        cudaStream_t stream = nullptr);

    /**
     * @brief Cotangents of the center-of-mass position and velocity of the uploaded `(q, v)`,
     * written to `Batch::rnea_vjp_q_bar_device` and `Batch::rnea_vjp_v_bar_device`.
     * Either `com_bar` or `velocity_bar` may be `nullptr`.
     */
    template <class T>
    void center_of_mass_velocity_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        const T* velocity_bar, cudaStream_t stream = nullptr);

    /**
     * @brief Cotangents of the center-of-mass position, velocity and classical acceleration of the
     * uploaded `(q, v, a)`, written to `Batch::rnea_vjp_{q,v,a}_bar_device`.
     * Any of `com_bar`, `velocity_bar`, `acceleration_bar` may be `nullptr`.
     */
    template <class T>
    void center_of_mass_acceleration_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* com_bar, const T* velocity_bar, const T* acceleration_bar,
        cudaStream_t stream = nullptr);

    /** @brief Its `q` cotangent, written to `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void center_of_mass_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* jacobian_bar, cudaStream_t stream = nullptr);

    extern template void center_of_mass_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void center_of_mass_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    extern template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    extern template void center_of_mass_velocity_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    extern template void center_of_mass_velocity_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    extern template void center_of_mass_acceleration_vjp<float>(const DeviceModel<float>&,
        Batch<float>&, const float*, const float*, const float*, cudaStream_t);
    extern template void center_of_mass_acceleration_vjp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, const double*, const double*, cudaStream_t);

} // namespace articulus::cuda
