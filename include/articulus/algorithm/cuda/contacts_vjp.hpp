#pragma once

// clang-format off
/**
 * @file contacts_vjp.hpp
 * @brief CUDA batch cotangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations.
 */
// clang-format on

#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$, and the cotangents of @f$\bar y^{\mathsf T} y@f$ for the device array
     * `y_bar`: @f$\bar q@f$ in `Batch::rnea_vjp_q_bar_device`, @f$\bar\lambda@f$ in
     * `Batch::contact_force_bar_device`.
     */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* y_bar, T* y, cudaStream_t stream = nullptr);

    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* y_bar, T* y, ParameterCotangents<T> param_cotangents,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief The contact accelerations, and the cotangents of @f$\bar r^{\mathsf T} r@f$ for the device array `r_bar`
     * in `Batch::rnea_vjp_q_bar_device`, `rnea_vjp_v_bar_device` and `rnea_vjp_a_bar_device`.
     */
    // clang-format on
    template <class T>
    void contact_acceleration_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* r_bar,
        T* r, cudaStream_t stream = nullptr);

    extern template void contact_jacobian_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_vjp<float>(const DeviceModel<float>&,
        Batch<float>&, const float*, float*, ParameterCotangents<float>, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_vjp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, double*, ParameterCotangents<double>, cudaStream_t);
    extern template void contact_acceleration_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    extern template void contact_acceleration_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);

} // namespace articulus::cuda
