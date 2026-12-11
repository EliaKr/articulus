#pragma once

// clang-format off
/**
 * @file contacts_jvp.hpp
 * @brief CUDA batch tangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations.
 */
// clang-format on

#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$ and its tangent along the uploaded `dq` and contact force tangents,
     * into device arrays laid out as `y`.
     */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* y, T* dy, cudaStream_t stream = nullptr);

    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterTangents<T>& param_tangents, T* y, T* dy, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The contact accelerations and their tangent along the uploaded `dq`, `dv`, `da`. */
    // clang-format on
    template <class T>
    void contact_acceleration_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* r, T* dr, cudaStream_t stream = nullptr);

    /** @brief Multi-tangent JVP of `contact_jacobian_transpose_matvec`. */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, const T* contact_force_tangents, T* y, T* dy,
        cudaStream_t stream = nullptr);

    /** @brief Multi-tangent JVP of `contact_acceleration`. */
    template <class T>
    void contact_acceleration_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* r, T* dr, cudaStream_t stream = nullptr);

    extern template void contact_jacobian_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const ParameterTangents<float>&, float*, float*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const ParameterTangents<double>&, double*, double*, cudaStream_t);
    extern template void contact_acceleration_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void contact_acceleration_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, const float*, float*, float*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, const double*, double*, double*, cudaStream_t);
    extern template void contact_acceleration_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void contact_acceleration_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);

} // namespace articulus::cuda
