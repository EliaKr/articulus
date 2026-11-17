#pragma once

// clang-format off
/**
 * @file contacts.hpp
 * @brief CUDA batch contact Jacobian, @f$J_c^{\mathsf T}\lambda@f$ and contact accelerations; their tangents and
 * cotangents are in `contacts_jvp.hpp` and `contacts_vjp.hpp`.
 *
 * The same quantities and conventions as the scalar `algorithm/contacts.hpp`, one robot per thread, for the contact set
 * attached with `Batch::upload_contacts` and the forces of `Batch::upload_contact_forces`. Contact arrays are
 * robot-major, `array[robot * force_dimension + entry]`, on the device.
 *
 * @guide{math,Section "Contacts"}
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief The stacked contact Jacobian of the batch's contact set at the uploaded `q`, into a device array
     * `Jc[(robot * nv + column) * force_dimension + row]`.
     */
    // clang-format on
    template <class T>
    void contact_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, T* Jc, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief @f$y=J_c^{\mathsf T}\lambda@f$ of the uploaded contact forces, into a device array `y[robot * nv + coordinate]`. */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, T* y, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The contact accelerations (see `articulus::contact_acceleration`) at the uploaded `q`, `v`, `a`, into `r[robot * force_dimension + entry]`. */
    // clang-format on
    template <class T>
    void contact_acceleration(
        const DeviceModel<T>& model, Batch<T>& batch, T* r, cudaStream_t stream = nullptr);

    extern template void contact_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void contact_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void contact_jacobian_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void contact_acceleration<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void contact_acceleration<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
