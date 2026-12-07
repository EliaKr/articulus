#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief CUDA batch tangents: see `algorithm/center_of_mass_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    /**
     * @brief The center-of-mass Jacobian and its tangent along the uploaded `dq`, on device arrays
     * of `array[(robot * nv + column) * 3 + component]`. Must be zero-initialized; either may be
     * null.
     */
    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* jacobian,
        T* jacobian_tangent, cudaStream_t stream);

    /**
     * @brief The center of mass and its tangent @f$J_{com}(q)\,dq@f$ along the uploaded `dq`, in
     * `Batch::center_of_mass_device` and `center_of_mass_velocity_device`. The batch's cached
     * kinematics are invalidated, since its body velocities are then along `dq`.
     */
    template <class T>
    void center_of_mass_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T> inline void center_of_mass_jvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass_jvp(model, batch, nullptr);
    }

    template <class T>
    void center_of_mass_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* com, T* dcom, T* vel, T* dvel, T* acc, T* dacc,
        cudaStream_t stream = nullptr);

    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent,
        cudaStream_t stream = nullptr);

    extern template void center_of_mass_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void center_of_mass_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void center_of_mass_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, float*, float*, float*, float*, cudaStream_t);
    extern template void center_of_mass_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, double*, double*, double*, double*,
        cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);

} // namespace articulus::cuda
