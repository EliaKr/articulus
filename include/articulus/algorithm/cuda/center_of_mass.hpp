#pragma once

// clang-format off
/**
 * @file center_of_mass.hpp
 * @brief CUDA batch center of mass, its Jacobian and their time derivative.
 *
 * Same quantities and conventions as the scalar `algorithm/center_of_mass.hpp`, one robot per
 * thread. The state comes from the
 * batch (`q`, and `v`, `a` where used); results stay on the device and are read back with
 * `Batch::download_center_of_mass*`.
 * Outputs are robot-major: vectors `out[robot * 3 + component]`, matrices column-major per robot
 * (`out[(robot * nv + column) * 3 + row]`).
 * Cached body poses/velocities/accelerations are reused when valid.
 *
 * The tangents are in `center_of_mass_jvp.hpp` and the cotangents in `center_of_mass_vjp.hpp`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // Center of mass; `level` 0 computes the position, 1 adds the velocity (needs `v`),
    // 2 adds the classical acceleration (needs `a`).
    template <class T>
    void center_of_mass(
        const DeviceModel<T>& model, Batch<T>& batch, int level, cudaStream_t stream);

    template <class T> inline void center_of_mass(const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass(model, batch, 0, nullptr);
    }

    template <class T>
    inline void center_of_mass_velocity(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr)
    {
        center_of_mass(model, batch, 1, stream);
    }

    template <class T>
    inline void center_of_mass_acceleration(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr)
    {
        center_of_mass(model, batch, 2, stream);
    }

    template <class T>
    void center_of_mass_jacobian(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T>
    inline void center_of_mass_jacobian(const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass_jacobian(model, batch, nullptr);
    }

    template <class T>
    void center_of_mass_jacobian_time_derivative(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T>
    inline void center_of_mass_jacobian_time_derivative(
        const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass_jacobian_time_derivative(model, batch, nullptr);
    }

    extern template void center_of_mass<float>(
        const DeviceModel<float>&, Batch<float>&, int, cudaStream_t);
    extern template void center_of_mass<double>(
        const DeviceModel<double>&, Batch<double>&, int, cudaStream_t);
    extern template void center_of_mass_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void center_of_mass_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void center_of_mass_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void center_of_mass_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
