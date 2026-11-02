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
 * Vectors are component-major and environment-fastest (`out[component * batch + robot]`),
 * matrices column-major and environment-fastest (`out[(3 * column + row) * batch + robot]`).
 * Cached body poses/velocities/accelerations are reused when valid.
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
    inline void center_of_mass_velocity(const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass(model, batch, 1, nullptr);
    }

    template <class T>
    inline void center_of_mass_acceleration(const DeviceModel<T>& model, Batch<T>& batch)
    {
        center_of_mass(model, batch, 2, nullptr);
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

    /**
     * @brief The `q` cotangent of the center of mass of the uploaded `q`, written to
     * `Batch::rnea_vjp_q_bar_device`, from a device array `com_bar`, 3 entries per robot.
     */
    template <class T>
    void center_of_mass_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        bool robot_major, cudaStream_t stream);

    /**
     * @brief The center-of-mass Jacobian and its tangent along the uploaded `dq`, on device arrays
     * of `array[(column * 3 + component) * batch_size + robot]`, or with `robot_major`,
     * `array[robot * nv * 3 + column * 3 + component]`. Must be zero-initialized; either may be
     * null.
     */
    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream);

    /** @brief Its `q` cotangent, written to `Batch::rnea_vjp_q_bar_device`. */
    template <class T>
    void center_of_mass_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream);

    extern template void center_of_mass_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void center_of_mass_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void center_of_mass_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void center_of_mass_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

    extern template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
