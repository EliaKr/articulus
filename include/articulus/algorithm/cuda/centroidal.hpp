#pragma once

// clang-format off
/**
 * @file centroidal.hpp
 * @brief CUDA batch centroidal dynamics, the centroidal map and their products.
 *
 * Same quantities and conventions as the scalar `algorithm/centroidal.hpp`, one robot per thread.
 * 6-vectors and `6 x nv` matrices are device arrays given by the caller:
 * `array[entry * batch + robot]` and `array[(column * 6 + entry) * batch + robot]`, or with
 * `robot_major`, `array[robot * 6 + entry]` and `array[robot * nv * 6 + column * 6 + entry]`.
 *
 * The tangents are in `centroidal_jvp.hpp`, the cotangents in `centroidal_vjp.hpp` and the dense derivatives in `centroidal_derivatives.hpp`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief The centroidal momentum @f$h=A_G(q)v@f$, 6 values, angular first.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum(const DeviceModel<T>& model, Batch<T>& batch, T* h, bool robot_major,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=A_G(q)x@f$ without forming @f$A_G@f$: the momentum of @f$x@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec(const DeviceModel<T>& model, Batch<T>& batch, T* h, bool robot_major,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=A_G(q)^{\mathsf T}f@f$ for a 6-value @f$f@f$, without forming @f$A_G@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec(const DeviceModel<T>& model, Batch<T>& batch, const T* f,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief The momentum @f$h@f$ and its time variation @f$\dot h=A_Ga+\dot A_Gv@f$, 6 values each, with no gravity.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation(const DeviceModel<T>& model, Batch<T>& batch, T* h,
        T* dh, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=\dot A_G(q,v)x@f$ without forming @f$\dot A_G@f$: the tangent in @f$q@f$ of the momentum of @f$x@f$ along @f$v@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec(const DeviceModel<T>& model, Batch<T>& batch, T* h,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ without forming @f$\dot A_G@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$A_G@f$, @f$\dot A_G(q,v)@f$ at the batch's `v`, and the composite inertia, on device
     * arrays; any may be null.
     */
    // clang-format on
    template <class T>
    void centroidal_map_columns(const DeviceModel<T>& model, Batch<T>& batch, T* map, T* map_rate,
        T* inertia, bool robot_major, cudaStream_t stream);

    template <class T>
    inline void centroidal_map_columns(const DeviceModel<T>& model, Batch<T>& batch, T* map,
        T* map_rate, T* inertia, bool robot_major)
    {
        centroidal_map_columns(model, batch, map, map_rate, inertia, robot_major, nullptr);
    }

    extern template void centroidal_map_columns<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_columns<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void centroidal_momentum<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    extern template void centroidal_map_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void centroidal_map_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
