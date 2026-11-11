#pragma once

// clang-format off
/**
 * @file centroidal_vjp.hpp
 * @brief CUDA batch cotangents: see `algorithm/centroidal_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/centroidal.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$h=A_Gv@f$ and the cotangents of @f$\bar h@f$ (6 values): @f$\bar q@f$, and @f$\bar v=A_G^{\mathsf T}\bar h@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* h_bar, T* h,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=A_Gx@f$ and the cotangents of @f$\bar h@f$: @f$\bar q@f$, and @f$\bar x=A_G^{\mathsf T}\bar h@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* h_bar,
        T* h, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: @f$\bar q@f$, and @f$\bar f=A_G\bar y@f$ (6 values). This is `centroidal_map_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped.
     * The state is read from the batch; `y_bar` from `vjp_tau_bar_data`. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* f, T* f_bar, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$\dot h@f$ and the cotangents of @f$\bar{\dot h}@f$ (6 values) in @f$(q,v,a)@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* dh_bar, T* dh, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=\dot A_G(q,v)x@f$ and the cotangents of @f$\bar h@f$ (6 values) in @f$(q,v,x)@f$; @f$\bar x=\dot A_G^{\mathsf T}\bar h@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* h_bar, T* h, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=\dot A_G^{\mathsf T}f@f$ and the cotangents of @f$\bar y@f$: `centroidal_map_time_variation_matvec_vjp` with @f$f@f$ and @f$\bar y@f$ swapped, and @f$\bar f=\dot A_G\bar y@f$ (6 values).
     * The state is read from the batch; `y_bar` from `vjp_tau_bar_data`. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_vjp(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, T* f_bar, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::centroidal_map_vjp`, at the batch's `q`, for a device cotangent `map_bar` in
     * the layout of `centroidal_map_columns`; @f$\bar q@f$ goes to `Batch::rnea_vjp_q_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief As above with a device cotangent `inertia_bar` on the inertia at the center of mass, in
     * the layout of `centroidal_map_columns`'s `inertia`; either cotangent may be null.
     */
    // clang-format on
    template <class T>
    void centroidal_map_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar,
        const T* inertia_bar, bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::centroidal_map_time_variation_vjp`, at the batch's `q` and `v`, for a device
     * cotangent in the layout of `centroidal_map_columns`; @f$\bar q@f$ and @f$\bar v@f$ go to
     * `Batch::rnea_vjp_q_bar_device` and `rnea_vjp_v_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* map_rate_bar, bool robot_major, cudaStream_t stream = nullptr);

    extern template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, bool, cudaStream_t);
    extern template void centroidal_map_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, const double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void centroidal_momentum_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);

} // namespace articulus::cuda
