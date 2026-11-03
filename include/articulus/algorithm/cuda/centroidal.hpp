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
     * @brief @f$h=A_Gv@f$ and its tangent along @f$(\delta q,\delta v)@f$, closed form.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh,
        bool robot_major, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=A_Gx@f$ and its tangent along @f$(\delta q,\delta x)@f$: @f$\dot A_G(q,\delta q)x+A_G\delta x@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh,
        bool robot_major, cudaStream_t stream = nullptr);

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
     * @brief @f$y=A_G^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta f)@f$: @f$\dot A_G(q,\delta q)^{\mathsf T}f+A_G^{\mathsf T}\delta f@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* f, const T* df, bool robot_major, cudaStream_t stream = nullptr);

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
     * @brief @f$\dot h@f$ and its tangent along @f$(\delta q,\delta v,\delta a)@f$, closed form through RNEA's tangents.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* dh,
        T* ddh, bool robot_major, cudaStream_t stream = nullptr);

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
     * @brief @f$h=\dot A_G(q,v)x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$, second order in @f$q@f$ with no second-order tensor.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        T* h, T* dh, bool robot_major, cudaStream_t stream = nullptr);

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
     * @brief @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta v,\delta f)@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, const T* df, bool robot_major, cudaStream_t stream = nullptr);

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

    /** @brief See `articulus::centroidal_dynamics_derivatives`, on device arrays. */
    template <class T>
    void centroidal_dynamics_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T* dh_dq,
        T* dhdot_dq, T* dhdot_dv, T* dhdot_da, bool robot_major, cudaStream_t stream);

    template <class T>
    inline void centroidal_dynamics_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da, bool robot_major)
    {
        centroidal_dynamics_derivatives(
            model, batch, dh_dq, dhdot_dq, dhdot_dv, dhdot_da, robot_major, nullptr);
    }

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
     * @brief See `articulus::centroidal_map_time_variation_jvp`, at the batch's `q` and `v` along its
     * `dq_data` and `dv_data`, into device arrays in the layout of `centroidal_map_columns` (`map_rate`
     * may be null).
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        T* map_rate, T* dmap_rate, bool robot_major, cudaStream_t stream = nullptr);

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
    extern template void centroidal_map_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void centroidal_map_columns<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_columns<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, double*, bool, cudaStream_t);
    extern template void centroidal_dynamics_derivatives<float>(const DeviceModel<float>&,
        Batch<float>&, float*, float*, float*, float*, bool, cudaStream_t);
    extern template void centroidal_dynamics_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, double*, double*, double*, double*, bool, cudaStream_t);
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
    extern template void centroidal_momentum_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, const double*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, bool,
        cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, bool, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, bool, cudaStream_t);

} // namespace articulus::cuda
