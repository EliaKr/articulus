#pragma once

// clang-format off
/**
 * @file centroidal_jvp.hpp
 * @brief CUDA batch tangents: see `algorithm/centroidal_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/centroidal.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief @f$h=A_Gv@f$ and its tangent along @f$(\delta q,\delta v)@f$, closed form.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=A_Gx@f$ and its tangent along @f$(\delta q,\delta x)@f$: @f$\dot A_G(q,\delta q)x+A_G\delta x@f$.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=A_G^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta f)@f$: @f$\dot A_G(q,\delta q)^{\mathsf T}f+A_G^{\mathsf T}\delta f@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* f, const T* df, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$\dot h@f$ and its tangent along @f$(\delta q,\delta v,\delta a)@f$, closed form through RNEA's tangents.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_momentum_time_variation_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* dh, T* ddh, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$h=\dot A_G(q,v)x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$, second order in @f$q@f$ with no second-order tensor.
     * The state is read from the batch (`a` holds `x`, and `da` holds `dx`). Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief @f$y=\dot A_G(q,v)^{\mathsf T}f@f$ and its tangent along @f$(\delta q,\delta v,\delta f)@f$.
     * The state is read from the batch. Coordinate
     * results go to `tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`.
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, const T* df, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::centroidal_map_time_variation_jvp`, at the batch's `q` and `v` along its
     * `dq_data` and `dv_data`, into device arrays in the layout of `centroidal_map_columns` (`map_rate`
     * may be null).
     */
    // clang-format on
    template <class T>
    void centroidal_map_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        T* map_rate, T* dmap_rate, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief See `articulus::centroidal_map_jvp`, at the batch's `q` along the uploaded `dq`: the map
     * and its tangent in the layout of `centroidal_map_columns`, the inertia and its tangent as its
     * `inertia`; any output may be null.
     */
    // clang-format on
    template <class T>
    void centroidal_map_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* map, T* map_tangent,
        T* inertia, T* inertia_tangent, cudaStream_t stream);

    template <class T>
    inline void centroidal_map_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* map,
        T* map_tangent, T* inertia, T* inertia_tangent)
    {
        centroidal_map_jvp(model, batch, map, map_tangent, inertia, inertia_tangent, nullptr);
    }

    extern template void centroidal_map_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, float*, cudaStream_t);
    extern template void centroidal_map_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        double*, double*, double*, double*, cudaStream_t);
    extern template void centroidal_map_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_momentum_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);

    template <class T>
    void centroidal_momentum_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* f, const TangentGroup<T>& tangents, T* dy, cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_momentum_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dh, T* ddh, cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, const TangentGroup<T>& tangents, T* dy,
        cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* map, T* map_tangent, T* inertia, T* inertia_tangent,
        cudaStream_t stream = nullptr);

    template <class T>
    void centroidal_map_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* map_rate, T* dmap_rate, cudaStream_t stream = nullptr);

    extern template void centroidal_momentum_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const float*, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, const TangentGroup<double>&, double*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_time_variation_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const TangentGroup<double>&, double*, double*,
        cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const TangentGroup<float>&, float*,
        cudaStream_t);
    extern template void centroidal_map_time_variation_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const TangentGroup<double>&,
        double*, cudaStream_t);
    extern template void centroidal_map_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, float*, float*, cudaStream_t);
    extern template void centroidal_map_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, double*, double*, cudaStream_t);
    extern template void centroidal_map_time_variation_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_map_time_variation_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);

} // namespace articulus::cuda
