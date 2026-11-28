#pragma once

// CUDA counterpart of algorithm/detail/centroidal_center.hpp: centroidal_momentum() keeping the
// center of mass and its velocity per robot, and a centroidal_momentum_vjp that starts from them
// (internal: articulus.torch calls the first in its forward and the second in its backward).

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda::detail
{

    // centroidal_momentum(), also writing (c, l / M) per robot into the device array `center`
    // (batch x 6, like h).
    template <class T>
    void centroidal_momentum_keep_center(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* center, cudaStream_t stream);

    // centroidal_momentum_vjp()'s cotangents (into the batch's, as centroidal_momentum_vjp) from
    // what centroidal_momentum_keep_center() left in `center` for the same q and v.
    template <class T>
    void centroidal_momentum_vjp_from_center(const DeviceModel<T>& model, Batch<T>& batch,
        const T* center, const T* h_bar, cudaStream_t stream);

    // centroidal_map_transpose_matvec(), also writing (c, (1 / M, 0, 0)) per robot into `center`
    // (batch x 6).
    template <class T>
    void centroidal_map_transpose_matvec_keep_center(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, T* center, cudaStream_t stream);

    // centroidal_map_transpose_matvec_vjp()'s q_bar (in batch.rnea_vjp_q_bar_device()) and f_bar
    // from what centroidal_map_transpose_matvec_keep_center() left in `center` for the same q.
    template <class T>
    void centroidal_map_transpose_matvec_vjp_from_center(const DeviceModel<T>& model,
        Batch<T>& batch, const T* center, const T* f, T* f_bar, cudaStream_t stream);

    extern template void centroidal_momentum_keep_center<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_keep_center<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_momentum_vjp_from_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    extern template void centroidal_momentum_vjp_from_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_keep_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_keep_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp_from_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    extern template void centroidal_map_transpose_matvec_vjp_from_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, double*,
        cudaStream_t);

} // namespace articulus::cuda::detail
