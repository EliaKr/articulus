#pragma once

// clang-format off
/**
 * @file centroidal_derivatives.hpp
 * @brief CUDA batch dense derivatives: see `algorithm/centroidal_derivatives.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/centroidal.hpp>

namespace articulus::cuda
{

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

    extern template void centroidal_dynamics_derivatives<float>(const DeviceModel<float>&,
        Batch<float>&, float*, float*, float*, float*, bool, cudaStream_t);
    extern template void centroidal_dynamics_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, double*, double*, double*, double*, bool, cudaStream_t);

} // namespace articulus::cuda
