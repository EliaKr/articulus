#pragma once

/** @file mass_matrix_inverse.hpp @brief CUDA batch inverse mass-matrix entry points. */

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    /** @brief Compute the joint-space inverse mass matrix \f$M(q)^{-1}\f$ for every environment. */
    // The joint-space mass matrix inverse for every robot, at the batch's q
    // (position-only, like crba). Read it with Batch::download_mass_matrix_inverse
    // or Batch::mass_matrix_inverse_device.
    template <class T> inline void mass_matrix_inverse(const DeviceModel<T>& model, Batch<T>& batch)
    {
        mass_matrix_inverse(model, batch, nullptr);
    }

    extern template void mass_matrix_inverse<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void mass_matrix_inverse<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
