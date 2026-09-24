#pragma once

/** @file rnea_derivatives.hpp @brief CUDA batch analytical RNEA derivatives. */

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    /**
     * @brief Compute dense \f$\partial \tau/\partial q\f$ and \f$\partial \tau/\partial v\f$ for every environment.
     */
    // dtau/dq and dtau/dv for every robot in the batch, at the batch's q, v
    // and a (and external forces, if set). Dense nv x nv per robot in the
    // usual entry-major, environment-fastest layout; read them with
    // Batch::download_rnea_derivatives or Batch::dtau_dq_device / dtau_dv_device.
    template <class T> inline void rnea_derivatives(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea_derivatives(model, batch, nullptr);
    }

    extern template void rnea_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
