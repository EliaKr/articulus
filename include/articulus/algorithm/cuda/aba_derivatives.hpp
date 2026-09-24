#pragma once

/** @file aba_derivatives.hpp @brief CUDA batch analytical ABA derivatives. */

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    /**
     * @brief Compute dense \f$\partial a/\partial q\f$, \f$\partial a/\partial v\f$, and \f$\partial a/\partial \tau\f$ per environment.
     */
    // da/dq, da/dv and da/dtau (= Minv) for every robot, at the batch's q, v
    // and tau (and external forces, if set). The primal accelerations are also
    // written to the batch's acceleration storage, as aba() would. A robot
    // whose joint-space inertia is not positive gets NaN everywhere. Read the
    // results with Batch::download_aba_derivatives or the *_device accessors.
    template <class T> inline void aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba_derivatives(model, batch, nullptr);
    }

    extern template void aba_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
