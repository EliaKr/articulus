#pragma once

// clang-format off
/**
 * @file rnea.hpp
 * @brief CUDA batch inverse dynamics.
 *
 * @details Evaluates @f$\tau=\mathrm{RNEA}(q,v,a)@f$ (plus optional body-local external wrenches)
 * for every robot on the device; the equations are those of `articulus::rnea`.
 * @see articulus::rnea
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void rnea(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$\tau=\mathrm{RNEA}(q,v,a)@f$ for every environment in `batch`.
     *
     * Reads the batch's uploaded `q`, `v`, `a` (and external forces, if set) and writes `tau`
     * to device storage; fetch it with `Batch::download_tau` or `Batch::tau_data`.
     *
     * @param model Device copy of the shared model.
     * @param batch Device batch; its `tau` output and validity flags are updated.
     * @layout Robot-major (`x[env * nv + coordinate]`).
     * @impl One thread per robot; see `articulus::cuda::Batch`. Asynchronous on the batch stream.
     * @complexity @f$O(N_b)@f$ per robot, @f$N_b@f$ bodies.
     */
    // clang-format on
    template <class T> inline void rnea(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea(model, batch, nullptr);
    }

    extern template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
