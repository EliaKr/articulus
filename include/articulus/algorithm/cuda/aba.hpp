#pragma once

// clang-format off
/**
 * @file aba.hpp
 * @brief CUDA batch articulated-body forward dynamics.
 *
 * @details The scalar ABA elimination (`articulus::aba`) with one thread per robot.
 * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot with a
 * non-positive joint-space inertia then gets NaN accelerations. Nothing is thrown from device code.
 * @see articulus::aba
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void aba(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$a=\mathrm{ABA}(q,v,\tau)@f$ for every environment in `batch`.
     *
     * Reads uploaded `q`, `v`, `tau` (and external forces) and writes accelerations to device
     * storage; fetch with `Batch::download_state` or `Batch::a_data`.
     *
     * @math @f$U=I^AS@f$, @f$D=S^{\mathsf T}U@f$, @f$a=D^{-1}(\tau-S^{\mathsf T}p^A-U^{\mathsf
     * T}(XA_p+c))@f$ per joint (see `articulus::aba` for the full recursion).
     * @layout Robot-major: robot `r`'s vector at `x + r * nv`.
     * @impl One thread per robot, asynchronous on the batch stream.
     * @complexity @f$O(N_b)@f$ per robot plus @f$O(n_{v,j}^3)@f$ per joint block.
     */
    // clang-format on
    template <class T> inline void aba(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba(model, batch, nullptr);
    }

    extern template void aba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
