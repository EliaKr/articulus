#pragma once

// clang-format off
/**
 * @file crba.hpp
 * @brief CUDA batch dense mass matrices.
 *
 * @details Uses the local-frame ancestor walk @f$M_{kl}=s_k^{\mathsf
 * T}\,{}^{k}X_{b(l)}\,I^c_{b(l)}s_l@f$ rather than the world-frame formulation of the CPU backends:
 * on the GPU the extra per-pair transform is cheaper than the additional composite-inertia register
 * pressure.
 * @see articulus::crba
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void crba(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute a dense @f$n_v\times n_v@f$ mass matrix @f$M(q)@f$ for every environment.
     *
     * Position-only. Read the result with `Batch::download_mass_matrix`
     * or `Batch::mass_matrix_device()`.
     *
     * @layout Robot-major: `M[(env * nv + row) * nv + column]`.
     * @impl One thread per robot; composite inertias are accumulated leaves-to-root in scratch.
     * @complexity @f$O(N_b\,d)@f$ for tree depth @f$d@f$.
     */
    // clang-format on
    template <class T> inline void crba(const DeviceModel<T>& model, Batch<T>& batch)
    {
        crba(model, batch, nullptr);
    }

    extern template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
