#pragma once

// clang-format off
/**
 * @file rnea_derivatives.hpp
 * @brief CUDA batch analytical RNEA derivatives.
 *
 * @details Closed-form @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$
 * (right-trivialized tangent), evaluated per robot by the shared core; the derivative scratch is
 * allocated (zero-initialized) on the first call.
 * @see articulus::rnea_derivatives
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void rnea_derivatives(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute dense @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$ for
     * every environment.
     *
     * Evaluated at the batch's `q`, `v`, `a` (and external forces, if set). Read with
     * `Batch::download_rnea_derivatives` or `Batch::dtau_dq_device` / `dtau_dv_device`.
     *
     * @math @f$\partial\tau_j/\partial q_k=(I^c_js_j)^{\mathsf T} c_{0,k}+((C^c_j)^{\mathsf T}s_j)^{\mathsf T}\delta
     * v_k@f$,
     * @f$\partial\tau_j/\partial v_k=((C^c_j)^{\mathsf T}s_j)^{\mathsf T} s_k-(I^c_js_j)^{\mathsf T} e_k@f$ for
     * @f$k@f$ on the root path of
     * @f$j@f$'s subtree relation; zero otherwise.
     * @layout Robot-major, dense: robot `r`'s row-major `nv x nv` block at `r * nv * nv`.
     * @hint The exact identity @f$(\partial\tau/\partial
     * v)\,v=2(\mathrm{RNEA}(q,v,a)-\mathrm{RNEA}(q,0,a))@f$ is a handy test.
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(
        const DeviceModel<T>& model, Batch<T>& batch, bool with_mass_matrix, cudaStream_t stream);

    template <class T>
    inline void rnea_derivatives(
        const DeviceModel<T>& model, Batch<T>& batch, bool with_mass_matrix)
    {
        rnea_derivatives(model, batch, with_mass_matrix, nullptr);
    }

    template <class T> inline void rnea_derivatives(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea_derivatives(model, batch, nullptr);
    }

    extern template void rnea_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void rnea_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, bool, cudaStream_t);
    extern template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, bool, cudaStream_t);

} // namespace articulus::cuda
