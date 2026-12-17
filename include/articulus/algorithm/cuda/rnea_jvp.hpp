#pragma once

// clang-format off
/**
 * @file rnea_jvp.hpp
 * @brief CUDA batch forward-mode (Jacobian-vector product) companion to RNEA.
 *
 * @details The scalar `articulus::rnea_jvp` (one extra tree pass over `rnea` itself, never
 * assembling `dtau_dq`/`dtau_dv`) with one thread per robot.
 * @see articulus::rnea_jvp
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void rnea_jvp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$\delta\tau@f$ for every environment in `batch`, given tangent inputs
     * uploaded via `Batch::upload_dq`/`upload_dv`/`upload_da`
     * (`Batch::upload_external_force_tangent` optionally).
     *
     * Reads uploaded `q`, `v`, `a` (and `dq`/`dv`/`da`), **overwrites** `Batch::tau_data` with
     * the primal `tau`, and writes the tangent to `Batch::rnea_jvp_dtau_device`. Re-upload `tau`
     * before calling `aba` on the same batch if you need the previous torque vector.
     *
     * @layout Robot-major, like `rnea`.
     * @impl Multi-regime (`WarpPerItem`/`BlockPerItem`/`ThreadPerItem`), asynchronous on the batch
     * stream; mimic joints are supported (projected onto the independent coordinates in the same
     * local-frame pass, no tree expansion).
     * @see articulus::rnea_jvp
     */
    // clang-format on
    template <class T> inline void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea_jvp(model, batch, nullptr);
    }

    template <class T>
    void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterTangents<T>& param_tangents, cudaStream_t stream = nullptr);

    template <class T>
    void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch, const TangentGroup<T>& tangents,
        T* dtau, cudaStream_t stream = nullptr);

    extern template void rnea_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea_jvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void rnea_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const ParameterTangents<float>&, cudaStream_t);
    extern template void rnea_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const ParameterTangents<double>&, cudaStream_t);
    extern template void rnea_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void rnea_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
