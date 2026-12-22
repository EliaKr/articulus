#pragma once

// clang-format off
/**
 * @file aba_jvp.hpp
 * @brief CUDA batch forward-mode (Jacobian-vector product) companion to ABA.
 *
 * @details The scalar `articulus::aba_jvp` (one `rnea_jvp`-style tangent pass at the
 * ABA-consistent acceleration, plus a matrix-free @f$M(q)^{-1}@f$ application reusing `aba`'s
 * own cached articulated-inertia factorization) with one thread per robot, in the same kernel
 * invocation as the primal `aba` pass.
 * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot with a
 * non-positive joint-space inertia gets NaN for both `a` and `da`. Nothing is thrown.
 * @see articulus::aba_jvp
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void aba_jvp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$\delta\ddot q@f$ for every environment in `batch`, given tangent inputs
     * uploaded via `Batch::upload_dq`/`upload_dv`/`upload_dtau`
     * (`Batch::upload_external_force_tangent` optionally).
     *
     * Reads uploaded `q`, `v`, `tau` (and `dq`/`dv`/`dtau`), **overwrites** `Batch::a_data` with
     * the primal `a`, and writes the tangent to `Batch::aba_jvp_da_device`. Note that `dtau`
     * shares the same batch slot as `inverse_mass_matvec`'s input `x`; re-upload `a` or `dtau`
     * if a subsequent call on the same batch expects the previous values.
     *
     * @layout Robot-major, like `aba`.
     * @impl Multi-regime (`WarpPerItem`/`BlockPerItem`/`ThreadPerItem`), asynchronous on the batch
     * stream; mimic joints are supported through the same constraint-embedding cluster
     * factorization `aba` itself leaves behind, via a second RHS-only pass.
     * @see articulus::aba_jvp
     */
    // clang-format on
    template <class T> inline void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba_jvp(model, batch, nullptr);
    }

    template <class T>
    void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterTangents<T>& param_tangents, cudaStream_t stream = nullptr);

    template <class T>
    void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch, const TangentGroup<T>& tangents,
        T* da, cudaStream_t stream = nullptr);

    extern template void aba_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba_jvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void aba_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const ParameterTangents<float>&, cudaStream_t);
    extern template void aba_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const ParameterTangents<double>&, cudaStream_t);
    extern template void aba_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void aba_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
