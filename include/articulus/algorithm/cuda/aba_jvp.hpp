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
 * non-positive joint-space inertia gets NaN for both `qddot` and `dqddot`. Nothing is thrown.
 * @see articulus::aba_jvp
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute @f$\delta\ddot q@f$ for every environment in `batch`, given tangent inputs
     * uploaded via `Batch::upload_dq`/`upload_dv`/`upload_dtau`
     * (`Batch::upload_external_force_tangent` optionally).
     *
     * Reads uploaded `q`, `v`, `tau` (and `dq`/`dv`/`dtau`), writes the primal `qddot` to
     * `Batch::a_data` and the tangent to `Batch::aba_jvp_dqddot_device`.
     *
     * @layout Coordinate-major, environment-fastest, like `aba`.
     * @impl One thread per robot, asynchronous on the batch stream; mimic joints are
     * supported through the same constraint-embedding cluster factorization `aba` itself
     * leaves behind, via a second RHS-only pass.
     * @see articulus::aba_jvp
     */
    // clang-format on
    template <class T> inline void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba_jvp(model, batch, nullptr);
    }

    extern template void aba_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba_jvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
