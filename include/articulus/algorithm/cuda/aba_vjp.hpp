#pragma once

// clang-format off
/**
 * @file aba_vjp.hpp
 * @brief CUDA batch reverse-mode (vector-Jacobian product) companion to ABA.
 *
 * @details The scalar `articulus::aba_vjp` (a matrix-free @f$M(q)^{-1}\bar a@f$ solve reusing
 * `aba`'s own cached articulated-inertia factorization, followed by an `rnea_vjp`-style reverse
 * pass seeded with that solve's result) with one thread per robot.
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed thread's whole `a`, `tau_bar`,
 * `q_bar`, and `v_bar` become NaN, other threads are unaffected, and nothing throws.
 *
 * @see articulus::aba_vjp
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void aba_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$(\bar\tau,\bar q,\bar v)@f$ for every environment in `batch`, given a
     * cotangent uploaded via `Batch::upload_a_bar`.
     *
     * Reads uploaded `q`, `v`, `tau` (and `a_bar`), **overwrites** `Batch::a_data` with the
     * primal `a`, and writes the cotangents to `Batch::aba_vjp_tau_bar_device`/
     * `aba_vjp_q_bar_device`/`aba_vjp_v_bar_device`. Re-upload `a` before calling `rnea` on the
     * same batch if you need the previous acceleration vector.
     *
     * @layout Robot-major, like `aba`.
     * @impl Multi-regime (`WarpPerItem`/`BlockPerItem`/`ThreadPerItem`), asynchronous on the batch
     * stream; mimic joints are supported via the same constraint-embedding cluster recursion
     * `aba_jvp` reuses for its own matrix-free solve.
     * @see articulus::aba_vjp
     */
    // clang-format on
    template <class T> inline void aba_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba_vjp(model, batch, nullptr);
    }

    template <class T>
    void aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream = nullptr);

    extern template void aba_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void aba_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, ParameterCotangents<float>, cudaStream_t);
    extern template void aba_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, ParameterCotangents<double>, cudaStream_t);

} // namespace articulus::cuda
