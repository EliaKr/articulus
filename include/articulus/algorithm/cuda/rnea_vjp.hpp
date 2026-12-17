#pragma once

// clang-format off
/**
 * @file rnea_vjp.hpp
 * @brief CUDA batch reverse-mode (vector-Jacobian product) companion to RNEA.
 *
 * @details The scalar `articulus::rnea_vjp` (one reverse pass over `rnea` itself, never
 * assembling `dtau_dq`/`dtau_dv`/`M`) with one thread per robot.
 * @see articulus::rnea_vjp
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void rnea_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$(\bar q,\bar v,\bar a)@f$ for every environment in `batch`, given a
     * cotangent uploaded via `Batch::upload_tau_bar`.
     *
     * Reads uploaded `q`, `v`, `a` (and `tau_bar`), **overwrites** `Batch::tau_data` with the
     * primal `tau`, and writes the cotangents to `Batch::rnea_vjp_q_bar_device`/
     * `rnea_vjp_v_bar_device`/`rnea_vjp_a_bar_device`. Re-upload `tau` before calling `aba` on
     * the same batch if you need the previous torque vector.
     *
     * @layout Robot-major, like `rnea`.
     * @impl Multi-regime (`WarpPerItem`/`BlockPerItem`/`ThreadPerItem`), asynchronous on the batch
     * stream; mimic joints are supported (the torque-cotangent expansion/coordinate-cotangent
     * reduction duality mirrors `rnea_jvp`'s own mimic projection, in the same local-frame pass,
     * no tree expansion).
     * @see articulus::rnea_vjp
     */
    // clang-format on
    template <class T> inline void rnea_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea_vjp(model, batch, nullptr);
    }

    template <class T>
    void rnea_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream = nullptr);

    extern template void rnea_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void rnea_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, ParameterCotangents<float>, cudaStream_t);
    extern template void rnea_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, ParameterCotangents<double>, cudaStream_t);

} // namespace articulus::cuda
