#pragma once

// clang-format off
/**
 * @file crba_vjp.hpp
 * @brief CUDA batch reverse-mode (VJP) companions to crba_mvp/crba_jvp.
 *
 * @details The scalar `articulus::crba_mvp_vjp`/`articulus::crba_vjp` (both built entirely out
 * of `rnea_vjp`/`crba_jvp` reuse, see `articulus/algorithm/crba_vjp.hpp` for the derivation) with
 * one thread per robot.
 * @see articulus::crba_mvp_vjp, articulus::crba_vjp
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute @f$y=M(q)x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given @f$\bar
     * y@f$, for every environment in `batch`, given `x` uploaded via `Batch::upload_da` and
     * @f$\bar y@f$ uploaded via `Batch::upload_crba_vjp_y_bar`.
     *
     * Writes @f$y@f$ to `Batch::crba_mvp_Mx_device`, @f$\bar q@f$ to
     * `Batch::crba_mvp_vjp_q_bar_device`, and @f$\bar x@f$ to `Batch::crba_mvp_vjp_x_bar_device`.
     *
     * @layout Coordinate-major, environment-fastest, like `crba_mvp`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only (no `v`,
     * bias, gravity, or external-force state of its own). Mimic joints are supported.
     * @see articulus::crba_mvp_vjp
     */
    // clang-format on
    template <class T> inline void crba_mvp_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        crba_mvp_vjp(model, batch, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given
     * @f$\bar z@f$, for every environment in `batch`, given `x` uploaded via `Batch::upload_dtau`
     * and @f$\bar z@f$ uploaded via `Batch::upload_crba_vjp_y_bar`.
     *
     * Writes @f$z@f$ to `Batch::crba_jvp_Mx_device`, @f$\bar q@f$ to
     * `Batch::crba_vjp_q_bar_device`, and @f$\bar x@f$ to `Batch::crba_vjp_x_bar_device`.
     *
     * @layout Coordinate-major, environment-fastest, like `crba_derivatives`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only. Mimic
     * joints are supported through the same constraint-embedding cluster factorization
     * `crba_derivatives` itself builds.
     * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot
     * with a non-positive joint-space inertia gets NaN in every output. Nothing is thrown.
     * @see articulus::crba_vjp
     */
    // clang-format on
    template <class T> inline void crba_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        crba_vjp(model, batch, nullptr);
    }

    extern template void crba_mvp_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void crba_mvp_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void crba_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void crba_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
