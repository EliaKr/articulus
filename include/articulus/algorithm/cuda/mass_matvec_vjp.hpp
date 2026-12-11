#pragma once

// clang-format off
/**
 * @file mass_matvec_vjp.hpp
 * @brief CUDA batch reverse-mode (VJP) companions to mass_matvec/inverse_mass_matvec.
 *
 * @details The scalar `articulus::mass_matvec_vjp`/`articulus::inverse_mass_matvec_vjp` (both built entirely out
 * of `rnea_vjp`/`inverse_mass_matvec` reuse, see `articulus/algorithm/mass_matvec_vjp.hpp` for the derivation) with
 * one thread per robot.
 * @see articulus::mass_matvec_vjp, articulus::inverse_mass_matvec_vjp
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> void mass_matvec_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void inverse_mass_matvec_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    // clang-format off
    /**
     * @brief Compute @f$y=M(q)x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given @f$\bar
     * y@f$, for every environment in `batch`, given `x` uploaded via `Batch::upload_da` and
     * @f$\bar y@f$ uploaded via `Batch::upload_inverse_mass_matvec_vjp_y_bar`.
     *
     * Writes @f$y@f$ to `Batch::mass_matvec_Mx_device`, @f$\bar q@f$ to
     * `Batch::mass_matvec_vjp_q_bar_device`, and @f$\bar x@f$ to `Batch::mass_matvec_vjp_x_bar_device`.
     *
     * @layout Robot-major, like `mass_matvec`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only (no `v`,
     * bias, gravity, or external-force state of its own). Mimic joints are supported.
     * @see articulus::mass_matvec_vjp
     */
    // clang-format on
    template <class T> inline void mass_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        mass_matvec_vjp(model, batch, nullptr);
    }

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given
     * @f$\bar z@f$, for every environment in `batch`, given `x` uploaded via `Batch::upload_dtau`
     * and @f$\bar z@f$ uploaded via `Batch::upload_inverse_mass_matvec_vjp_y_bar`.
     *
     * Writes @f$z@f$ to `Batch::inverse_mass_matvec_z_device`, @f$\bar q@f$ to
     * `Batch::inverse_mass_matvec_vjp_q_bar_device`, and @f$\bar x@f$ to `Batch::inverse_mass_matvec_vjp_x_bar_device`.
     *
     * @layout Robot-major, like `inverse_mass_matrix`.
     * @impl One thread per robot, asynchronous on the batch stream; position-only. Mimic
     * joints are supported through the same constraint-embedding cluster factorization
     * `inverse_mass_matrix` itself builds.
     * @failure Positivity checks run only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; a robot
     * with a non-positive joint-space inertia gets NaN in every output. Nothing is thrown.
     * @see articulus::inverse_mass_matvec_vjp
     */
    // clang-format on
    template <class T>
    inline void inverse_mass_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch)
    {
        inverse_mass_matvec_vjp(model, batch, nullptr);
    }

    extern template void mass_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void mass_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void inverse_mass_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void inverse_mass_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
