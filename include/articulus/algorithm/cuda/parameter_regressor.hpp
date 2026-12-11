#pragma once

// clang-format off
/**
 * @file parameter_regressor.hpp
 * @brief CUDA batch dense RNEA parameter Jacobians: inertial regressor, placement Jacobian,
 * gravity Jacobian, and joint-dynamics diagonals.
 *
 * @see articulus::joint_torque_regressor
 * @see articulus::rnea_gravity_jacobian
 * @see articulus::rnea_joint_dynamics_jacobian
 */
// clang-format on

#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief Compute the batched dense RNEA inertial regressor @f$Y(q,v,a) = \partial\tau/\partial\pi@f$
     * (`(batch, nv, 10 * nb)`, row-major per robot) into device array `Y`.
     *
     * Reads `q`, `v`, `a` from `batch`. Supports per-robot uploaded placements and mimic models.
     */
    // clang-format on
    template <class T>
    void joint_torque_regressor(
        const DeviceModel<T>& model, Batch<T>& batch, T* Y, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief Compute any requested subset of dense RNEA parameter Jacobians in a single sweep:
     * `outputs.inertial_params` `(batch, nv, 10 * nb)`, `outputs.placements` `(batch, nv, 6 * nb)`,
     * `outputs.gravity` `(batch, nv, 3)`, and `outputs.armature` / `damping` / `friction`
     * `(batch, nv)`. Any null pointer is skipped with zero cost.
     */
    // clang-format on
    template <class T>
    void joint_torque_regressor(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterRegressorOutputs<T>& outputs, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief Lightweight @f$O(N_b)@f$ batched dense gravity Jacobian
     * @f$\partial\tau/\partial g_{\mathrm{grav}}@f$ (`(batch, nv, 3)`, row-major per robot).
     * Reads `q` (and per-robot inertias / placements) from `batch`.
     */
    // clang-format on
    template <class T>
    void rnea_gravity_jacobian(const DeviceModel<T>& model, Batch<T>& batch, T* d_tau_d_gravity,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief Standalone @f$O(n_v)@f$ batched joint-dynamics parameter Jacobian diagonals
     * (`(batch, nv)` each; any pointer may be null). Reads `v` and `a` from `batch`.
     */
    // clang-format on
    template <class T>
    void rnea_joint_dynamics_jacobian(const DeviceModel<T>& model, Batch<T>& batch,
        T* d_tau_d_armature, T* d_tau_d_damping, T* d_tau_d_friction,
        cudaStream_t stream = nullptr);

    extern template void joint_torque_regressor<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void joint_torque_regressor<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void joint_torque_regressor<float>(const DeviceModel<float>&, Batch<float>&,
        const ParameterRegressorOutputs<float>&, cudaStream_t);
    extern template void joint_torque_regressor<double>(const DeviceModel<double>&, Batch<double>&,
        const ParameterRegressorOutputs<double>&, cudaStream_t);
    extern template void rnea_gravity_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void rnea_gravity_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void rnea_joint_dynamics_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, cudaStream_t);
    extern template void rnea_joint_dynamics_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, double*, cudaStream_t);

} // namespace articulus::cuda
