#pragma once

// clang-format off
/**
 * @file energy.hpp
 * @brief CUDA batch generalized gravity and energies.
 *
 * Same quantities and conventions as the scalar `algorithm/energy.hpp`, one robot per thread, with each robot's
 * gravity, inertia and armature.
 *
 * The tangents are in `energy_jvp.hpp` and the cotangents in `energy_vjp.hpp`.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief `articulus::generalized_gravity` for every robot, at the batch's `q`, into `tau_data`.
     */
    // clang-format on
    template <class T>
    void generalized_gravity(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief The potential energy of every robot into the device array `energy[robot]`, and with `gradient` its
     * gradient into `rnea_vjp_q_bar_device`.
     */
    // clang-format on
    template <class T>
    void potential_energy(const DeviceModel<T>& model, Batch<T>& batch, T* energy, bool gradient,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief The kinetic energy of every robot at the batch's `q` and `v` into the device array `energy[robot]`,
     * and with `gradient` its gradients into `rnea_vjp_q_bar_device` and `rnea_vjp_v_bar_device`.
     */
    // clang-format on
    template <class T>
    void kinetic_energy(const DeviceModel<T>& model, Batch<T>& batch, T* energy, bool gradient,
        cudaStream_t stream = nullptr);

    extern template void generalized_gravity<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void generalized_gravity<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void potential_energy<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void potential_energy<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    extern template void kinetic_energy<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    extern template void kinetic_energy<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);

} // namespace articulus::cuda
