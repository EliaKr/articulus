#pragma once

// clang-format off
/**
 * @file constrained_dynamics.hpp
 * @brief CUDA constrained dynamics, impulses and Delassus matrices; their tangents, cotangents and dense
 * derivatives are in `constrained_dynamics_jvp.hpp`, `constrained_dynamics_vjp.hpp` and
 * `constrained_dynamics_derivatives.hpp`.
 *
 * The same quantities and conventions as the scalar `algorithm/constrained_dynamics.hpp`, one robot per thread,
 * with the contact set attached to the batch (`Batch::upload_contacts`). The configuration, velocity and torques
 * are the batch's state (`upload_state`, `upload_tau`); the outputs are robot-major device arrays of the caller:
 * coordinates `a[robot * nv + coordinate]`, contact values `lambda[robot * force_dimension + entry]`, dense matrices
 * `G[(robot * force_dimension + column) * force_dimension + row]`. The references, when given, are a device array
 * `references[(robot * contacts + contact) * 7 + entry]`, each a unit quaternion @f$(w,x,y,z)@f$ and a position, as
 * the scalar `constrained_aba`'s. The outputs must not alias the inputs or each other.
 *
 * Each robot refines (with its own adaptive mu) until it converges; its refinements and final residual are kept
 * in the batch (`Batch::constraint_iterations_device`, `constraint_residual_device`,
 * `download_constraint_status`). The calls are asynchronous on `stream`.
 *
 * @guide{math,Section "Constrained dynamics"}
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>
#include <articulus/model/contacts.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /** @brief See `articulus::constrained_aba`: the accelerations `a` and forces `lambda` of every robot. */
    // clang-format on
    template <class T>
    void constrained_aba(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references = nullptr,
        cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief See `articulus::impulse_dynamics`: the velocities after the impact and the impulses. */
    // clang-format on
    template <class T>
    void impulse_dynamics(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief See `articulus::delassus`: every robot's Delassus matrix, plus `damping` on its diagonal. */
    // clang-format on
    template <class T>
    void delassus(const DeviceModel<T>& model, Batch<T>& batch, T* G, T damping = T(0),
        cudaStream_t stream = nullptr);

    extern template void constrained_aba<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, float*, float*, const float*, cudaStream_t);
    extern template void constrained_aba<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, double*, double*, const double*, cudaStream_t);
    extern template void impulse_dynamics<float>(const DeviceModel<float>&, Batch<float>&, float,
        const ConstraintSettings<float>&, float*, float*, cudaStream_t);
    extern template void impulse_dynamics<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, double*, double*, cudaStream_t);
    extern template void delassus<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float, cudaStream_t);
    extern template void delassus<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double, cudaStream_t);

} // namespace articulus::cuda
