#pragma once

// clang-format off
/**
 * @file constrained_dynamics_jvp.hpp
 * @brief CUDA tangents of the constrained dynamics and of the impulses: see `articulus::constrained_aba_jvp` and
 * `articulus::impulse_dynamics_jvp`, along the batch's `dq`, `dv` and `dtau` (`upload_dq`, `upload_dv`,
 * `upload_dtau`), in the layouts of `cuda/constrained_dynamics.hpp`.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>

namespace articulus::cuda
{

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse,
        cudaStream_t stream = nullptr);

} // namespace articulus::cuda
