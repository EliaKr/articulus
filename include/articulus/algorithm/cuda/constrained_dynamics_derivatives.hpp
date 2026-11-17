#pragma once

// clang-format off
/**
 * @file constrained_dynamics_derivatives.hpp
 * @brief CUDA dense derivatives of the constrained dynamics and of the impulses: see
 * `articulus::constrained_aba_derivatives` and `articulus::impulse_dynamics_derivatives`. The matrices are
 * robot-major, row-major per robot: `da_dq[(robot * nv + row) * nv + column]` and
 * `dlambda_dq[(robot * force_dimension + row) * nv + column]` with `force_dimension()` rows; any may be null.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>

namespace articulus::cuda
{

    template <class T>
    void constrained_aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da_dq, T* da_dv, T* da_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr,
        cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus_dq, T* dv_plus_dv,
        T* dimpulse_dq, T* dimpulse_dv, cudaStream_t stream = nullptr);

} // namespace articulus::cuda
