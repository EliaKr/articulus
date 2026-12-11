#pragma once

// clang-format off
/**
 * @file constrained_dynamics_vjp.hpp
 * @brief CUDA cotangents of the constrained dynamics and of the impulses: see `articulus::constrained_aba_vjp` and
 * `articulus::impulse_dynamics_vjp`, for the cotangents `a_bar`, `lambda_bar` (device arrays; `lambda_bar` may be
 * null), in the layouts of `cuda/constrained_dynamics.hpp`. With redundant contacts `lambda_bar` is projected onto
 * what can change the least-norm forces (see the scalar functions).
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>

namespace articulus::cuda
{

    template <class T>
    void constrained_aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references = nullptr,
        cudaStream_t stream = nullptr);

    template <class T>
    void constrained_aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, ParameterCotangents<T> param_cotangents,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_vjp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const T* v_plus_bar, const T* impulse_bar, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_vjp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const T* v_plus_bar, const T* impulse_bar, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, ParameterCotangents<T> param_cotangents,
        cudaStream_t stream = nullptr);

    extern template void constrained_aba_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, const float*, const float*, float*, float*, float*,
        float*, float*, const float*, cudaStream_t);
    extern template void constrained_aba_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, const double*, const double*, double*, double*, double*,
        double*, double*, const double*, cudaStream_t);
    extern template void constrained_aba_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, const float*, const float*, float*, float*, float*,
        float*, float*, ParameterCotangents<float>, const float*, cudaStream_t);
    extern template void constrained_aba_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, const double*, const double*, double*, double*, double*,
        double*, double*, ParameterCotangents<double>, const double*, cudaStream_t);
    extern template void impulse_dynamics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        float, const ConstraintSettings<float>&, const float*, const float*, float*, float*, float*,
        float*, cudaStream_t);
    extern template void impulse_dynamics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, const double*, const double*, double*, double*,
        double*, double*, cudaStream_t);
    extern template void impulse_dynamics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        float, const ConstraintSettings<float>&, const float*, const float*, float*, float*, float*,
        float*, ParameterCotangents<float>, cudaStream_t);
    extern template void impulse_dynamics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, const double*, const double*, double*, double*,
        double*, double*, ParameterCotangents<double>, cudaStream_t);

} // namespace articulus::cuda
