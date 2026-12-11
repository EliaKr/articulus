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
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::cuda
{

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const ParameterTangents<T>& param_tangents, T* a,
        T* lambda, T* da, T* dlambda, const T* references = nullptr, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief `constrained_aba` once per robot and its `tangents.count` tangents on the same solve
     * and factors: `da` `(batch, count, nv)` and `dlambda` `(batch, count, force_dimension)`,
     * robot-major. Each tangent costs one constrained solve on the primal's factors.
     */
    // clang-format on
    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const TangentGroup<T>& tangents, T* a, T* lambda,
        T* da, T* dlambda, const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse,
        cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const ParameterTangents<T>& param_tangents,
        T* v_plus, T* impulse, T* dv_plus, T* dimpulse, cudaStream_t stream = nullptr);

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const TangentGroup<T>& tangents, T* v_plus,
        T* impulse, T* dv_plus, T* dimpulse, cudaStream_t stream = nullptr);

    extern template void constrained_aba_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, float*, float*, float*, float*, const float*,
        cudaStream_t);
    extern template void constrained_aba_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, double*, double*, double*, double*, const double*,
        cudaStream_t);
    extern template void constrained_aba_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, const ParameterTangents<float>&, float*, float*, float*,
        float*, const float*, cudaStream_t);
    extern template void constrained_aba_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, const ParameterTangents<double>&, double*, double*,
        double*, double*, const double*, cudaStream_t);
    extern template void constrained_aba_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const ConstraintSettings<float>&, const TangentGroup<float>&, float*, float*, float*,
        float*, const float*, cudaStream_t);
    extern template void constrained_aba_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const ConstraintSettings<double>&, const TangentGroup<double>&, double*, double*, double*,
        double*, const double*, cudaStream_t);
    extern template void impulse_dynamics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        float, const ConstraintSettings<float>&, float*, float*, float*, float*, cudaStream_t);
    extern template void impulse_dynamics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, double*, double*, double*, double*,
        cudaStream_t);
    extern template void impulse_dynamics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        float, const ConstraintSettings<float>&, const ParameterTangents<float>&, float*, float*,
        float*, float*, cudaStream_t);
    extern template void impulse_dynamics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, const ParameterTangents<double>&, double*,
        double*, double*, double*, cudaStream_t);
    extern template void impulse_dynamics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        float, const ConstraintSettings<float>&, const TangentGroup<float>&, float*, float*, float*,
        float*, cudaStream_t);
    extern template void impulse_dynamics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        double, const ConstraintSettings<double>&, const TangentGroup<double>&, double*, double*,
        double*, double*, cudaStream_t);

} // namespace articulus::cuda
