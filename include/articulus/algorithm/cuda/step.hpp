#pragma once

// clang-format off
/**
 * @file step.hpp
 * @brief CUDA semi-implicit Euler steps, with their JVPs and VJPs: see `simd/step.hpp`.
 *
 * @details One step is @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$, with
 * @f$a@f$ `aba` of the batch's uploaded `q`, `v`, `tau` (and the forces of its contact set, as for
 * `aba`) for `step`, and `constrained_aba` for `constrained_step`. External forces of a second
 * contact set enter the constrained step through `tau`: add @f$J_e^{\mathsf T}f_e@f$
 * (`contact_jacobian_transpose_matvec` on a batch holding that set) to it before uploading.
 *
 * The outputs are device arrays of the caller in the batch layout (`q_next[robot * nq +
 * coordinate]`, tangents and cotangents of `q` in the tangent layout of `v`; they may be
 * the batch's own `q_data()`/`v_data()`). The JVPs read the uploaded tangents (`dq`, `dv`, `dtau`,
 * and the contact forces' tangent); the VJPs take the step's own `v_next`, recompute the dynamics
 * and write the contact forces' cotangent to `contact_force_bar_device()`. `q_next_bar`,
 * `v_next_bar` and `lambda_bar` may be null (zero). Each call uses the batch's acceleration,
 * tangent and cotangent scratch (`a_data()`, `aba_jvp_da_device()`, `vjp_a_bar_data()`,
 * `aba_vjp_*_device()`), overwriting what `aba`, `aba_jvp` and `aba_vjp` left there. The calls
 * are asynchronous on `stream`.
 */
// clang-format on

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

namespace articulus::cuda
{

    // clang-format off
    /** @brief One semi-implicit Euler step of `aba` for every robot of the batch. */
    // clang-format on
    template <class T>
    void step(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief `step` and its tangent along the uploaded `dq`, `dv`, `dtau` (and contact force tangents). */
    // clang-format on
    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        T* dq_next, T* dv_next, cudaStream_t stream = nullptr);

    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt,
        const ParameterTangents<T>& param_tangents, T* q_next, T* v_next, T* dq_next, T* dv_next,
        cudaStream_t stream = nullptr);

    /** @brief Multi-tangent `step_jvp` using a `TangentGroup<T>`. @overload */
    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* v_next, T* dq_next, T* dv_next,
        cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The cotangents of `step`'s inputs for those of its outputs. */
    // clang-format on
    template <class T>
    void step_vjp(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        cudaStream_t stream = nullptr);

    template <class T>
    void step_vjp(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief One semi-implicit Euler step of `constrained_aba` for every robot: `lambda` as
     * `constrained_aba`'s (with `settings.warm_start` also the initial guess).
     */
    // clang-format on
    template <class T>
    void constrained_step(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief `constrained_step` and its tangent along the uploaded `dq`, `dv`, `dtau`. */
    // clang-format on
    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda, T* dq_next,
        T* dv_next, T* dlambda, const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const ParameterTangents<T>& param_tangents,
        T* q_next, T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief `constrained_step` once per robot and its `tangents.count` tangents on the same solve
     * (`constrained_aba_jvp` with a `TangentGroup`): `da`, `dq_next`, `dv_next` `(batch, count, nv)`
     * and `dlambda` `(batch, count, force_dimension)`, robot-major, all caller device arrays.
     */
    // clang-format on
    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const TangentGroup<T>& tangents, T* q_next,
        T* v_next, T* lambda, T* da, T* dq_next, T* dv_next, T* dlambda,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    // clang-format off
    /** @brief The cotangents of `constrained_step`'s inputs; `lambda` as for `constrained_aba_vjp`. */
    // clang-format on
    template <class T>
    void constrained_step_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, cudaStream_t stream = nullptr);

    template <class T>
    void constrained_step_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T> param_cotangents, const T* references = nullptr,
        cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief Dense Jacobians of `step` in `(q, v, tau)` per robot (`(batch, nv, nv)` row-major);
     * any output pointer may be null.
     */
    // clang-format on
    template <class T>
    void step_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau, cudaStream_t stream = nullptr);

    // clang-format off
    /**
     * @brief Dense Jacobians of `constrained_step` in `(q, v, tau)` per robot (`(batch, nv, nv)`
     * and `(batch, force_dimension, nv)` row-major); any output pointer may be null.
     */
    // clang-format on
    template <class T>
    void constrained_step_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda, T* dq_next_dq,
        T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr,
        cudaStream_t stream = nullptr);

#define ARTICULUS_CUDA_STEP_EXTERN(T)                                                              \
    extern template void step<T>(const DeviceModel<T>&, Batch<T>&, T, T*, T*, cudaStream_t);       \
    extern template void step_jvp<T>(                                                              \
        const DeviceModel<T>&, Batch<T>&, T, T*, T*, T*, T*, cudaStream_t);                        \
    extern template void step_jvp<T>(const DeviceModel<T>&, Batch<T>&, T,                          \
        const ParameterTangents<T>&, T*, T*, T*, T*, cudaStream_t);                                \
    extern template void step_jvp<T>(const DeviceModel<T>&, Batch<T>&, T, const TangentGroup<T>&,  \
        T*, T*, T*, T*, cudaStream_t);                                                             \
    extern template void step_vjp<T>(const DeviceModel<T>&, Batch<T>&, T, const T*, const T*,      \
        const T*, T*, T*, T*, cudaStream_t);                                                       \
    extern template void step_vjp<T>(const DeviceModel<T>&, Batch<T>&, T, const T*, const T*,      \
        const T*, T*, T*, T*, ParameterCotangents<T>, cudaStream_t);                               \
    extern template void constrained_step<T>(const DeviceModel<T>&, Batch<T>&,                     \
        const ConstraintSettings<T>&, T, T*, T*, T*, const T*, cudaStream_t);                      \
    extern template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T, T*, T*, T*, T*, T*, T*, const T*, cudaStream_t);          \
    extern template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T, const ParameterTangents<T>&, T*, T*, T*, T*, T*, T*,      \
        const T*, cudaStream_t);                                                                   \
    extern template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T, const TangentGroup<T>&, T*, T*, T*, T*, T*, T*, T*,       \
        const T*, cudaStream_t);                                                                   \
    extern template void constrained_step_vjp<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T, const T*, const T*, const T*, const T*, T*, T*, T*, T*,   \
        const T*, cudaStream_t);                                                                   \
    extern template void constrained_step_vjp<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T, const T*, const T*, const T*, const T*, T*, T*, T*, T*,   \
        ParameterCotangents<T>, const T*, cudaStream_t);                                           \
    extern template void step_derivatives<T>(                                                      \
        const DeviceModel<T>&, Batch<T>&, T, T*, T*, T*, T*, T*, T*, T*, T*, cudaStream_t);        \
    extern template void constrained_step_derivatives<T>(const DeviceModel<T>&, Batch<T>&,         \
        const ConstraintSettings<T>&, T, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, const T*, \
        cudaStream_t);
    ARTICULUS_CUDA_STEP_EXTERN(float)
    ARTICULUS_CUDA_STEP_EXTERN(double)
#undef ARTICULUS_CUDA_STEP_EXTERN

} // namespace articulus::cuda
