#pragma once

// CUDA counterpart of simd/detail/step_factors.hpp: step() keeping its ABA's factorization
// (algorithm/cuda/detail/aba_factors.hpp), and a step_vjp that starts from it instead of running
// ABA again (internal: articulus.torch calls the first in its forward and the second in its
// backward).

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>

namespace articulus::cuda::detail
{

    // step(), also writing its ABA's factorization and a into `kept` (as aba_keep_factors).
    template <class T>
    void step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        T* kept, cudaStream_t stream);

    // step_vjp()'s cotangents from what step_keep_factors() left in `kept` for the same q, v, tau,
    // dt, external and contact forces, and its v_next.
    template <class T>
    void step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar, const T* kept,
        cudaStream_t stream);

    extern template void step_keep_factors<float>(
        const DeviceModel<float>&, Batch<float>&, float, float*, float*, float*, cudaStream_t);
    extern template void step_keep_factors<double>(const DeviceModel<double>&, Batch<double>&,
        double, double*, double*, double*, cudaStream_t);
    extern template void step_vjp_from_factors<float>(const DeviceModel<float>&, Batch<float>&,
        float, const float*, const float*, const float*, float*, float*, float*, const float*,
        cudaStream_t);
    extern template void step_vjp_from_factors<double>(const DeviceModel<double>&, Batch<double>&,
        double, const double*, const double*, const double*, double*, double*, double*,
        const double*, cudaStream_t);

} // namespace articulus::cuda::detail
