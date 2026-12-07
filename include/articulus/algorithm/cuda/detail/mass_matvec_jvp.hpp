#pragma once

// CUDA counterpart of algorithm/detail/mass_matvec_jvp.hpp: single-pass gravity-free JVPs of
// mass_matvec (M(q) x) and inverse_mass_matvec (M(q)^-1 x).

#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda::detail
{

    // Reads q, a (= x), dq, da (= dx) from `batch`, writes y = M(q) x to tau_data() and
    // dy = d(M(q) x) to rnea_jvp_dtau_device().
    template <class T>
    void mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    // Reads q, tau (= x), dq, dtau (= dx) from `batch`, writes z = M(q)^-1 x to a_data() and
    // dz = d(M(q)^-1 x) to aba_jvp_da_device().
    template <class T>
    void inverse_mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream);

    template <class T>
    void mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dy, cudaStream_t stream);

    template <class T>
    void inverse_mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dz, cudaStream_t stream);

    extern template void mass_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void mass_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void inverse_mass_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void inverse_mass_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    extern template void mass_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void mass_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);
    extern template void inverse_mass_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    extern template void inverse_mass_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda::detail
