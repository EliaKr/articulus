#pragma once

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> inline void rnea(const DeviceModel<T>& model, Batch<T>& batch)
    {
        rnea(model, batch, nullptr);
    }

    extern template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
