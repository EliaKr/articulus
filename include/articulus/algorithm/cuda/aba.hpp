#pragma once

/** @file aba.hpp @brief CUDA batch articulated-body forward dynamics entry points. */

#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template <class T> inline void aba(const DeviceModel<T>& model, Batch<T>& batch)
    {
        aba(model, batch, nullptr);
    }

    extern template void aba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    extern template void aba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
