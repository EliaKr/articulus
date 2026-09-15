#pragma once

namespace articulus::cuda::detail
{

    inline constexpr int threads_per_block = 128;

    inline int blocks_for(int batch_size)
    {
        return (batch_size + threads_per_block - 1) / threads_per_block;
    }

} // namespace articulus::cuda::detail
