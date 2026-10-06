#include <articulus/batch/cuda/layout.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void batch_major_to_coordinate_major_kernel(
            T* dst, const T* src, int dims, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= dims * batch) {
                return;
            }
            const int coord = i / batch;
            const int env = i % batch;
            dst[coord * batch + env] = src[env * dims + coord];
        }

        template <class T>
        __global__ void coordinate_major_to_batch_major_kernel(
            T* dst, const T* src, int dims, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= dims * batch) {
                return;
            }
            const int coord = i / batch;
            const int env = i % batch;
            dst[env * dims + coord] = src[coord * batch + env];
        }

    } // namespace

    template <class T>
    void batch_major_to_coordinate_major(
        T* dst, const T* src, int dims, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(dims * batch, 256, batch_major_to_coordinate_major_kernel<T>, stream,
            "batch_major_to_coordinate_major", dst, src, dims, batch);
    }

    template <class T>
    void coordinate_major_to_batch_major(
        T* dst, const T* src, int dims, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(dims * batch, 256, coordinate_major_to_batch_major_kernel<T>, stream,
            "coordinate_major_to_batch_major", dst, src, dims, batch);
    }

    template void batch_major_to_coordinate_major<float>(
        float*, const float*, int, int, cudaStream_t);
    template void batch_major_to_coordinate_major<double>(
        double*, const double*, int, int, cudaStream_t);
    template void coordinate_major_to_batch_major<float>(
        float*, const float*, int, int, cudaStream_t);
    template void coordinate_major_to_batch_major<double>(
        double*, const double*, int, int, cudaStream_t);

} // namespace articulus::cuda
