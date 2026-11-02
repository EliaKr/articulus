#include <articulus/batch/cuda/batch.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{

    namespace detail
    {
        namespace
        {

            template <class T>
            __global__ void scatter_robot_words_kernel(
                T* dst, const T* src, const int* robots, int count, int words)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                T* robot_dst = dst + static_cast<std::size_t>(robots[i]) * words;
                const T* robot_src = src + static_cast<std::size_t>(i) * words;
                for (int word = 0; word < words; ++word) {
                    robot_dst[word] = robot_src[word];
                }
            }

        } // namespace

        template <class T>
        void scatter_robot_words(T* dst, const T* src, const int* robots, int count, int words)
        {
            launch_kernel(count, 256, scatter_robot_words_kernel<T>, cudaStream_t { },
                "scatter_robot_words", dst, src, robots, count, words);
        }

        template void scatter_robot_words<float>(float*, const float*, const int*, int, int);
        template void scatter_robot_words<double>(double*, const double*, const int*, int, int);

    } // namespace detail

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;

} // namespace articulus::cuda
