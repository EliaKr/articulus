#pragma once

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace articulus_test
{

    // A device array holding `values`.
    template <class T> struct DeviceArray
    {
        T* data { };
        std::size_t size { };

        explicit DeviceArray(std::size_t count) : size(count)
        {
            data = articulus::cuda::detail::allocate<T>(count);
        }

        explicit DeviceArray(const std::vector<T>& values) : DeviceArray(values.size())
        {
            articulus::cuda::detail::copy_to_device(data, values.data(), values.size());
        }

        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;

        ~DeviceArray() { cudaFree(data); }

        void upload(const std::vector<T>& values)
        {
            if (size > 0) {
                articulus::cuda::detail::copy_to_device(data, values.data(), size);
            }
        }

        void fill_dirty(T value)
        {
            std::vector<T> dirty(size, value);
            upload(dirty);
        }

        std::vector<T> download() const
        {
            std::vector<T> values(size);
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
            if (size > 0) {
                articulus::cuda::detail::check(
                    cudaMemcpy(values.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost),
                    "download");
            }
            return values;
        }
    };

} // namespace articulus_test
