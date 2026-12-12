#pragma once

// clang-format off
/**
 * @file configuration.hpp
 * @brief CUDA batch manifold configuration entry points.
 *
 * Device buffers are robot-major and calls are enqueued on the supplied
 * stream.
 */
// clang-format on

#include <articulus/batch/cuda/batch.hpp>

#include <cstdint>

namespace articulus::cuda
{

    template <class T>
    void integrate(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, cudaStream_t);
    template <class T>
    void interpolate(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, cudaStream_t);
    template <class T>
    void difference(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, cudaStream_t);
    template <class T>
    void distance(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, cudaStream_t);
    template <class T> void zero(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);
    template <class T> void neutral(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);
    template <class T>
    void random_configuration(const DeviceModel<T>&, Batch<T>&, std::uint64_t, T*, T, cudaStream_t);
    template <class T>
    void is_configuration_valid(
        const DeviceModel<T>&, Batch<T>&, const T*, T, std::uint8_t*, cudaStream_t);

    // Configuration buffers use the same robot-major layout as BatchState:
    // values[environment * dofs + dof]. The input and
    // output pointers are device pointers owned by the caller. This keeps the
    // algorithms useful with application-managed state buffers while the
    // three-argument overloads below operate on Batch's current q/v buffers.
    template <class T>
    inline void integrate(
        const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt, T* q_next)
    {
        integrate(model, batch, q, v, dt, q_next, nullptr);
    }

    template <class T> inline void integrate(const DeviceModel<T>& model, Batch<T>& batch, T dt)
    {
        integrate(model, batch, batch.q_data(), batch.v_data(), dt, batch.q_data(), nullptr);
    }

    template <class T>
    inline void interpolate(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, T* q_interpolated)
    {
        interpolate(model, batch, q_from, q_to, alpha, q_interpolated, nullptr);
    }

    template <class T>
    inline void difference(
        const DeviceModel<T>& model, Batch<T>& batch, const T* q_from, const T* q_to, T* v)
    {
        difference(model, batch, q_from, q_to, v, nullptr);
    }

    template <class T>
    inline void distance(
        const DeviceModel<T>& model, Batch<T>& batch, const T* q_from, const T* q_to, T* output)
    {
        distance(model, batch, q_from, q_to, output, nullptr);
    }

    template <class T> inline void zero(const DeviceModel<T>& model, Batch<T>& batch, T* q)
    {
        zero(model, batch, q, nullptr);
    }

    /** @brief Alias of `zero`, matching scalar `articulus::zero_configuration`. */
    template <class T>
    inline void zero_configuration(
        const DeviceModel<T>& model, Batch<T>& batch, T* q, cudaStream_t stream = nullptr)
    {
        zero(model, batch, q, stream);
    }

    /** @brief Alias of `neutral`, matching scalar `articulus::neutral_configuration`. */
    template <class T>
    inline void neutral_configuration(
        const DeviceModel<T>& model, Batch<T>& batch, T* q, cudaStream_t stream = nullptr)
    {
        neutral(model, batch, q, stream);
    }

    template <class T> inline void zero(const DeviceModel<T>& model, Batch<T>& batch)
    {
        zero(model, batch, batch.q_data(), nullptr);
    }

    template <class T> inline void neutral(const DeviceModel<T>& model, Batch<T>& batch, T* q)
    {
        neutral(model, batch, q, nullptr);
    }

    template <class T> inline void neutral(const DeviceModel<T>& model, Batch<T>& batch)
    {
        neutral(model, batch, batch.q_data(), nullptr);
    }

    template <class T>
    inline void random_configuration(
        const DeviceModel<T>& model, Batch<T>& batch, std::uint64_t seed, T* q, T unbounded_range)
    {
        random_configuration(model, batch, seed, q, unbounded_range, nullptr);
    }

    template <class T>
    inline void random_configuration(
        const DeviceModel<T>& model, Batch<T>& batch, std::uint64_t seed, T* q)
    {
        random_configuration(model, batch, seed, q, T(1), nullptr);
    }

    template <class T>
    inline void random_configuration(
        const DeviceModel<T>& model, Batch<T>& batch, std::uint64_t seed, T unbounded_range = T(1))
    {
        random_configuration(model, batch, seed, batch.q_data(), unbounded_range, nullptr);
    }

    template <class T>
    inline void is_configuration_valid(
        const DeviceModel<T>& model, Batch<T>& batch, const T* q, T tolerance, std::uint8_t* output)
    {
        is_configuration_valid(model, batch, q, tolerance, output, nullptr);
    }

    template <class T>
    inline void is_configuration_valid(
        const DeviceModel<T>& model, Batch<T>& batch, const T* q, std::uint8_t* output)
    {
        is_configuration_valid(
            model, batch, q, T(10) * math::constants<T>::sqrt_epsilon, output, nullptr);
    }

    extern template void integrate<float>(const DeviceModel<float>&, Batch<float>&, const float*,
        const float*, float, float*, cudaStream_t);
    extern template void integrate<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, const double*, double, double*, cudaStream_t);
    extern template void interpolate<float>(const DeviceModel<float>&, Batch<float>&, const float*,
        const float*, float, float*, cudaStream_t);
    extern template void interpolate<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, const double*, double, double*, cudaStream_t);
    extern template void difference<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    extern template void difference<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, const double*, double*, cudaStream_t);
    extern template void distance<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    extern template void distance<double>(const DeviceModel<double>&, Batch<double>&, const double*,
        const double*, double*, cudaStream_t);
    extern template void zero<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void zero<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void neutral<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void neutral<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void random_configuration<float>(
        const DeviceModel<float>&, Batch<float>&, std::uint64_t, float*, float, cudaStream_t);
    extern template void random_configuration<double>(
        const DeviceModel<double>&, Batch<double>&, std::uint64_t, double*, double, cudaStream_t);
    extern template void is_configuration_valid<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float, std::uint8_t*, cudaStream_t);
    extern template void is_configuration_valid<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, double, std::uint8_t*, cudaStream_t);

} // namespace articulus::cuda
