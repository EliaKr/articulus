#pragma once

// clang-format off
/**
 * @file cuda.hpp
 * @brief CUDA kernels for the SE(3)/SO(3)/SE(2) manifold decoders (`exp`, `from_gram_schmidt`)
 * and their JVPs/VJPs.
 *
 * @details Every one of `SE3<T>`/`SO3<T>`/`SE2<T>`'s relevant methods is already qualified
 * `ARTICULUS_HD` (host and device) -- these kernels do not reimplement any math, they only call
 * that existing, already-validated code once per thread, one thread per (batch) robot. Unlike
 * the dynamics `Batch<T>` (coordinate-major, environment-fastest), there is no batch container
 * here at all: every function takes a raw `(batch, dims)` row-major buffer directly (the same
 * layout a PyTorch tensor already uses), so there is nothing to transpose.
 */
// clang-format on

#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/manifold/so3.hpp>

#include <cuda_runtime.h>

namespace articulus::cuda
{

    /// `pose[i] = SE3<T>::exp(xi[i])`. `xi` is `(batch, 6)`, `pose` is `(batch, 7)`.
    template <class T> void se3_exp(T* pose, const T* xi, int batch, cudaStream_t stream);

    /// JVP of `se3_exp`: `dtau[i] = SE3<T>::exp_right_jacobian_action(xi[i], dxi[i])`.
    template <class T>
    void se3_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream);

    /// VJP of `se3_exp`: `xi_bar[i] = SE3<T>::exp_right_jacobian_transpose_action(xi[i],
    /// tau_bar[i])`.
    template <class T>
    void se3_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream);

    /// `pose[i] = SE3<T>::from_gram_schmidt(z[i])`. `z` is `(batch, 9)` raw coordinates
    /// `(a,b,t)`, `pose` is `(batch, 7)`.
    template <class T>
    void se3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `se3_gram_schmidt`: `dtau[i] = SE3<T>::from_gram_schmidt_jvp(z[i], dz[i])`.
    template <class T>
    void se3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `se3_gram_schmidt`: `z_bar[i] = SE3<T>::from_gram_schmidt_vjp(z[i], tau_bar[i])`.
    template <class T>
    void se3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void se3_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void se3_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void se3_exp_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se3_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se3_exp_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se3_exp_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se3_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    extern template void se3_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    extern template void se3_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se3_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se3_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se3_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

    /// `pose[i] = SO3<T>::exp(xi[i])`. `xi` is `(batch, 3)`, `pose` is `(batch, 4)`.
    template <class T> void so3_exp(T* pose, const T* xi, int batch, cudaStream_t stream);

    /// JVP of `so3_exp`.
    template <class T>
    void so3_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream);

    /// VJP of `so3_exp`.
    template <class T>
    void so3_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream);

    /// `pose[i] = SO3<T>::from_gram_schmidt(z[i])`. `z` is `(batch, 6)` raw coordinates
    /// `(a,b)`, `pose` is `(batch, 4)`.
    template <class T>
    void so3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `so3_gram_schmidt`.
    template <class T>
    void so3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `so3_gram_schmidt`.
    template <class T>
    void so3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void so3_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void so3_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void so3_exp_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void so3_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void so3_exp_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void so3_exp_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void so3_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    extern template void so3_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    extern template void so3_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void so3_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void so3_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void so3_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

    /// `pose[i] = SE2<T>::exp(xi[i])`. `xi` is `(batch, 3)` angular-first, `pose` is `(batch, 3)`
    /// `(angle, translation[2])`.
    template <class T> void se2_exp(T* pose, const T* xi, int batch, cudaStream_t stream);

    /// JVP of `se2_exp`.
    template <class T>
    void se2_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream);

    /// VJP of `se2_exp`.
    template <class T>
    void se2_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream);

    /// `pose[i] = SE2<T>::from_gram_schmidt(z[i])`. `z` is `(batch, 4)` raw coordinates
    /// `(a,t)`, `pose` is `(batch, 3)`.
    template <class T>
    void se2_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `se2_gram_schmidt`.
    template <class T>
    void se2_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `se2_gram_schmidt`.
    template <class T>
    void se2_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void se2_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void se2_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void se2_exp_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se2_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se2_exp_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se2_exp_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se2_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    extern template void se2_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    extern template void se2_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se2_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se2_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    extern template void se2_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

} // namespace articulus::cuda
