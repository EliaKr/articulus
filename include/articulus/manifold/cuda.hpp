#pragma once

// clang-format off
/**
 * @file cuda.hpp
 * @brief CUDA kernels for the SE(3)/SO(3)/SE(2) manifold decoders (`exp`, `from_gram_schmidt`)
 * and their JVPs/VJPs.
 *
 * @details Every one of `SE3<T>`/`SO3<T>`/`SE2<T>`'s relevant methods is already qualified
 * `ARTICULUS_HD` (host and device) -- these kernels do not reimplement any math, they only call
 * that existing, already-validated code once per thread, one thread per (batch) robot. There is
 * no batch container here: every function takes a raw `(batch, dims)` row-major buffer directly
 * (the robot-major layout of the dynamics `Batch<T>` and of a PyTorch tensor).
 */
// clang-format on

#include <articulus/manifold/jvp_group.hpp>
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
    template <class T> void se3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `se3_gram_schmidt`: `dtau[i] = SE3<T>::from_gram_schmidt_jvp(z[i], dz[i])`.
    template <class T>
    void se3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `se3_gram_schmidt`: `z_bar[i] = SE3<T>::from_gram_schmidt_vjp(z[i], tau_bar[i])`.
    template <class T>
    void se3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void se3_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void se3_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void se3_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    extern template void se3_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se3_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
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
    template <class T> void so3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `so3_gram_schmidt`.
    template <class T>
    void so3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `so3_gram_schmidt`.
    template <class T>
    void so3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void so3_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void so3_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void so3_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    extern template void so3_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void so3_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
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
    template <class T> void se2_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream);

    /// JVP of `se2_gram_schmidt`.
    template <class T>
    void se2_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream);

    /// VJP of `se2_gram_schmidt`.
    template <class T>
    void se2_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream);

    extern template void se2_exp<float>(float*, const float*, int, cudaStream_t);
    extern template void se2_exp<double>(double*, const double*, int, cudaStream_t);
    extern template void se2_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    extern template void se2_exp_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    extern template void se2_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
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

    /// The Lie groups of `manifold_apply`.
    enum class ManifoldGroup
    {
        se3,
        so3,
        se2
    };

    /// The operations of `manifold_apply`. With `V`, `D` and `P` the dimensions of a group's value,
    /// tangent and point, and each buffer `(batch, dims)`:
    /// - `compose`: `(out V; a V, b V)`, `compose_jvp`: `(out D; b V, da D, db D)`,
    ///   `compose_vjp`: `(a_bar D, b_bar D; b V, cotangent D)`;
    /// - `inverse`: `(out V; pose V)`, `inverse_jvp`: `(out D; pose V, dtau D)`,
    ///   `inverse_vjp`: `(out D; pose V, y_bar D)`;
    /// - `act`: `(out P; pose V, point P)`, `act_jvp`: `(out P; pose V, point P, dtau D, dpoint
    /// P)`,
    ///   `act_vjp`: `(tau_bar D, point_bar P; pose V, point P, y_bar P)`;
    /// - `log`: `(out D; p V, q V)`, the logarithm of `q^-1 p`,
    ///   `log_jvp`: `(out D; p V, q V, dp D, dq D)`, `log_vjp`: `(p_bar D, q_bar D; p V, q V, r_bar
    ///   D)`;
    /// - `adjoint` and `adjoint_transpose`: `(out D; pose V, twist D)`.
    enum class ManifoldOperation
    {
        compose,
        compose_jvp,
        compose_vjp,
        inverse,
        inverse_jvp,
        inverse_vjp,
        act,
        act_jvp,
        act_vjp,
        log,
        log_jvp,
        log_vjp,
        adjoint,
        adjoint_transpose
    };

    /**
     * @brief One manifold operation per thread, one thread per element, asynchronous on `stream`.
     *
     * `out1` and the inputs an operation does not take are ignored. See `ManifoldOperation`.
     */
    template <class T>
    void manifold_apply(ManifoldGroup group, ManifoldOperation operation, T* out0, T* out1,
        const T* in0, const T* in1, const T* in2, const T* in3, int batch, cudaStream_t stream);

    extern template void manifold_apply<float>(ManifoldGroup, ManifoldOperation, float*, float*,
        const float*, const float*, const float*, const float*, int, cudaStream_t);
    extern template void manifold_apply<double>(ManifoldGroup, ManifoldOperation, double*, double*,
        const double*, const double*, const double*, const double*, int, cudaStream_t);

    /**
     * @brief Fused primal + multi-tangent JVP for manifold operations on CUDA.
     *
     * One thread per primal element `i = 0 .. primal_batch - 1`: computes primal output and
     * precomputes the group's Jacobian/adjoint/basis once, then applies it across `count` tangents.
     */
    template <class T>
    void manifold_jvp_group(ManifoldGroup group, manifold_detail::JvpGroupOp operation,
        T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1,
        int primal_batch, int count, cudaStream_t stream);

    extern template void manifold_jvp_group<float>(ManifoldGroup, manifold_detail::JvpGroupOp,
        float*, float*, const float*, const float*, const float*, const float*, int, int,
        cudaStream_t);
    extern template void manifold_jvp_group<double>(ManifoldGroup, manifold_detail::JvpGroupOp,
        double*, double*, const double*, const double*, const double*, const double*, int, int,
        cudaStream_t);

} // namespace articulus::cuda
