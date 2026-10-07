#include <articulus/manifold/cuda.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        // ARTICULUS_HD-qualified pack/unpack helpers, mirroring python/src/manifold.cpp's own
        // unpack_twist/pack_pose/pack_twist exactly (field order, pose layout
        // (quaternion[w,x,y,z], translation[3]), twist layout (angular[3], linear[3])) --
        // duplicated here rather than shared, since manifold.cpp's own copies are host-only and
        // this file is compiled by nvcc; see the plan's "pack/unpack helper location" note.

        template <class T> ARTICULUS_HD Twist6<T> unpack_twist(const T* t)
        {
            return { { t[0], t[1], t[2] }, { t[3], t[4], t[5] } };
        }

        template <class T> ARTICULUS_HD void pack_twist(const Twist6<T>& twist, T* out)
        {
            out[0] = twist.angular.x;
            out[1] = twist.angular.y;
            out[2] = twist.angular.z;
            out[3] = twist.linear.x;
            out[4] = twist.linear.y;
            out[5] = twist.linear.z;
        }

        template <class T> ARTICULUS_HD void pack_pose(const SE3<T>& pose, T* out)
        {
            const Quaternion<T> quaternion = pose.rotation.quaternion();
            out[0] = quaternion.w;
            out[1] = quaternion.x;
            out[2] = quaternion.y;
            out[3] = quaternion.z;
            out[4] = pose.translation.x;
            out[5] = pose.translation.y;
            out[6] = pose.translation.z;
        }

        template <class T> ARTICULUS_HD Vec3<T> unpack_vec3(const T* p)
        {
            return { p[0], p[1], p[2] };
        }

        template <class T> ARTICULUS_HD void pack_vec3(const Vec3<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
            out[2] = v.z;
        }

        template <class T> ARTICULUS_HD GramSchmidtTangent<T> unpack_gram_schmidt(const T* z)
        {
            return { unpack_vec3(z), unpack_vec3(z + 3), unpack_vec3(z + 6) };
        }

        template <class T> ARTICULUS_HD void pack_gram_schmidt(const GramSchmidtTangent<T>& z, T* out)
        {
            pack_vec3(z.a, out);
            pack_vec3(z.b, out + 3);
            pack_vec3(z.t, out + 6);
        }

        template <class T> __global__ void se3_exp_kernel(T* pose, const T* xi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_pose(SE3<T>::exp(unpack_twist(xi + 6 * i)), pose + 7 * i);
        }

        template <class T>
        __global__ void se3_exp_jvp_kernel(T* dtau, const T* xi, const T* dxi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_twist(SE3<T>::exp_right_jacobian_action(
                           unpack_twist(xi + 6 * i), unpack_twist(dxi + 6 * i)),
                dtau + 6 * i);
        }

        template <class T>
        __global__ void se3_exp_vjp_kernel(T* xi_bar, const T* xi, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_twist(SE3<T>::exp_right_jacobian_transpose_action(
                           unpack_twist(xi + 6 * i), unpack_twist(tau_bar + 6 * i)),
                xi_bar + 6 * i);
        }

        template <class T> __global__ void se3_gram_schmidt_kernel(T* pose, const T* z, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_pose(SE3<T>::from_gram_schmidt(unpack_gram_schmidt(z + 9 * i)), pose + 7 * i);
        }

        template <class T>
        __global__ void se3_gram_schmidt_jvp_kernel(
            T* dtau, const T* z, const T* dz, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_twist(SE3<T>::from_gram_schmidt_jvp(
                           unpack_gram_schmidt(z + 9 * i), unpack_gram_schmidt(dz + 9 * i)),
                dtau + 6 * i);
        }

        template <class T>
        __global__ void se3_gram_schmidt_vjp_kernel(
            T* z_bar, const T* z, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            pack_gram_schmidt(SE3<T>::from_gram_schmidt_vjp(
                                  unpack_gram_schmidt(z + 9 * i), unpack_twist(tau_bar + 6 * i)),
                z_bar + 9 * i);
        }

    } // namespace

    template <class T> void se3_exp(T* pose, const T* xi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se3_exp_kernel<T>, stream, "se3_exp", pose, xi, batch);
    }

    template <class T>
    void se3_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, se3_exp_jvp_kernel<T>, stream, "se3_exp_jvp", dtau, xi, dxi, batch);
    }

    template <class T>
    void se3_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se3_exp_vjp_kernel<T>, stream, "se3_exp_vjp", xi_bar,
            xi, tau_bar, batch);
    }

    template <class T> void se3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, se3_gram_schmidt_kernel<T>, stream, "se3_gram_schmidt", pose, z, batch);
    }

    template <class T>
    void se3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se3_gram_schmidt_jvp_kernel<T>, stream,
            "se3_gram_schmidt_jvp", dtau, z, dz, batch);
    }

    template <class T>
    void se3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se3_gram_schmidt_vjp_kernel<T>, stream,
            "se3_gram_schmidt_vjp", z_bar, z, tau_bar, batch);
    }

    template void se3_exp<float>(float*, const float*, int, cudaStream_t);
    template void se3_exp<double>(double*, const double*, int, cudaStream_t);
    template void se3_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void se3_exp_jvp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void se3_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void se3_exp_vjp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void se3_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    template void se3_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    template void se3_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void se3_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    template void se3_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void se3_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

} // namespace articulus::cuda
