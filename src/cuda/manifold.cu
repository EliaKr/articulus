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

        template <class T>
        ARTICULUS_HD void pack_gram_schmidt(const GramSchmidtTangent<T>& z, T* out)
        {
            pack_vec3(z.a, out);
            pack_vec3(z.b, out + 3);
            pack_vec3(z.t, out + 6);
        }

        template <class T> ARTICULUS_HD SO3<T> unpack_so3(const T* q)
        {
            const Quaternion<T> quaternion { q[0], q[1], q[2], q[3] };
            return SO3<T>(quaternion.matrix());
        }

        template <class T> ARTICULUS_HD void pack_so3(const SO3<T>& rotation, T* out)
        {
            const Quaternion<T> quaternion = rotation.quaternion();
            out[0] = quaternion.w;
            out[1] = quaternion.x;
            out[2] = quaternion.y;
            out[3] = quaternion.z;
        }

        template <class T>
        ARTICULUS_HD RotationGramSchmidtTangent<T> unpack_rotation_gram_schmidt(const T* z)
        {
            return { unpack_vec3(z), unpack_vec3(z + 3) };
        }

        template <class T>
        ARTICULUS_HD void pack_rotation_gram_schmidt(const RotationGramSchmidtTangent<T>& z, T* out)
        {
            pack_vec3(z.a, out);
            pack_vec3(z.b, out + 3);
        }

        template <class T> ARTICULUS_HD SE2<T> unpack_se2(const T* q)
        {
            return { SO2<T>(q[0]), { q[1], q[2] } };
        }

        template <class T> ARTICULUS_HD void pack_se2(const SE2<T>& pose, T* out)
        {
            out[0] = pose.rotation.angle;
            out[1] = pose.translation.x;
            out[2] = pose.translation.y;
        }

        template <class T> ARTICULUS_HD Twist3<T> unpack_twist3(const T* t)
        {
            return { t[0], { t[1], t[2] } };
        }

        template <class T> ARTICULUS_HD void pack_twist3(const Twist3<T>& twist, T* out)
        {
            out[0] = twist.angular;
            out[1] = twist.linear.x;
            out[2] = twist.linear.y;
        }

        template <class T> ARTICULUS_HD Vec2<T> unpack_vec2(const T* p) { return { p[0], p[1] }; }

        template <class T> ARTICULUS_HD void pack_vec2(const Vec2<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
        }

        template <class T>
        ARTICULUS_HD PlanarGramSchmidtTangent<T> unpack_planar_gram_schmidt(const T* z)
        {
            return { unpack_vec2(z), unpack_vec2(z + 2) };
        }

        template <class T>
        ARTICULUS_HD void pack_planar_gram_schmidt(const PlanarGramSchmidtTangent<T>& z, T* out)
        {
            pack_vec2(z.a, out);
            pack_vec2(z.t, out + 2);
        }

        template <class T> __global__ void se3_exp_kernel(T* pose, const T* xi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_pose(SE3<T>::exp(unpack_twist(xi + 6 * idx)), pose + 7 * idx);
        }

        template <class T>
        __global__ void se3_exp_jvp_kernel(T* dtau, const T* xi, const T* dxi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist(SE3<T>::exp_right_jacobian_action(
                           unpack_twist(xi + 6 * idx), unpack_twist(dxi + 6 * idx)),
                dtau + 6 * idx);
        }

        template <class T>
        __global__ void se3_exp_vjp_kernel(T* xi_bar, const T* xi, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist(SE3<T>::exp_right_jacobian_transpose_action(
                           unpack_twist(xi + 6 * idx), unpack_twist(tau_bar + 6 * idx)),
                xi_bar + 6 * idx);
        }

        template <class T> __global__ void se3_gram_schmidt_kernel(T* pose, const T* z, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_pose(SE3<T>::from_gram_schmidt(unpack_gram_schmidt(z + 9 * idx)), pose + 7 * idx);
        }

        template <class T>
        __global__ void se3_gram_schmidt_jvp_kernel(T* dtau, const T* z, const T* dz, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist(SE3<T>::from_gram_schmidt_jvp(
                           unpack_gram_schmidt(z + 9 * idx), unpack_gram_schmidt(dz + 9 * idx)),
                dtau + 6 * idx);
        }

        template <class T>
        __global__ void se3_gram_schmidt_vjp_kernel(
            T* z_bar, const T* z, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_gram_schmidt(SE3<T>::from_gram_schmidt_vjp(unpack_gram_schmidt(z + 9 * idx),
                                  unpack_twist(tau_bar + 6 * idx)),
                z_bar + 9 * idx);
        }

        template <class T> __global__ void so3_exp_kernel(T* pose, const T* xi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_so3(SO3<T>::exp(unpack_vec3(xi + 3 * idx)), pose + 4 * idx);
        }

        template <class T>
        __global__ void so3_exp_jvp_kernel(T* dtau, const T* xi, const T* dxi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_vec3(SO3<T>::exp_right_jacobian_action(
                          unpack_vec3(xi + 3 * idx), unpack_vec3(dxi + 3 * idx)),
                dtau + 3 * idx);
        }

        template <class T>
        __global__ void so3_exp_vjp_kernel(T* xi_bar, const T* xi, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_vec3(SO3<T>::exp_right_jacobian_transpose_action(
                          unpack_vec3(xi + 3 * idx), unpack_vec3(tau_bar + 3 * idx)),
                xi_bar + 3 * idx);
        }

        template <class T> __global__ void so3_gram_schmidt_kernel(T* pose, const T* z, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_so3(SO3<T>::from_gram_schmidt(unpack_rotation_gram_schmidt(z + 6 * idx)),
                pose + 4 * idx);
        }

        template <class T>
        __global__ void so3_gram_schmidt_jvp_kernel(T* dtau, const T* z, const T* dz, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_vec3(SO3<T>::from_gram_schmidt_jvp(unpack_rotation_gram_schmidt(z + 6 * idx),
                          unpack_rotation_gram_schmidt(dz + 6 * idx)),
                dtau + 3 * idx);
        }

        template <class T>
        __global__ void so3_gram_schmidt_vjp_kernel(
            T* z_bar, const T* z, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_rotation_gram_schmidt(
                SO3<T>::from_gram_schmidt_vjp(
                    unpack_rotation_gram_schmidt(z + 6 * idx), unpack_vec3(tau_bar + 3 * idx)),
                z_bar + 6 * idx);
        }

        template <class T> __global__ void se2_exp_kernel(T* pose, const T* xi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_se2(SE2<T>::exp(unpack_twist3(xi + 3 * idx)), pose + 3 * idx);
        }

        template <class T>
        __global__ void se2_exp_jvp_kernel(T* dtau, const T* xi, const T* dxi, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist3(SE2<T>::exp_right_jacobian_action(
                            unpack_twist3(xi + 3 * idx), unpack_twist3(dxi + 3 * idx)),
                dtau + 3 * idx);
        }

        template <class T>
        __global__ void se2_exp_vjp_kernel(T* xi_bar, const T* xi, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist3(SE2<T>::exp_right_jacobian_transpose_action(
                            unpack_twist3(xi + 3 * idx), unpack_twist3(tau_bar + 3 * idx)),
                xi_bar + 3 * idx);
        }

        template <class T> __global__ void se2_gram_schmidt_kernel(T* pose, const T* z, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_se2(
                SE2<T>::from_gram_schmidt(unpack_planar_gram_schmidt(z + 4 * idx)), pose + 3 * idx);
        }

        template <class T>
        __global__ void se2_gram_schmidt_jvp_kernel(T* dtau, const T* z, const T* dz, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_twist3(SE2<T>::from_gram_schmidt_jvp(unpack_planar_gram_schmidt(z + 4 * idx),
                            unpack_planar_gram_schmidt(dz + 4 * idx)),
                dtau + 3 * idx);
        }

        template <class T>
        __global__ void se2_gram_schmidt_vjp_kernel(
            T* z_bar, const T* z, const T* tau_bar, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            pack_planar_gram_schmidt(
                SE2<T>::from_gram_schmidt_vjp(
                    unpack_planar_gram_schmidt(z + 4 * idx), unpack_twist3(tau_bar + 3 * idx)),
                z_bar + 4 * idx);
        }

        template <class T> ARTICULUS_HD SE3<T> unpack_pose(const T* p)
        {
            return { unpack_so3(p), { p[4], p[5], p[6] } };
        }

        // What the generic kernels below need from a group: its type, the sizes of a value, a
        // tangent and a point, and how to read and write them.
        template <class T> struct Se3Layout
        {
            using Group = SE3<T>;
            static constexpr int value = 7;
            static constexpr int tangent = 6;
            static constexpr int point = 3;
            static ARTICULUS_HD Group read(const T* p) { return unpack_pose(p); }
            static ARTICULUS_HD void write(const Group& g, T* out) { pack_pose(g, out); }
            static ARTICULUS_HD auto read_tangent(const T* p) { return unpack_twist(p); }

            static ARTICULUS_HD void write_tangent(const Twist6<T>& t, T* out)
            {
                pack_twist(t, out);
            }

            static ARTICULUS_HD auto read_point(const T* p) { return unpack_vec3(p); }
            static ARTICULUS_HD void write_point(const Vec3<T>& v, T* out) { pack_vec3(v, out); }
        };

        template <class T> struct So3Layout
        {
            using Group = SO3<T>;
            static constexpr int value = 4;
            static constexpr int tangent = 3;
            static constexpr int point = 3;
            static ARTICULUS_HD Group read(const T* p) { return unpack_so3(p); }
            static ARTICULUS_HD void write(const Group& g, T* out) { pack_so3(g, out); }
            static ARTICULUS_HD auto read_tangent(const T* p) { return unpack_vec3(p); }
            static ARTICULUS_HD void write_tangent(const Vec3<T>& t, T* out) { pack_vec3(t, out); }
            static ARTICULUS_HD auto read_point(const T* p) { return unpack_vec3(p); }
            static ARTICULUS_HD void write_point(const Vec3<T>& v, T* out) { pack_vec3(v, out); }
        };

        template <class T> struct Se2Layout
        {
            using Group = SE2<T>;
            static constexpr int value = 3;
            static constexpr int tangent = 3;
            static constexpr int point = 2;
            static ARTICULUS_HD Group read(const T* p) { return unpack_se2(p); }
            static ARTICULUS_HD void write(const Group& g, T* out) { pack_se2(g, out); }
            static ARTICULUS_HD auto read_tangent(const T* p) { return unpack_twist3(p); }

            static ARTICULUS_HD void write_tangent(const Twist3<T>& t, T* out)
            {
                pack_twist3(t, out);
            }

            static ARTICULUS_HD auto read_point(const T* p) { return unpack_vec2(p); }
            static ARTICULUS_HD void write_point(const Vec2<T>& v, T* out) { pack_vec2(v, out); }
        };

        template <class L, class T>
        __global__ void manifold_kernel(ManifoldOperation operation, T* out0, T* out1, const T* in0,
            const T* in1, const T* in2, const T* in3, int batch)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            using Group = typename L::Group;
            constexpr std::size_t V = L::value;
            constexpr std::size_t D = L::tangent;
            constexpr std::size_t P = L::point;
            switch (operation) {
            case ManifoldOperation::compose:
                L::write(L::read(in0 + V * idx) * L::read(in1 + V * idx), out0 + V * idx);
                break;
            case ManifoldOperation::compose_jvp:
                L::write_tangent(
                    Group::compose_jvp(L::read(in0 + V * idx), L::read_tangent(in1 + D * idx),
                        L::read_tangent(in2 + D * idx)),
                    out0 + D * idx);
                break;
            case ManifoldOperation::compose_vjp: {
                const auto result
                    = Group::compose_vjp(L::read(in0 + V * idx), L::read_tangent(in1 + D * idx));
                L::write_tangent(result.first, out0 + D * idx);
                L::write_tangent(result.second, out1 + D * idx);
                break;
            }
            case ManifoldOperation::inverse:
                L::write(L::read(in0 + V * idx).inverse(), out0 + V * idx);
                break;
            case ManifoldOperation::inverse_jvp:
                L::write_tangent(L::read(in0 + V * idx).inverse_jvp(L::read_tangent(in1 + D * idx)),
                    out0 + D * idx);
                break;
            case ManifoldOperation::inverse_vjp:
                L::write_tangent(L::read(in0 + V * idx).inverse_vjp(L::read_tangent(in1 + D * idx)),
                    out0 + D * idx);
                break;
            case ManifoldOperation::act:
                L::write_point(
                    L::read(in0 + V * idx).act(L::read_point(in1 + P * idx)), out0 + P * idx);
                break;
            case ManifoldOperation::act_jvp:
                L::write_point(
                    L::read(in0 + V * idx)
                        .act_jvp(L::read_point(in1 + P * idx), L::read_tangent(in2 + D * idx),
                            L::read_point(in3 + P * idx)),
                    out0 + P * idx);
                break;
            case ManifoldOperation::act_vjp: {
                const auto result
                    = L::read(in0 + V * idx)
                          .act_vjp(L::read_point(in1 + P * idx), L::read_point(in2 + P * idx));
                L::write_tangent(result.first, out0 + D * idx);
                L::write_point(result.second, out1 + P * idx);
                break;
            }
            case ManifoldOperation::log:
                L::write_tangent(
                    Group::log(L::read(in0 + V * idx), L::read(in1 + V * idx)), out0 + D * idx);
                break;
            case ManifoldOperation::log_jvp:
                L::write_tangent(
                    Group::log_jvp(L::read(in0 + V * idx), L::read(in1 + V * idx),
                        L::read_tangent(in2 + D * idx), L::read_tangent(in3 + D * idx)),
                    out0 + D * idx);
                break;
            case ManifoldOperation::log_vjp: {
                const auto result = Group::log_vjp(
                    L::read(in0 + V * idx), L::read(in1 + V * idx), L::read_tangent(in2 + D * idx));
                L::write_tangent(result.first, out0 + D * idx);
                L::write_tangent(result.second, out1 + D * idx);
                break;
            }
            case ManifoldOperation::adjoint:
                L::write_tangent(
                    L::read(in0 + V * idx).adjoint(L::read_tangent(in1 + D * idx)), out0 + D * idx);
                break;
            case ManifoldOperation::adjoint_transpose:
                L::write_tangent(
                    L::read(in0 + V * idx).adjoint_transpose(L::read_tangent(in1 + D * idx)),
                    out0 + D * idx);
                break;
            }
        }

        template <ManifoldGroup Group, class T>
        __global__ void manifold_jvp_group_kernel(manifold_detail::JvpGroupOp operation,
            T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1,
            int primal_batch, int count)
        {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= primal_batch) {
                return;
            }
            const std::size_t idx = static_cast<std::size_t>(i);
            if constexpr (Group == ManifoldGroup::se3) {
                manifold_detail::se3_jvp_group_elem(
                    operation, idx, count, out_primal, out_tangent, in0, in1, d0, d1);
            } else if constexpr (Group == ManifoldGroup::so3) {
                manifold_detail::so3_jvp_group_elem(
                    operation, idx, count, out_primal, out_tangent, in0, in1, d0, d1);
            } else {
                manifold_detail::se2_jvp_group_elem(
                    operation, idx, count, out_primal, out_tangent, in0, in1, d0, d1);
            }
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
        detail::launch_kernel(
            batch, 256, se3_exp_vjp_kernel<T>, stream, "se3_exp_vjp", xi_bar, xi, tau_bar, batch);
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

    template <class T> void so3_exp(T* pose, const T* xi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, so3_exp_kernel<T>, stream, "so3_exp", pose, xi, batch);
    }

    template <class T>
    void so3_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, so3_exp_jvp_kernel<T>, stream, "so3_exp_jvp", dtau, xi, dxi, batch);
    }

    template <class T>
    void so3_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, so3_exp_vjp_kernel<T>, stream, "so3_exp_vjp", xi_bar, xi, tau_bar, batch);
    }

    template <class T> void so3_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, so3_gram_schmidt_kernel<T>, stream, "so3_gram_schmidt", pose, z, batch);
    }

    template <class T>
    void so3_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, so3_gram_schmidt_jvp_kernel<T>, stream,
            "so3_gram_schmidt_jvp", dtau, z, dz, batch);
    }

    template <class T>
    void so3_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, so3_gram_schmidt_vjp_kernel<T>, stream,
            "so3_gram_schmidt_vjp", z_bar, z, tau_bar, batch);
    }

    template void so3_exp<float>(float*, const float*, int, cudaStream_t);
    template void so3_exp<double>(double*, const double*, int, cudaStream_t);
    template void so3_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void so3_exp_jvp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void so3_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void so3_exp_vjp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void so3_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    template void so3_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    template void so3_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void so3_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    template void so3_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void so3_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

    template <class T> void se2_exp(T* pose, const T* xi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se2_exp_kernel<T>, stream, "se2_exp", pose, xi, batch);
    }

    template <class T>
    void se2_exp_jvp(T* dtau, const T* xi, const T* dxi, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, se2_exp_jvp_kernel<T>, stream, "se2_exp_jvp", dtau, xi, dxi, batch);
    }

    template <class T>
    void se2_exp_vjp(T* xi_bar, const T* xi, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, se2_exp_vjp_kernel<T>, stream, "se2_exp_vjp", xi_bar, xi, tau_bar, batch);
    }

    template <class T> void se2_gram_schmidt(T* pose, const T* z, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(
            batch, 256, se2_gram_schmidt_kernel<T>, stream, "se2_gram_schmidt", pose, z, batch);
    }

    template <class T>
    void se2_gram_schmidt_jvp(T* dtau, const T* z, const T* dz, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se2_gram_schmidt_jvp_kernel<T>, stream,
            "se2_gram_schmidt_jvp", dtau, z, dz, batch);
    }

    template <class T>
    void se2_gram_schmidt_vjp(
        T* z_bar, const T* z, const T* tau_bar, int batch, cudaStream_t stream)
    {
        detail::launch_kernel(batch, 256, se2_gram_schmidt_vjp_kernel<T>, stream,
            "se2_gram_schmidt_vjp", z_bar, z, tau_bar, batch);
    }

    template void se2_exp<float>(float*, const float*, int, cudaStream_t);
    template void se2_exp<double>(double*, const double*, int, cudaStream_t);
    template void se2_exp_jvp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void se2_exp_jvp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void se2_exp_vjp<float>(float*, const float*, const float*, int, cudaStream_t);
    template void se2_exp_vjp<double>(double*, const double*, const double*, int, cudaStream_t);
    template void se2_gram_schmidt<float>(float*, const float*, int, cudaStream_t);
    template void se2_gram_schmidt<double>(double*, const double*, int, cudaStream_t);
    template void se2_gram_schmidt_jvp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void se2_gram_schmidt_jvp<double>(
        double*, const double*, const double*, int, cudaStream_t);
    template void se2_gram_schmidt_vjp<float>(
        float*, const float*, const float*, int, cudaStream_t);
    template void se2_gram_schmidt_vjp<double>(
        double*, const double*, const double*, int, cudaStream_t);

    template <class T>
    void manifold_apply(ManifoldGroup group, ManifoldOperation operation, T* out0, T* out1,
        const T* in0, const T* in1, const T* in2, const T* in3, int batch, cudaStream_t stream)
    {
        switch (group) {
        case ManifoldGroup::se3:
            detail::launch_kernel(batch, 256, manifold_kernel<Se3Layout<T>, T>, stream,
                "manifold kernel launch", operation, out0, out1, in0, in1, in2, in3, batch);
            break;
        case ManifoldGroup::so3:
            detail::launch_kernel(batch, 256, manifold_kernel<So3Layout<T>, T>, stream,
                "manifold kernel launch", operation, out0, out1, in0, in1, in2, in3, batch);
            break;
        case ManifoldGroup::se2:
            detail::launch_kernel(batch, 256, manifold_kernel<Se2Layout<T>, T>, stream,
                "manifold kernel launch", operation, out0, out1, in0, in1, in2, in3, batch);
            break;
        }
    }

    template void manifold_apply<float>(ManifoldGroup, ManifoldOperation, float*, float*,
        const float*, const float*, const float*, const float*, int, cudaStream_t);
    template void manifold_apply<double>(ManifoldGroup, ManifoldOperation, double*, double*,
        const double*, const double*, const double*, const double*, int, cudaStream_t);

    template <class T>
    void manifold_jvp_group(ManifoldGroup group, manifold_detail::JvpGroupOp operation,
        T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1,
        int primal_batch, int count, cudaStream_t stream)
    {
        if (primal_batch <= 0 || count <= 0) {
            return;
        }
        switch (group) {
        case ManifoldGroup::se3:
            detail::launch_kernel(primal_batch, 256,
                manifold_jvp_group_kernel<ManifoldGroup::se3, T>, stream,
                "manifold JVP group kernel launch", operation, out_primal, out_tangent, in0, in1,
                d0, d1, primal_batch, count);
            break;
        case ManifoldGroup::so3:
            detail::launch_kernel(primal_batch, 256,
                manifold_jvp_group_kernel<ManifoldGroup::so3, T>, stream,
                "manifold JVP group kernel launch", operation, out_primal, out_tangent, in0, in1,
                d0, d1, primal_batch, count);
            break;
        case ManifoldGroup::se2:
            detail::launch_kernel(primal_batch, 256,
                manifold_jvp_group_kernel<ManifoldGroup::se2, T>, stream,
                "manifold JVP group kernel launch", operation, out_primal, out_tangent, in0, in1,
                d0, d1, primal_batch, count);
            break;
        }
    }

    template void manifold_jvp_group<float>(ManifoldGroup, manifold_detail::JvpGroupOp, float*,
        float*, const float*, const float*, const float*, const float*, int, int, cudaStream_t);
    template void manifold_jvp_group<double>(ManifoldGroup, manifold_detail::JvpGroupOp, double*,
        double*, const double*, const double*, const double*, const double*, int, int,
        cudaStream_t);

} // namespace articulus::cuda
