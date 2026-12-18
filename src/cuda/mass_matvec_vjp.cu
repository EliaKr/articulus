#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/cuda/mass_matvec_vjp.hpp>

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kept_factors_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <type_traits>

namespace articulus::cuda
{
    namespace
    {

        // mass_matvec_vjp(): one rnea_vjp at (q, v = 0, a = x) with no gravity, seeded
        // with y_bar: see articulus/algorithm/mass_matvec_vjp.hpp. zero_v is a
        // persistent zero buffer: this function has no v of its own, but rnea()'s
        // primal pass still dereferences a real v pointer.
        template <class T, class Context, class Exec = articulus::detail::SerialExec>
        __device__ void mass_matvec_vjp_device(Context& context, const ModelView<T>& model,
            const T* zero_v, const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar, T* discard,
            int env, const Exec& exec = { })
        {
            const int nv = model.nv;
            const std::size_t base = static_cast<std::size_t>(env) * nv;
            // rnea_vjp_reverse() accumulates onto q_bar_output/v_bar_output/a_bar_output
            // with += and requires the caller to zero them first (see
            // detail/core/rnea_vjp.hpp).
            exec.par_for(nv, [&](int dof) {
                q_bar[base + dof] = T(0);
                x_bar[base + dof] = T(0);
                discard[base + dof] = T(0);
            });
            context.v_input = zero_v;
            context.a_input = x;
            context.tau_bar_input = y_bar;
            context.tau_output = y;
            context.q_bar_output = q_bar;
            context.v_bar_output = discard;
            context.a_bar_output = x_bar;
            exec.par_for(context.body_count(), [&](int body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            });
            exec.sync();
            articulus::detail::algorithm_core::rnea_vjp(context, SpatialMotion<T> { }, exec);
        }

        template <class T>
        __host__ __device__ std::size_t mass_vjp_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 5 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + 3 * detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_mass_vjp_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            // Disjoint between JVP and VJP, both fit in 2 motions + 2 forces.
            s.jvp_tangent_velocity = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.vjp_force_cotangent = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(cursor);
            s.vjp_velocity_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_acceleration_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void mass_matvec_vjp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x,
            const T* y_bar, T* y, T* q_bar, T* x_bar, T* discard)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = mass_vjp_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> s
                = carve_mass_vjp_shared<T>(workspace, robot_smem, model.njoints);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, zero_v, x, env, nullptr,
                nullptr };
            context.scratch = s;
            mass_matvec_vjp_device(
                context, model, zero_v, x, y_bar, y, q_bar, x_bar, discard, env, exec);
        }

        template <class T, class Exec>
        __global__ void mass_matvec_jvp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x, const T* dq,
            const T* dx, T* y, T* dy)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = mass_vjp_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> s
                = carve_mass_vjp_shared<T>(workspace, robot_smem, model.njoints);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, zero_v, x, env, nullptr,
                y };
            context.scratch = s;
            context.dq_input = dq;
            context.dv_input = zero_v;
            context.da_input = dx;
            context.dtau_output = dy;
            articulus::detail::algorithm_core::rnea_jvp(context, SpatialMotion<T> { }, exec);
        }

        template <class T>
        __host__ __device__ std::size_t inv_mass_diff_shared_bytes_per_robot(
            int n, int nv, int multi_dof_d_factor_size)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t persistent = detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nvs * sizeof(SpatialForce<T>)) // articulated_U
                + detail::align16(nvs * sizeof(T)) // articulated_u
                + detail::align16(nb * sizeof(T)) // articulated_D_inverse_scalar
                + detail::align16(static_cast<std::size_t>(multi_dof_d_factor_size) * sizeof(T));
            const std::size_t phase1 = detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>));
            const std::size_t phase2 = 5 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + 4 * detail::align16(nb * sizeof(SpatialForce<T>));
            return persistent + (phase1 > phase2 ? phase1 : phase2);
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_inv_mass_diff_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv,
            int multi_dof_d_factor_size)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.articulated_U = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nvs * sizeof(T));
            s.articulated_D_inverse_scalar = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nb * sizeof(T));
            if (multi_dof_d_factor_size > 0) {
                s.articulated_D_factor = reinterpret_cast<T*>(cursor);
                cursor += detail::align16(
                    static_cast<std::size_t>(multi_dof_d_factor_size) * sizeof(T));
            }
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            unsigned char* p2 = cursor;
            s.v = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_velocity = reinterpret_cast<SpatialMotion<T>*>(p2);
            s.vjp_force_cotangent = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialForce<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_velocity_cotangent = reinterpret_cast<SpatialForce<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_acceleration_cotangent = reinterpret_cast<SpatialForce<T>*>(p2);
            return s;
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void inverse_mass_matvec_vjp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x,
            const T* z_bar, T* z, T* q_bar, T* x_bar, T* tau0, T* discard)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = inv_mass_diff_shared_bytes_per_robot<T>(
                model.njoints, model.nv, model.multi_dof_d_factor_size);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> s = carve_inv_mass_diff_shared<T>(
                workspace, robot_smem, model.njoints, model.nv, model.multi_dof_d_factor_size);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof> context {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            context.scratch = s;
            articulus::detail::algorithm_core::initialize_aba_position_only(context, exec);
            const bool ok = articulus::detail::algorithm_core::backward_aba_position_only<
                std::is_same_v<T, double>>(context, exec);
            if (!ok) {
                if (exec.is_leader()) {
                    context.poison(z);
                    context.poison(x_bar);
                    context.poison(q_bar);
                }
                return;
            }

            const int nv = model.nv;
            const std::size_t base = static_cast<std::size_t>(env) * nv;
            exec.par_for(nv, [&](int dof) { z[base + dof] = x[base + dof]; });
            exec.par_for(model.njoints,
                [&](int body) { context.tangent_force(body) = SpatialForce<T> { }; });
            exec.sync();
            context.dtau_output = z;
            context.ddq_output = z;
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context, exec);

            exec.par_for(nv, [&](int dof) { x_bar[base + dof] = z_bar[base + dof]; });
            exec.par_for(model.njoints,
                [&](int body) { context.tangent_force(body) = SpatialForce<T> { }; });
            exec.sync();
            context.dtau_output = x_bar;
            context.ddq_output = x_bar;
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context, exec);

            mass_matvec_vjp_device(
                context, model, zero_v, z, x_bar, tau0, q_bar, discard, discard, env, exec);
            exec.par_for(nv, [&](int dof) { q_bar[base + dof] = -q_bar[base + dof]; });
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void inverse_mass_matvec_jvp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x, const T* dq,
            const T* dx, T* z, T* dz, T* scratch_tau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = inv_mass_diff_shared_bytes_per_robot<T>(
                model.njoints, model.nv, model.multi_dof_d_factor_size);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> s = carve_inv_mass_diff_shared<T>(
                workspace, robot_smem, model.njoints, model.nv, model.multi_dof_d_factor_size);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof> context {
                model, workspace, zero_v, nullptr, env, nullptr, scratch_tau, nullptr, nullptr
            };
            context.scratch = s;
            articulus::detail::algorithm_core::initialize_aba_position_only(context, exec);
            const bool ok = articulus::detail::algorithm_core::backward_aba_position_only<
                std::is_same_v<T, double>>(context, exec);
            if (!ok) {
                if (exec.is_leader()) {
                    context.poison(z);
                    context.poison(dz);
                }
                return;
            }

            const int nv = model.nv;
            const std::size_t base = static_cast<std::size_t>(env) * nv;
            exec.par_for(nv, [&](int dof) { z[base + dof] = x[base + dof]; });
            exec.par_for(model.njoints,
                [&](int body) { context.tangent_force(body) = SpatialForce<T> { }; });
            exec.sync();
            context.dtau_output = z;
            context.ddq_output = z;
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context, exec);

            context.v_input = zero_v;
            context.a_input = z;
            context.tau_output = scratch_tau;
            context.dq_input = dq;
            context.dv_input = zero_v;
            context.da_input = nullptr;
            context.dtau_output = dz;
            articulus::detail::algorithm_core::rnea_jvp(context, SpatialMotion<T> { }, exec);

            exec.par_for(nv, [&](int dof) { dz[base + dof] = dx[base + dof] - dz[base + dof]; });
            exec.par_for(model.njoints,
                [&](int body) { context.tangent_force(body) = SpatialForce<T> { }; });
            exec.sync();
            context.dtau_output = dz;
            context.ddq_output = dz;
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context, exec);
        }

        template <class T>
        __global__ void mass_matvec_vjp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* zero_v, const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar,
            T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, zero_v, x, env, nullptr,
                nullptr };
            mass_matvec_vjp_device(context, model, zero_v, x, y_bar, y, q_bar, x_bar, discard, env);
        }

        template <class T>
        __global__ void mass_matvec_vjp_mimic_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x,
            const T* y_bar, T* y, T* q_bar, T* x_bar, T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, zero_v, x, env, nullptr,
                nullptr };
            mass_matvec_vjp_device(context, model, zero_v, x, y_bar, y, q_bar, x_bar, discard, env);
        }

        // inverse_mass_matvec_vjp(): z = M(q)^-1 . x and w_bar = M(q)^-1 . z_bar (both
        // via aba_jvp's own matrix-free solve against the position-only factorization
        // inverse_mass_matrix() builds, exactly like inverse_mass_matvec_kernel), then
        // q_bar = -mass_matvec_vjp(q, z, w_bar).q_bar and x_bar = w_bar directly (see
        // articulus/algorithm/mass_matvec_vjp.hpp for the identity).
        template <class T>
        __global__ void inverse_mass_matvec_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x,
            const T* z_bar, T* z, T* q_bar, T* x_bar, T* tau0, T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            // The compile-time floating-base block pays off in double (3-5%) but costs
            // this large float kernel 5-10%.
            const bool ok = articulus::detail::algorithm_core::backward_aba_position_only<
                std::is_same_v<T, double>>(context);

            const int nv = model.nv;
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                z[idx] = x[idx];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);

            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                x_bar[idx] = z_bar[idx];
            }
            context.dtau_output = x_bar;
            context.ddq_output = x_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);

            mass_matvec_vjp_device(
                context, model, zero_v, z, x_bar, tau0, q_bar, discard, discard, env);
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                q_bar[idx] = -q_bar[idx];
            }
            if (!ok) {
                context.poison(z);
                context.poison(x_bar);
                context.poison(q_bar);
            }
        }

        template <class T>
        __global__ void inverse_mass_matvec_vjp_mimic_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x,
            const T* z_bar, T* z, T* q_bar, T* x_bar, T* tau0, T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            articulus::detail::algorithm_core::initialize_mimic_clusters(context);
            const bool ok
                = articulus::detail::algorithm_core::backward_aba_clustered<false>(context);

            const int nv = model.nv;
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                z[idx] = x[idx];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);

            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                x_bar[idx] = z_bar[idx];
            }
            context.dtau_output = x_bar;
            context.ddq_output = x_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);

            mass_matvec_vjp_device(
                context, model, zero_v, z, x_bar, tau0, q_bar, discard, discard, env);
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                q_bar[idx] = -q_bar[idx];
            }
            if (!ok) {
                context.poison(z);
                context.poison(x_bar);
                context.poison(q_bar);
            }
        }

        // inverse_mass_matvec_kernel's work with the factorization written into `kept`
        // (algorithm/cuda/detail/aba_factors.hpp), z too (in a's place).
        template <class T, bool HasMimic>
        __global__ void inverse_mass_matvec_keep_factors_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, T* kept, const T* q,
            const T* x, T* z)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::KeptFactorsContext<T, HasMimic, false> context { { model, workspace, nullptr,
                nullptr, env, nullptr, nullptr, nullptr, nullptr } };
            context.layout = layout;
            context.kept = kept;
            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            // Every kept entry is written: the position-only initialization does not
            // reset the joints the way initialize_aba does.
            for (int body = 0; body < context.body_count(); ++body) {
                context.reset_aba_joint(body);
            }
            bool ok;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                ok = articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
            } else {
                ok = articulus::detail::algorithm_core::backward_aba_position_only<
                    std::is_same_v<T, double>>(context);
            }
            const int nv = model.nv;
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                z[idx] = x[idx];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            }
            if (!ok) {
                context.poison(z);
            }
            T* kept_z = layout.a(kept) + static_cast<std::size_t>(env) * nv;
            for (int dof = 0; dof < nv; ++dof) {
                kept_z[dof] = z[static_cast<std::size_t>(env) * nv + dof];
            }
        }

        // inverse_mass_matvec_vjp_kernel from what
        // inverse_mass_matvec_keep_factors_kernel left in `kept`: no factorization, and
        // z the forward's own.
        template <class T, bool HasMimic>
        __global__ void inverse_mass_matvec_vjp_from_factors_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, const T* kept,
            const T* q, const T* zero_v, const T* z_bar, T* q_bar, T* x_bar, T* tau0, T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            // Only the factor accessors' setters write through it, and this kernel calls
            // none.
            T* factors = const_cast<T*>(kept);
            const T* z = layout.a(factors);
            detail::KeptFactorsContext<T, HasMimic, false> context { { model, workspace, nullptr,
                nullptr, env, nullptr, nullptr, nullptr, nullptr } };
            context.layout = layout;
            context.kept = factors;
            const int nv = model.nv;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            // A robot the forward poisoned (a NaN z) stays poisoned.
            bool failed = false;
            for (int dof = 0; dof < nv; ++dof) {
                const T value = z[static_cast<std::size_t>(env) * nv + dof];
                failed = failed || !(value == value);
            }
#endif
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                x_bar[idx] = z_bar[idx];
            }
            context.dtau_output = x_bar;
            context.ddq_output = x_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            }
            mass_matvec_vjp_device(
                context, model, zero_v, z, x_bar, tau0, q_bar, discard, discard, env);
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                q_bar[idx] = -q_bar[idx];
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (failed) {
                context.poison(q_bar);
                context.poison(x_bar);
            }
#endif
        }

        template <class T, bool HasMimic>
        __global__ void mass_matvec_jvp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* zero_v, const T* x, const T* dq, const T* dx, T* y, T* dy)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, zero_v, x, env,
                nullptr, y };
            context.dq_input = dq;
            context.dv_input = zero_v;
            context.da_input = dx;
            context.dtau_output = dy;
            articulus::detail::algorithm_core::rnea_jvp(context, SpatialMotion<T> { });
        }

        template <class T, bool HasMimic>
        __global__ void inverse_mass_matvec_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* zero_v, const T* x, const T* dq,
            const T* dx, T* z, T* dz, T* scratch_tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, zero_v, nullptr, env,
                nullptr, scratch_tau, nullptr, nullptr };
            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            bool ok;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                ok = articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
            } else {
                ok = articulus::detail::algorithm_core::backward_aba_position_only<
                    std::is_same_v<T, double>>(context);
            }

            const int nv = model.nv;
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                z[idx] = x[idx];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            }

            context.v_input = zero_v;
            context.a_input = z;
            context.tau_output = scratch_tau;
            context.dq_input = dq;
            context.dv_input = zero_v;
            context.da_input = nullptr;
            context.dtau_output = dz;
            articulus::detail::algorithm_core::rnea_jvp(context, SpatialMotion<T> { });

            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                dz[idx] = dx[idx] - dz[idx];
            }
            context.dtau_output = dz;
            context.ddq_output = dz;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            }
            if (!ok) {
                context.poison(z);
                context.poison(dz);
            }
        }

    } // namespace

    template <class T>
    void mass_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_inverse_mass_matvec_vjp_scratch_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = mass_vjp_shared_bytes_per_robot<T>(mv.njoints);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::mass_matvec_vjp,
                std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::mass_matvec_vjp, std::is_same_v<T, double>,
                mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec>,
                mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec>,
                mass_matvec_vjp_kernel<T>, false, tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "mass-matvec-VJP warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(), batch.da_data(),
                    batch.inverse_mass_matvec_vjp_y_bar_data(), batch.mass_matvec_Mx_device(),
                    batch.mass_matvec_vjp_q_bar_device(), batch.mass_matvec_vjp_x_bar_device(),
                    batch.vjp_discard_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec>,
                    stream, "mass-matvec-VJP block kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(), batch.da_data(),
                    batch.inverse_mass_matvec_vjp_y_bar_data(), batch.mass_matvec_Mx_device(),
                    batch.mass_matvec_vjp_q_bar_device(), batch.mass_matvec_vjp_x_bar_device(),
                    batch.vjp_discard_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel = mimic ? mass_matvec_vjp_mimic_kernel<T> : mass_matvec_vjp_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_mass_matvec_vjp_threads_(batch), stream,
            "mass-matvec-VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(), batch.da_data(),
            batch.inverse_mass_matvec_vjp_y_bar_data(), batch.mass_matvec_Mx_device(),
            batch.mass_matvec_vjp_q_bar_device(), batch.mass_matvec_vjp_x_bar_device(),
            batch.vjp_discard_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void inverse_mass_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_inverse_mass_matvec_vjp_scratch_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        } else {
            const ModelView<T> mv = batch.model_view();
            const bool multi_dof = mv.multi_dof_d_factor_size > 0;
            const std::size_t smem_per_robot = inv_mass_diff_shared_bytes_per_robot<T>(
                mv.njoints, mv.nv, mv.multi_dof_d_factor_size);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::inverse_mass_matvec_vjp,
                std::is_same_v<T, double>, mv.njoints, false, multi_dof);
            const auto warp_kernel = multi_dof
                ? inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec, true>
                : inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec, false>;
            const auto block_kernel = multi_dof
                ? inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec, true>
                : inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec, false>;
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::inverse_mass_matvec_vjp, std::is_same_v<T, double>, warp_kernel,
                block_kernel, inverse_mass_matvec_vjp_kernel<T>, false, tuning.mult,
                tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                const auto kernel = multi_dof
                    ? inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec, true>
                    : inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::WarpExec, false>;
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                    "inverse-mass-matvec-VJP warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(),
                    batch.dtau_data(), batch.inverse_mass_matvec_vjp_y_bar_data(),
                    batch.inverse_mass_matvec_z_device(),
                    batch.inverse_mass_matvec_vjp_q_bar_device(),
                    batch.inverse_mass_matvec_vjp_x_bar_device(),
                    batch.inverse_mass_matvec_vjp_tau0_device(), batch.vjp_discard_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                const auto kernel = multi_dof
                    ? inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec, true>
                    : inverse_mass_matvec_vjp_multi_regime_kernel<T, detail::BlockExec, false>;
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, kernel, stream, "inverse-mass-matvec-VJP block kernel launch",
                    mv, batch.workspace_view(), batch.q_data(),
                    batch.inverse_mass_matvec_vjp_zero_v_device(), batch.dtau_data(),
                    batch.inverse_mass_matvec_vjp_y_bar_data(),
                    batch.inverse_mass_matvec_z_device(),
                    batch.inverse_mass_matvec_vjp_q_bar_device(),
                    batch.inverse_mass_matvec_vjp_x_bar_device(),
                    batch.inverse_mass_matvec_vjp_tau0_device(), batch.vjp_discard_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel
            = mimic ? inverse_mass_matvec_vjp_mimic_kernel<T> : inverse_mass_matvec_vjp_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_inverse_mass_matvec_vjp_threads_(batch),
            stream, "inverse-mass-matvec-VJP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(),
            batch.dtau_data(), batch.inverse_mass_matvec_vjp_y_bar_data(),
            batch.inverse_mass_matvec_z_device(), batch.inverse_mass_matvec_vjp_q_bar_device(),
            batch.inverse_mass_matvec_vjp_x_bar_device(),
            batch.inverse_mass_matvec_vjp_tau0_device(), batch.vjp_discard_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void mass_matvec_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void mass_matvec_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void inverse_mass_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void inverse_mass_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

    namespace detail
    {

        template <class T>
        void inverse_mass_matvec_keep_factors(
            const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }
            const auto kernel = mimic ? inverse_mass_matvec_keep_factors_kernel<T, true>
                                      : inverse_mass_matvec_keep_factors_kernel<T, false>;
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_inverse_mass_factor_threads_(
                    batch)[0],
                stream, "kept-factor inverse-mass-matvec kernel launch", batch.model_view(),
                batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                batch.dtau_data(), batch.inverse_mass_matvec_z_device());
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        }

        template <class T>
        void inverse_mass_matvec_vjp_from_factors(
            const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
            articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
            articulus::cuda::detail::BatchAccess::ensure_inverse_mass_matvec_vjp_scratch_storage(
                batch);
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }
            const auto kernel = mimic ? inverse_mass_matvec_vjp_from_factors_kernel<T, true>
                                      : inverse_mass_matvec_vjp_from_factors_kernel<T, false>;
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_inverse_mass_factor_threads_(
                    batch)[1],
                stream, "kept-factor inverse-mass-matvec-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                batch.inverse_mass_matvec_vjp_zero_v_device(),
                batch.inverse_mass_matvec_vjp_y_bar_data(),
                batch.inverse_mass_matvec_vjp_q_bar_device(),
                batch.inverse_mass_matvec_vjp_x_bar_device(),
                batch.inverse_mass_matvec_vjp_tau0_device(), batch.vjp_discard_device());
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        }

        template <class T>
        void mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            using Access = DynamicsProductAccess<T>;
            Access::ensure_jvp(batch);
            Access::ensure_mass_vjp(batch);
            const bool mimic = batch.model_view().nmimic > 0;
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot = mass_vjp_shared_bytes_per_robot<T>(mv.njoints);
                const auto tuning = regime_tuning(RegimeOp::mass_matvec_vjp,
                    std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
                const LaunchRegime regime = select_regime_adaptive(batch.launch_config(),
                    batch.batch_size(), mv.njoints, smem_per_robot, RegimeOp::mass_matvec_vjp,
                    std::is_same_v<T, double>, mass_matvec_jvp_multi_regime_kernel<T, WarpExec>,
                    mass_matvec_jvp_multi_regime_kernel<T, BlockExec>, false, tuning.mult);
                if (regime == LaunchRegime::WarpPerItem) {
                    launch_warp_per_item(batch.batch_size(), smem_per_robot,
                        mass_matvec_jvp_multi_regime_kernel<T, WarpExec>, stream,
                        "mass-matvec-JVP warp kernel launch", mv, batch.workspace_view(),
                        batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(),
                        batch.a_data(), batch.dq_data(), batch.da_data(), batch.tau_data(),
                        batch.rnea_jvp_dtau_device());
                    Access::invalidate(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    launch_block_per_item(batch.batch_size(), effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                        mass_matvec_jvp_multi_regime_kernel<T, BlockExec>, stream,
                        "mass-matvec-JVP block kernel launch", mv, batch.workspace_view(),
                        batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(),
                        batch.a_data(), batch.dq_data(), batch.da_data(), batch.tau_data(),
                        batch.rnea_jvp_dtau_device());
                    Access::invalidate(batch);
                    return;
                }
            }
            const auto kernel
                = mimic ? mass_matvec_jvp_kernel<T, true> : mass_matvec_jvp_kernel<T, false>;
            launch_kernel(batch, kernel, Access::extra_threads(batch, 4), stream,
                "mass-matvec-JVP kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(), batch.a_data(),
                batch.dq_data(), batch.da_data(), batch.tau_data(), batch.rnea_jvp_dtau_device());
            Access::invalidate(batch);
        }

        template <class T>
        void inverse_mass_matvec_jvp(
            const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            using Access = DynamicsProductAccess<T>;
            Access::ensure_jvp(batch);
            Access::ensure_mass_vjp(batch);
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                Access::ensure_mimic(batch);
            } else {
                const ModelView<T> mv = batch.model_view();
                const bool multi_dof = mv.multi_dof_d_factor_size > 0;
                const std::size_t smem_per_robot = inv_mass_diff_shared_bytes_per_robot<T>(
                    mv.njoints, mv.nv, mv.multi_dof_d_factor_size);
                const auto tuning = regime_tuning(RegimeOp::inverse_mass_matvec_vjp,
                    std::is_same_v<T, double>, mv.njoints, false, multi_dof);
                const auto warp_kernel = multi_dof
                    ? inverse_mass_matvec_jvp_multi_regime_kernel<T, WarpExec, true>
                    : inverse_mass_matvec_jvp_multi_regime_kernel<T, WarpExec, false>;
                const auto block_kernel = multi_dof
                    ? inverse_mass_matvec_jvp_multi_regime_kernel<T, BlockExec, true>
                    : inverse_mass_matvec_jvp_multi_regime_kernel<T, BlockExec, false>;
                const LaunchRegime regime = select_regime_adaptive(batch.launch_config(),
                    batch.batch_size(), mv.njoints, smem_per_robot,
                    RegimeOp::inverse_mass_matvec_vjp, std::is_same_v<T, double>, warp_kernel,
                    block_kernel, false, tuning.mult);
                if (regime == LaunchRegime::WarpPerItem) {
                    const auto kernel = multi_dof
                        ? inverse_mass_matvec_jvp_multi_regime_kernel<T, WarpExec, true>
                        : inverse_mass_matvec_jvp_multi_regime_kernel<T, WarpExec, false>;
                    launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                        "inverse-mass-matvec-JVP warp kernel launch", mv, batch.workspace_view(),
                        batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(),
                        batch.tau_data(), batch.dq_data(), batch.dtau_data(), batch.a_data(),
                        batch.aba_jvp_da_device(), batch.inverse_mass_matvec_vjp_tau0_device());
                    Access::invalidate(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    const auto kernel = multi_dof
                        ? inverse_mass_matvec_jvp_multi_regime_kernel<T, BlockExec, true>
                        : inverse_mass_matvec_jvp_multi_regime_kernel<T, BlockExec, false>;
                    launch_block_per_item(batch.batch_size(), effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                        kernel, stream, "inverse-mass-matvec-JVP block kernel launch", mv,
                        batch.workspace_view(), batch.q_data(),
                        batch.inverse_mass_matvec_vjp_zero_v_device(), batch.tau_data(),
                        batch.dq_data(), batch.dtau_data(), batch.a_data(),
                        batch.aba_jvp_da_device(), batch.inverse_mass_matvec_vjp_tau0_device());
                    Access::invalidate(batch);
                    return;
                }
            }
            const auto kernel = mimic ? inverse_mass_matvec_jvp_kernel<T, true>
                                      : inverse_mass_matvec_jvp_kernel<T, false>;
            launch_kernel(batch, kernel, Access::extra_threads(batch, 5), stream,
                "inverse-mass-matvec-JVP kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), batch.inverse_mass_matvec_vjp_zero_v_device(), batch.tau_data(),
                batch.dq_data(), batch.dtau_data(), batch.a_data(), batch.aba_jvp_da_device(),
                batch.inverse_mass_matvec_vjp_tau0_device());
            Access::invalidate(batch);
        }

        template void inverse_mass_matvec_keep_factors<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void inverse_mass_matvec_keep_factors<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void inverse_mass_matvec_vjp_from_factors<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void inverse_mass_matvec_vjp_from_factors<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
        template void mass_matvec_jvp<float>(
            const DeviceModel<float>&, Batch<float>&, cudaStream_t);
        template void mass_matvec_jvp<double>(
            const DeviceModel<double>&, Batch<double>&, cudaStream_t);
        template void inverse_mass_matvec_jvp<float>(
            const DeviceModel<float>&, Batch<float>&, cudaStream_t);
        template void inverse_mass_matvec_jvp<double>(
            const DeviceModel<double>&, Batch<double>&, cudaStream_t);

    } // namespace detail

} // namespace articulus::cuda
