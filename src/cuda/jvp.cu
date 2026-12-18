#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matvec.hpp>
#include <articulus/algorithm/cuda/mass_matvec.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/mass_matvec.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/primal_aba.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __host__ __device__ std::size_t rnea_jvp_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 5 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + 2 * detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_rnea_jvp_shared(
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
            s.jvp_tangent_velocity = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void rnea_jvp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const T* dq,
            const T* dv, const T* da, const T* external_forces, const T* external_force_tangents,
            T* tau, T* dtau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = rnea_jvp_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_jvp_shared<T>(workspace, robot_smem, model.njoints);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, tau };
            context.scratch = shared_scratch;
            detail::attach_contacts(context);
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.external_force_tangents = external_force_tangents;
            context.dtau_output = dtau;
            articulus::detail::algorithm_core::rnea_jvp(
                context, detail::root_acceleration(model, env), exec);
        }

        template <class T>
        __host__ __device__ std::size_t aba_jvp_shared_bytes_per_robot(
            int n, int nv, int multi_dof_d_factor_size)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t persistent = detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v, a, c
                + detail::align16(nvs * sizeof(SpatialForce<T>)) // articulated_U
                + detail::align16(nvs * sizeof(T)) // articulated_u
                + detail::align16(nb * sizeof(T)) // articulated_D_inverse_scalar
                + detail::align16(static_cast<std::size_t>(multi_dof_d_factor_size) * sizeof(T));
            // Phase 1 (primal ABA): articulated_inertia_sym + articulated_bias.
            const std::size_t phase1 = detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
            // Phase 2 (JVP tangent): f + jvp_tangent_{velocity, acceleration, force}.
            const std::size_t phase2 = 2 * detail::align16(nb * sizeof(SpatialForce<T>))
                + 2 * detail::align16(nb * sizeof(SpatialMotion<T>));
            return persistent + (phase1 > phase2 ? phase1 : phase2);
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_aba_jvp_shared(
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
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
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
            // Disjoint-lifetime overlay:
            unsigned char* overlay = cursor;
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(overlay);
            s.articulated_bias = reinterpret_cast<SpatialForce<T>*>(
                overlay + detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>)));

            unsigned char* p2 = overlay;
            s.f = reinterpret_cast<SpatialForce<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialForce<T>));
            s.jvp_tangent_velocity = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(p2);
            p2 += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(p2);
            return s;
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void aba_jvp_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* tau, const T* dq,
            const T* dv, const T* dtau, const T* external_forces, const T* external_force_tangents,
            T* a, T* da)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = aba_jvp_shared_bytes_per_robot<T>(
                model.njoints, model.nv, model.multi_dof_d_factor_size);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch = carve_aba_jvp_shared<T>(
                workspace, robot_smem, model.njoints, model.nv, model.multi_dof_d_factor_size);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof> context {
                model, workspace, v, nullptr, env, external_forces, nullptr, tau, a
            };
            context.scratch = shared_scratch;
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context, exec);
            articulus::detail::algorithm_core::initialize_aba(context, exec);
            const bool ok = articulus::detail::algorithm_core::backward_aba(context, exec);
            if (!ok) {
                if (exec.is_leader()) {
                    context.handle_aba_failure(0);
                    context.poison(da);
                }
                return;
            }
            articulus::detail::algorithm_core::forward_aba(
                context, detail::root_acceleration(model, env), exec);
            if (exec.is_leader()) {
                context.finish_aba();
            }
            exec.sync();

            context.a_input = a;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = nullptr;
            context.external_force_tangents = external_force_tangents;
            context.tau_output = da;
            context.dtau_output = da;
            context.ddq_output = da;
            context.tau_input = dtau;
            articulus::detail::algorithm_core::aba_jvp_tangent(context, exec);
        }

        template <class T>
        __host__ __device__ std::size_t mass_matvec_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T, class Exec>
        __global__ void mass_matvec_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* Mx)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t robot_bytes = mass_matvec_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* cursor
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(cursor);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            context.scratch = s;
            context.da_input = x;
            context.dtau_output = Mx;
            articulus::detail::algorithm_core::mass_matrix_vector_product(context, exec);
        }

        template <class T>
        __host__ __device__ std::size_t inverse_mass_matvec_shared_bytes_per_robot(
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
            const std::size_t phase2 = detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
            return persistent + (phase1 > phase2 ? phase1 : phase2);
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void inverse_mass_matvec_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* z)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t nvs = static_cast<std::size_t>(model.nv);
            const std::size_t robot_bytes = inverse_mass_matvec_shared_bytes_per_robot<T>(
                model.njoints, model.nv, model.multi_dof_d_factor_size);
            unsigned char* cursor
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.articulated_U = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nvs * sizeof(T));
            s.articulated_D_inverse_scalar = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nb * sizeof(T));
            if (model.multi_dof_d_factor_size > 0) {
                s.articulated_D_factor = reinterpret_cast<T*>(cursor);
                cursor += detail::align16(
                    static_cast<std::size_t>(model.multi_dof_d_factor_size) * sizeof(T));
            }
            // Phase 1 / Phase 2 overlay: articulated_inertia_sym vs jvp_tangent_{acc, force}.
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(
                cursor + detail::align16(nb * sizeof(SpatialMotion<T>)));

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof> context {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            context.scratch = s;
            articulus::detail::algorithm_core::initialize_aba_position_only(context, exec);
            const bool ok
                = articulus::detail::algorithm_core::backward_aba_position_only(context, exec);
            if (!ok) {
                if (exec.is_leader()) {
                    context.poison(z);
                }
                return;
            }
            const std::size_t base = static_cast<std::size_t>(env) * model.nv;
            exec.par_for(model.nv, [&](int dof) { z[base + dof] = x[base + dof]; });
            exec.par_for(model.njoints,
                [&](int body) { context.tangent_force(body) = SpatialForce<T> { }; });
            exec.sync();
            context.dtau_output = z;
            context.ddq_output = z;
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context, exec);
        }

        // rnea_jvp(): one forward+backward tree pass on top of rnea() itself, in each
        // thread's own local frame (see detail/core/rnea_jvp.hpp). Mimic gets a
        // separate kernel so the plain kernel keeps its register budget (mirrors
        // aba_kernel/ aba_mimic_kernel).
        template <class T>
        __global__ void rnea_jvp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const T* external_forces, const T* external_force_tangents, T* tau, T* dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(context);
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.external_force_tangents = external_force_tangents;
            context.dtau_output = dtau;
            articulus::detail::algorithm_core::rnea_jvp(
                context, detail::root_acceleration(model, env));
        }

        template <class T>
        __global__ void rnea_jvp_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const T* external_forces, const T* external_force_tangents, T* tau, T* dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, v, a, env, external_forces,
                tau };
            detail::attach_contacts(context);
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.external_force_tangents = external_force_tangents;
            context.dtau_output = dtau;
            articulus::detail::algorithm_core::rnea_jvp(
                context, detail::root_acceleration(model, env));
        }

        // mass_matvec(): M(q) . x directly (see detail/core/mass_matvec.hpp),
        // position-only. Stays in each body's own local frame -- unlike crba() itself,
        // no tree expansion is needed for a mimic model
        // (project_mimic_mass_matrix_vector_product mirrors rnea_jvp's own mimic
        // projection).
        template <class T>
        __global__ void mass_matvec_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* Mx)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            context.da_input = x;
            context.dtau_output = Mx;
            articulus::detail::algorithm_core::mass_matrix_vector_product(context);
        }

        template <class T>
        __global__ void mass_matvec_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* Mx)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            context.da_input = x;
            context.dtau_output = Mx;
            articulus::detail::algorithm_core::mass_matrix_vector_product(context);
        }

        // aba_jvp(): one rnea_jvp-style tangent pass at the ABA-consistent
        // acceleration, plus a matrix-free M(q)^-1 application reusing aba()'s own
        // cached U/D-factor -- all in the same kernel invocation as the primal aba()
        // pass (see detail/core/aba_jvp.hpp). Unlike the scalar backend (which throws
        // on failure and never reaches the JVP phase) or SIMD (which records a per-lane
        // mask), this thread's primal backward_aba() result is captured directly: on
        // failure, handle_aba_failure() has already poisoned a (so the JVP phase
        // computes a tangent of already-NaN data, which is still explicitly re-poisoned
        // below rather than relying on that propagation, since forward_aba() having
        // been skipped leaves some primal workspace entries at whatever was there
        // before this call). BlockScratch: the per-body scratch in shared memory
        // (detail/block_scratch.hpp).
        template <class T, bool BlockScratch, bool HasMultiDof = true>
        __global__ void aba_jvp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::ScratchArrays<T> scratch { };
            if constexpr (BlockScratch) {
                scratch = detail::BlockScratch<T> { true, false }.carve(
                    workspace, block_scratch, model);
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, false, BlockScratch, HasMultiDof>
                context { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            const bool ok = detail::primal_aba(context, model, env);

            context.a_input = a;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = nullptr;
            context.external_force_tangents = external_force_tangents;
            // Scratch for aba_jvp_tangent()'s own RNEA force recompute
            // (initialize_rnea_forces/propagate_rnea_forces): its tau_output is
            // discarded, only force(body) is read back.
            context.tau_output = da;
            context.dtau_output = da;
            context.ddq_output = da;
            context.tau_input = dtau;
            articulus::detail::algorithm_core::aba_jvp_tangent(context);
            if (!ok) {
                context.poison(da);
            }
        }

        template <class T>
        __global__ void aba_jvp_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            const bool ok = detail::primal_aba(context, model, env);

            context.a_input = a;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = nullptr;
            context.external_force_tangents = external_force_tangents;
            context.tau_output = da;
            context.dtau_output = da;
            context.ddq_output = da;
            context.tau_input = dtau;
            articulus::detail::algorithm_core::aba_jvp_tangent_clustered(context);
            if (!ok) {
                context.poison(da);
            }
        }

        // inverse_mass_matvec(): M(q)^-1 . x, via aba_jvp's own matrix-free solve
        // against the position-only articulated-inertia factorization
        // inverse_mass_matrix() itself builds, with dq = dv = 0 so no primal
        // aba()/rnea() pass runs at all (see
        // detail/core/{inverse_mass_matrix,aba_jvp}.hpp).
        template <class T, bool HasMultiDof = true>
        __global__ void inverse_mass_matvec_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* z)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, false, false, HasMultiDof> context {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            const bool ok = articulus::detail::algorithm_core::backward_aba_position_only(context);

            // The residual that aba_jvp's solve would eliminate, dtau - g, is exactly x
            // here (dq = dv = 0 makes g identically zero): copy it into z and alias
            // dtau_output/ddq_output to the same buffer (every later write only follows
            // reads already done with it, the same "answer buffer doubles as scratch"
            // trick the scalar/SIMD backends use).
            const int nv = model.nv;
            for (int dof = 0; dof < nv; ++dof) {
                z[static_cast<std::size_t>(env) * nv + dof]
                    = x[static_cast<std::size_t>(env) * nv + dof];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            if (!ok) {
                context.poison(z);
            }
        }

        template <class T>
        __global__ void inverse_mass_matvec_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* x, T* z)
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
                z[static_cast<std::size_t>(env) * nv + dof]
                    = x[static_cast<std::size_t>(env) * nv + dof];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            if (!ok) {
                context.poison(z);
            }
        }

        template <class T, bool HasMimic>
        __global__ void rnea_jvp_param_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const T* external_forces, const T* external_force_tangents,
            ParameterTangents<T> param_tangents, T* tau, T* dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(context);
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.external_force_tangents = external_force_tangents;
            context.dtau_output = dtau;
            context.param_tangents = &param_tangents;
            articulus::detail::algorithm_core::rnea_jvp(
                context, detail::root_acceleration(model, env));
        }

        template <class T, bool HasMimic, bool HasMultiDof = true>
        __global__ void aba_jvp_param_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents,
            ParameterTangents<T> param_tangents, T* a, T* da)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic, false, false, false, false, HasMultiDof> context {
                model, workspace, v, nullptr, env, external_forces, nullptr, tau, a
            };
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            const bool ok = detail::primal_aba(context, model, env);

            context.a_input = a;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = nullptr;
            context.external_force_tangents = external_force_tangents;
            context.tau_output = da;
            context.dtau_output = da;
            context.ddq_output = da;
            context.tau_input = dtau;
            context.param_tangents = &param_tangents;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_jvp_tangent_clustered(context);
            } else {
                articulus::detail::algorithm_core::aba_jvp_tangent(context);
            }
            if (!ok) {
                context.poison(da);
            }
        }

    } // namespace

    template <class T>
    void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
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
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = rnea_jvp_shared_bytes_per_robot<T>(mv.njoints);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::rnea_jvp,
                std::is_same_v<T, double>, mv.njoints, batch.workspace_view().has_contacts,
                mv.multi_dof_d_factor_size > 0);
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::rnea_jvp, std::is_same_v<T, double>,
                rnea_jvp_multi_regime_kernel<T, detail::WarpExec>,
                rnea_jvp_multi_regime_kernel<T, detail::BlockExec>, rnea_jvp_kernel<T>,
                batch.workspace_view().has_contacts, tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    rnea_jvp_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "RNEA-JVP warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.v_data(), batch.a_data(), batch.dq_data(), batch.dv_data(),
                    batch.da_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
                    batch.tau_data(), batch.rnea_jvp_dtau_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, rnea_jvp_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "RNEA-JVP block kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.v_data(), batch.a_data(), batch.dq_data(), batch.dv_data(),
                    batch.da_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
                    batch.tau_data(), batch.rnea_jvp_dtau_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel = mimic ? rnea_jvp_mimic_kernel<T> : rnea_jvp_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_rnea_jvp_threads_(batch), stream,
            "RNEA-JVP kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.a_data(), batch.dq_data(), batch.dv_data(), batch.da_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch),
            articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
            batch.tau_data(), batch.rnea_jvp_dtau_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterTangents<T>& param_tangents, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        detail::validate_cuda_parameter_tangents(batch.model_view(), param_tangents);
#endif
        if (param_tangents.empty()) {
            rnea_jvp(model, batch, stream);
            return;
        }
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? rnea_jvp_param_kernel<T, true> : rnea_jvp_param_kernel<T, false>;
        const int block = batch.launch_config().threads_per_block == LaunchConfig::automatic
            ? 128
            : batch.launch_config().threads_per_block;
        detail::launch_kernel(batch.batch_size(), block, kernel, stream,
            "RNEA-JVP parameter kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), batch.dq_data(), batch.dv_data(),
            batch.da_data(), articulus::cuda::detail::BatchAccess::external_forces_device(batch),
            articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
            param_tangents, batch.tau_data(), batch.rnea_jvp_dtau_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void mass_matvec(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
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
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = mass_matvec_shared_bytes_per_robot<T>(mv.njoints);
            const auto tuning = detail::regime_tuning(
                detail::RegimeOp::mass_matvec, std::is_same_v<T, double>, mv.njoints);
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::mass_matvec, std::is_same_v<T, double>,
                mass_matvec_multi_regime_kernel<T, detail::WarpExec>,
                mass_matvec_multi_regime_kernel<T, detail::BlockExec>, mass_matvec_kernel<T>,
                false, tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    mass_matvec_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "mass-matvec warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.da_data(), batch.mass_matvec_Mx_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, mass_matvec_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "mass-matvec block kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.da_data(), batch.mass_matvec_Mx_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel = mimic ? mass_matvec_mimic_kernel<T> : mass_matvec_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_mass_matvec_threads_(batch), stream,
            "mass-matvec kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.da_data(), batch.mass_matvec_Mx_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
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
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot
                = aba_jvp_shared_bytes_per_robot<T>(mv.njoints, mv.nv, mv.multi_dof_d_factor_size);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::aba_jvp,
                std::is_same_v<T, double>, mv.njoints, batch.workspace_view().has_contacts,
                multi_dof);
            const auto warp_kernel = multi_dof
                ? aba_jvp_multi_regime_kernel<T, detail::WarpExec, true>
                : aba_jvp_multi_regime_kernel<T, detail::WarpExec, false>;
            const auto block_kernel = multi_dof
                ? aba_jvp_multi_regime_kernel<T, detail::BlockExec, true>
                : aba_jvp_multi_regime_kernel<T, detail::BlockExec, false>;
            const auto thread_kernel
                = multi_dof ? aba_jvp_kernel<T, true, true> : aba_jvp_kernel<T, true, false>;
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::aba_jvp, std::is_same_v<T, double>, warp_kernel, block_kernel,
                thread_kernel, batch.workspace_view().has_contacts, tuning.mult,
                tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                const auto kernel = multi_dof
                    ? aba_jvp_multi_regime_kernel<T, detail::WarpExec, true>
                    : aba_jvp_multi_regime_kernel<T, detail::WarpExec, false>;
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                    "ABA-JVP warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.v_data(), batch.tau_data(), batch.dq_data(), batch.dv_data(),
                    batch.dtau_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
                    batch.a_data(), batch.aba_jvp_da_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                const auto kernel = multi_dof
                    ? aba_jvp_multi_regime_kernel<T, detail::BlockExec, true>
                    : aba_jvp_multi_regime_kernel<T, detail::BlockExec, false>;
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, kernel, stream, "ABA-JVP block kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.v_data(), batch.tau_data(),
                    batch.dq_data(), batch.dv_data(), batch.dtau_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
                    batch.a_data(), batch.aba_jvp_da_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                return;
            }
        }
        if (!mimic && batch.launch_config().block_scratch) {
            const auto scratch_kernel
                = multi_dof ? aba_jvp_kernel<T, true, true> : aba_jvp_kernel<T, true, false>;
            const detail::BlockScratch<T> layout { true, false };
            if (articulus::cuda::detail::BatchAccess::block_scratch_aba_jvp_robots_(batch) < 0) {
                articulus::cuda::detail::BatchAccess::block_scratch_aba_jvp_robots_(batch)
                    = detail::block_scratch_robots(
                        scratch_kernel, batch.batch_size(), layout, batch.model_view());
            }
            if (articulus::cuda::detail::BatchAccess::block_scratch_aba_jvp_robots_(batch) > 0) {
                detail::launch_block_scratch_kernel(batch.batch_size(),
                    articulus::cuda::detail::BatchAccess::block_scratch_aba_jvp_robots_(batch),
                    layout, batch.model_view(), scratch_kernel, stream, "ABA-JVP kernel launch",
                    batch.model_view(), batch.workspace_view(), batch.q_data(), batch.v_data(),
                    batch.tau_data(), batch.dq_data(), batch.dv_data(), batch.dtau_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
                    batch.a_data(), batch.aba_jvp_da_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                return;
            }
        }
        const auto kernel = mimic
            ? aba_jvp_mimic_kernel<T>
            : (multi_dof ? aba_jvp_kernel<T, false, true> : aba_jvp_kernel<T, false, false>);
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_aba_jvp_threads_(batch), stream,
            "ABA-JVP kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.tau_data(), batch.dq_data(), batch.dv_data(), batch.dtau_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch),
            articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
            batch.a_data(), batch.aba_jvp_da_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
    }

    template <class T>
    void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterTangents<T>& param_tangents, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        detail::validate_cuda_parameter_tangents(batch.model_view(), param_tangents);
#endif
        if (param_tangents.empty()) {
            aba_jvp(model, batch, stream);
            return;
        }
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        }
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        const auto kernel = mimic ? aba_jvp_param_kernel<T, true, true>
                                  : (multi_dof ? aba_jvp_param_kernel<T, false, true>
                                               : aba_jvp_param_kernel<T, false, false>);
        const int block = batch.launch_config().threads_per_block == LaunchConfig::automatic
            ? 128
            : batch.launch_config().threads_per_block;
        detail::launch_kernel(batch.batch_size(), block, kernel, stream,
            "ABA-JVP parameter kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.tau_data(), batch.dq_data(), batch.dv_data(),
            batch.dtau_data(), articulus::cuda::detail::BatchAccess::external_forces_device(batch),
            articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch),
            param_tangents, batch.a_data(), batch.aba_jvp_da_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
    }

    template <class T>
    void inverse_mass_matvec(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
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
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = inverse_mass_matvec_shared_bytes_per_robot<T>(
                mv.njoints, mv.nv, mv.multi_dof_d_factor_size);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::inverse_mass_matvec,
                std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
            const auto warp_kernel = multi_dof
                ? inverse_mass_matvec_multi_regime_kernel<T, detail::WarpExec, true>
                : inverse_mass_matvec_multi_regime_kernel<T, detail::WarpExec, false>;
            const auto block_kernel = multi_dof
                ? inverse_mass_matvec_multi_regime_kernel<T, detail::BlockExec, true>
                : inverse_mass_matvec_multi_regime_kernel<T, detail::BlockExec, false>;
            const auto thread_kernel = multi_dof ? inverse_mass_matvec_kernel<T, true>
                                                 : inverse_mass_matvec_kernel<T, false>;
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::inverse_mass_matvec, std::is_same_v<T, double>, warp_kernel,
                block_kernel, thread_kernel, false, tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                const auto kernel = multi_dof
                    ? inverse_mass_matvec_multi_regime_kernel<T, detail::WarpExec, true>
                    : inverse_mass_matvec_multi_regime_kernel<T, detail::WarpExec, false>;
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                    "inverse-mass-matvec warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.dtau_data(), batch.inverse_mass_matvec_z_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                const auto kernel = multi_dof
                    ? inverse_mass_matvec_multi_regime_kernel<T, detail::BlockExec, true>
                    : inverse_mass_matvec_multi_regime_kernel<T, detail::BlockExec, false>;
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, kernel, stream, "inverse-mass-matvec block kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.dtau_data(),
                    batch.inverse_mass_matvec_z_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel = mimic ? inverse_mass_matvec_mimic_kernel<T>
                                  : (multi_dof ? inverse_mass_matvec_kernel<T, true>
                                               : inverse_mass_matvec_kernel<T, false>);
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_inverse_mass_matvec_threads_(batch),
            stream, "inverse-mass-matvec kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.dtau_data(), batch.inverse_mass_matvec_z_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void rnea_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_jvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void rnea_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const ParameterTangents<float>&, cudaStream_t);
    template void rnea_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const ParameterTangents<double>&, cudaStream_t);
    template void mass_matvec<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void mass_matvec<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba_jvp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const ParameterTangents<float>&, cudaStream_t);
    template void aba_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const ParameterTangents<double>&, cudaStream_t);
    template void inverse_mass_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void inverse_mass_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
