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
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            const Vec3<T> gravity = model.gravity_of(env);
            return SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } };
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
            articulus::detail::algorithm_core::rnea_jvp(context, root_acceleration(model, env));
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
            articulus::detail::algorithm_core::rnea_jvp(context, root_acceleration(model, env));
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
            articulus::detail::algorithm_core::initialize_aba(context);
            const bool ok = articulus::detail::algorithm_core::backward_aba(context);
            if (!ok) {
                context.handle_aba_failure(0);
            } else {
                articulus::detail::algorithm_core::forward_aba(
                    context, root_acceleration(model, env));
            }
            context.finish_aba();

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
            articulus::detail::algorithm_core::initialize_aba(context);
            articulus::detail::algorithm_core::initialize_mimic_clusters(context);
            const bool ok
                = articulus::detail::algorithm_core::backward_aba_clustered<true>(context);
            if (!ok) {
                context.handle_aba_failure(0);
            } else {
                articulus::detail::algorithm_core::forward_aba_clustered(
                    context, root_acceleration(model, env));
            }
            context.finish_aba();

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
            articulus::detail::algorithm_core::rnea_jvp(context, root_acceleration(model, env));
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
            articulus::detail::algorithm_core::initialize_aba(context);
            bool ok = false;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                ok = articulus::detail::algorithm_core::backward_aba_clustered<true>(context);
                if (!ok) {
                    context.handle_aba_failure(0);
                } else {
                    articulus::detail::algorithm_core::forward_aba_clustered(
                        context, root_acceleration(model, env));
                }
            } else {
                ok = articulus::detail::algorithm_core::backward_aba(context);
                if (!ok) {
                    context.handle_aba_failure(0);
                } else {
                    articulus::detail::algorithm_core::forward_aba(
                        context, root_acceleration(model, env));
                }
            }
            context.finish_aba();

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
