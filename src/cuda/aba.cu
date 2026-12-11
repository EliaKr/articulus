#include <articulus/algorithm/cuda/aba.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        // The compact inertias cost nothing to read in any other kernel, but make this
        // one about 10% slower in double precision at large batches, for no known
        // reason; without per-robot inertias it keeps reading the model's own arrays.
        // BlockScratch: the per-body scratch in shared memory
        // (detail/block_scratch.hpp).
        template <class T, bool PrecomputedInertia, bool BlockScratch, bool HasMultiDof = true>
        __global__ void aba_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* tau, const T* external_forces, T* a)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::ScratchArrays<T> scratch { };
            if constexpr (BlockScratch) {
                scratch = detail::BlockScratch<T> { }.carve(workspace, block_scratch, model);
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, PrecomputedInertia, false, false, BlockScratch,
                HasMultiDof>
                dynamics_context { model, workspace, v, nullptr, env, external_forces, nullptr, tau,
                    a };
            if constexpr (BlockScratch) {
                dynamics_context.scratch = scratch;
            }
            detail::attach_contacts(dynamics_context);
            articulus::detail::algorithm_core::forward_velocities(dynamics_context);
            articulus::detail::algorithm_core::aba(
                dynamics_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) });
        }

        // Constraint-embedding ABA (algorithm/detail/core/aba_mimic.hpp); separate so
        // the plain kernel keeps its register budget.
        template <class T>
        __global__ void aba_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* external_forces, T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> dynamics_context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            detail::attach_contacts(dynamics_context);
            articulus::detail::algorithm_core::forward_velocities(dynamics_context);
            articulus::detail::algorithm_core::aba_clustered(
                dynamics_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) });
        }

    } // namespace

    template <class T> void aba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        }
        const bool shared = batch.model_view().inertia_stride == 0;
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        if (!mimic && batch.launch_config().block_scratch) {
            const auto scratch_kernel = multi_dof
                ? (shared ? aba_kernel<T, true, true, true> : aba_kernel<T, false, true, true>)
                : (shared ? aba_kernel<T, true, true, false> : aba_kernel<T, false, true, false>);
            const detail::BlockScratch<T> layout { };
            int& robots = articulus::cuda::detail::BatchAccess::block_scratch_aba_robots_(
                batch)[shared ? 1 : 0];
            if (robots < 0) {
                robots = detail::block_scratch_robots(
                    scratch_kernel, batch.batch_size(), layout, batch.model_view());
            }
            if (robots > 0) {
                detail::launch_block_scratch_kernel(batch.batch_size(), robots, layout,
                    batch.model_view(), scratch_kernel, stream, "ABA kernel launch",
                    batch.model_view(), batch.workspace_view(), batch.q_data(), batch.v_data(),
                    batch.tau_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    batch.a_data());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                return;
            }
        }
        const auto kernel = mimic ? aba_mimic_kernel<T>
                                  : (multi_dof ? (shared ? aba_kernel<T, true, false, true>
                                                         : aba_kernel<T, false, false, true>)
                                               : (shared ? aba_kernel<T, true, false, false>
                                                         : aba_kernel<T, false, false, false>));
        detail::launch_kernel(batch, kernel,
            !mimic && shared
                ? articulus::cuda::detail::BatchAccess::automatic_aba_shared_threads_(batch)
                : articulus::cuda::detail::BatchAccess::automatic_aba_threads_(batch),
            stream, "ABA kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.tau_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
    }

    template void aba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
