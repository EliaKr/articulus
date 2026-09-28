#include <articulus/algorithm/cuda/rnea.hpp>

#include <articulus/algorithm/detail/core/rnea.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void rnea_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* a, const SpatialForce<T>* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, false> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            articulus::detail::algorithm_core::rnea(
                motion_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

        // Same as rnea_kernel, but with mimic-joint resolution compiled in; separate so the
        // plain kernel keeps its register budget (mirrors aba_kernel/aba_mimic_kernel).
        template <class T>
        __global__ void rnea_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const SpatialForce<T>* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, true> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            articulus::detail::algorithm_core::rnea(
                motion_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

    } // namespace

    template <class T> void rnea(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? rnea_mimic_kernel<T> : rnea_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_rnea_threads_ == 0) {
                batch.automatic_rnea_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_rnea_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), batch.external_forces_device(),
            batch.tau_data());
        detail::check(cudaGetLastError(), "rnea kernel launch");
        batch.invalidate_computed_state();
    }

    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
