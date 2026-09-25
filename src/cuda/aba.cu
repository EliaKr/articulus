#include <articulus/algorithm/cuda/aba.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void aba_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> dynamics_context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            articulus::detail::algorithm_core::forward_velocities(dynamics_context);
            articulus::detail::algorithm_core::aba(dynamics_context,
                SpatialMotion<T> { { }, { -model.gravity.x, -model.gravity.y, -model.gravity.z } });
        }

        // Constraint-embedding ABA (algorithm/detail/core/aba_mimic.hpp); separate so the plain
        // kernel keeps its register budget.
        template <class T>
        __global__ void aba_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> dynamics_context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            articulus::detail::algorithm_core::forward_velocities(dynamics_context);
            articulus::detail::algorithm_core::aba_clustered(dynamics_context,
                SpatialMotion<T> { { }, { -model.gravity.x, -model.gravity.y, -model.gravity.z } });
        }

    } // namespace

    template <class T> void aba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = model.view().nmimic > 0;
        if (mimic) {
            batch.ensure_mimic_cluster_storage();
        }
        const auto kernel = mimic ? aba_mimic_kernel<T> : aba_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_aba_threads_ == 0) {
                batch.automatic_aba_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_aba_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.tau_data(), batch.external_forces_device(),
            batch.a_data());
        detail::check(cudaGetLastError(), "ABA kernel launch");
        batch.invalidate_computed_state();
        batch.mark_generalized_accelerations();
    }

    template void aba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
