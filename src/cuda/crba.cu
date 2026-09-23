#include <articulus/algorithm/cuda/crba.hpp>

#include <articulus/algorithm/detail/core/crba.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void crba_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* M)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T> dynamics_context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            // Same ancestor-walk-with-compact-composite-inertia entry point
            // as SIMD (see algorithm/simd/crba.hpp): one thread per robot
            // here plays the same role as one packed lane there, so the same
            // "already batched across robots, keep the per-body force columns
            // local instead of adding a second per-body force matrix" choice
            // applies. crba() (the original dense-SpatialMatrix6 ancestor
            // walk) and crba_subtree() (the scalar CPU backend's choice) are
            // still available for comparison; see docs/crba_performance_investigation.md.
            articulus::detail::algorithm_core::crba_rigid(dynamics_context, M);
        }

    } // namespace

    template <class T> void crba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_mass_matrix_storage();
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_crba_threads_ == 0) {
                batch.automatic_crba_threads_
                    = detail::automatic_threads_per_block(crba_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_crba_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        crba_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_data(), batch.mass_matrix_device());
        detail::check(cudaGetLastError(), "CRBA kernel launch");
        batch.invalidate_computed_state();
        batch.mark_mass_matrix();
    }

    template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
