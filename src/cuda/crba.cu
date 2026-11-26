#include <articulus/algorithm/cuda/crba.hpp>

#include <articulus/algorithm/detail/core/crba.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

namespace articulus::cuda
{
    namespace
    {

        // Staged: M in coordinate-major staging (detail/staged_matrices.hpp), transposed after.
        template <class T, bool Staged>
        __global__ void crba_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            T* M, const int* only_if)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size || (only_if != nullptr && *only_if == 0)) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, Staged> dynamics_context { model,
                workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr };
            // Same ancestor-walk-with-compact-composite-inertia entry point
            // as SIMD (see algorithm/simd/crba.hpp): one thread per robot
            // here plays the same role as one packed lane there, so the same
            // "already batched across robots, keep the per-body force columns
            // local instead of adding a second per-body force matrix" choice
            // applies. crba() (the original dense-SpatialMatrix6 ancestor
            // walk) and crba_subtree() (the scalar CPU backend's choice) are
            // still available for comparison; see docs/benchmarks/results/dynamics.md.
            articulus::detail::algorithm_core::crba_rigid(dynamics_context, M);
        }

        // Staging pays from a warp of robots (measured: 2-8% slower at 1-16 robots on the
        // small models, faster from 64 on every model, up to 1.7x at 4096).
        constexpr int crba_stage_min_batch = 32;

    } // namespace

    template <class T> void crba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        crba_if(model, batch, static_cast<const int*>(nullptr), stream);
    }

    template <class T>
    void crba_if(
        const DeviceModel<T>& model, Batch<T>& batch, const int* only_if, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_mass_matrix_storage();
        if (model.has_mimic()) {
            // CRBA of the tree layout, projected onto the independent coordinates (the expansion
            // and the projection are cheap and run either way).
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tree.q_data(),
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
            crba_if(*model.tree_model(), tree, only_if, stream);
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.mass_matrix_device(), batch.mass_matrix_device(), stream);
            detail::add_mimic_armature(
                batch.model_view(), batch.batch_size(), batch.mass_matrix_device(), stream);
        } else if (only_if != nullptr || batch.batch_size() < crba_stage_min_batch) {
            // In place: a conditional launch may skip the kernel, and a transpose would then
            // overwrite M with a stale stage; below a warp of robots the transpose launch costs
            // more than the uncoalesced writes.
            detail::launch_kernel(batch, crba_kernel<T, false>, batch.automatic_crba_threads_,
                stream, "CRBA kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), batch.mass_matrix_device(), only_if);
        } else {
            T* stage = batch.ensure_matrix_stage();
            detail::launch_kernel(batch, crba_kernel<T, true>, batch.automatic_crba_threads_,
                stream, "CRBA kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), stage, only_if);
            detail::stage_to_robot_major(batch, batch.mass_matrix_device(), stage, stream);
        }
        batch.invalidate_computed_state();
        if (only_if == nullptr) {
            batch.mark_mass_matrix();
        }
    }

    template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void crba_if<float>(
        const DeviceModel<float>&, Batch<float>&, const int*, cudaStream_t);
    template void crba_if<double>(
        const DeviceModel<double>&, Batch<double>&, const int*, cudaStream_t);

} // namespace articulus::cuda
