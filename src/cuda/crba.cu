#include <articulus/algorithm/cuda/crba.hpp>

#include <articulus/algorithm/detail/core/crba.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __host__ __device__ std::size_t crba_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return 2 * detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nvs * sizeof(SpatialMotion<T>))
                + detail::align16(nvs * sizeof(SpatialForce<T>)) // F_w (minv_u)
                + detail::align16(nb * sizeof(SpatialInertia<T>))
                + detail::align16(nvs * nvs * sizeof(T)); // s_M
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_crba_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv,
            T*& s_M)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.minv_u = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.crba_composite_inertia = reinterpret_cast<SpatialInertia<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialInertia<T>));
            s_M = reinterpret_cast<T*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void crba_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, T* M, const int* only_if)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size || (only_if != nullptr && *only_if == 0)) {
                return;
            }

            const std::size_t robot_bytes = crba_shared_bytes_per_robot<T>(model.njoints, model.nv);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            T* s_M = nullptr;
            const detail::ScratchArrays<T> shared_scratch
                = carve_crba_shared<T>(workspace, robot_smem, model.njoints, model.nv, s_M);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, false, true, true> ctx { model,
                workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr };
            ctx.scratch = shared_scratch;
            articulus::detail::algorithm_core::crba_world(ctx, s_M, exec);
            exec.sync();

            const int nv = model.nv;
            T* robot_M = M + static_cast<std::size_t>(env) * nv * nv;
            exec.par_for(nv * nv, [&](int idx) { robot_M[idx] = s_M[idx]; });
        }

        // Staged: M in coordinate-major staging (detail/staged_matrices.hpp),
        // transposed after.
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
        articulus::cuda::detail::BatchAccess::ensure_mass_matrix_storage(batch);
        if (model.has_mimic()) {
            // CRBA of the tree layout, projected onto the independent coordinates (the
            // expansion and the projection are cheap and run either way).
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tree.q_data(),
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
            crba_if(*model.tree_model(), tree, only_if, stream);
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.mass_matrix_device(), batch.mass_matrix_device(), stream,
                only_if);
            detail::add_mimic_armature(batch.model_view(), batch.batch_size(),
                batch.mass_matrix_device(), stream, only_if);
        } else {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = crba_shared_bytes_per_robot<T>(mv.njoints, mv.nv);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::crba,
                std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::crba, std::is_same_v<T, double>,
                crba_multi_regime_kernel<T, detail::WarpExec>,
                crba_multi_regime_kernel<T, detail::BlockExec>, crba_kernel<T, true>, false,
                tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    crba_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "CRBA warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, crba_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "CRBA block kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else if (only_if != nullptr || !detail::stage_matrices(batch)) {
                // In place: a conditional launch may skip the kernel, and a transpose would
                // then overwrite M with a stale stage.
                detail::launch_kernel(batch, crba_kernel<T, false>,
                    articulus::cuda::detail::BatchAccess::automatic_crba_threads_(batch), stream,
                    "CRBA kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else {
                T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
                detail::launch_kernel(batch, crba_kernel<T, true>,
                    articulus::cuda::detail::BatchAccess::automatic_crba_staged_threads_(batch),
                    stream, "CRBA kernel launch", mv, batch.workspace_view(), batch.q_data(), stage,
                    only_if);
                detail::stage_to_robot_major(batch, batch.mass_matrix_device(), stage, stream);
            }
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        if (only_if == nullptr) {
            articulus::cuda::detail::BatchAccess::mark_mass_matrix(batch);
        }
    }

    template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void crba_if<float>(
        const DeviceModel<float>&, Batch<float>&, const int*, cudaStream_t);
    template void crba_if<double>(
        const DeviceModel<double>&, Batch<double>&, const int*, cudaStream_t);

} // namespace articulus::cuda
