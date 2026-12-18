#include <articulus/algorithm/cuda/rnea.hpp>

#include <articulus/algorithm/detail/core/rnea.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T> __host__ __device__ std::size_t rnea_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_rnea_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* robot_base, int n)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            unsigned char* cursor = robot_base;
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            return s;
        }

        template <class T, bool HasMimic, class Exec>
        __global__ void rnea_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a,
            const T* external_forces, T* tau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }

            const int n = model.njoints;
            const std::size_t robot_bytes = rnea_shared_bytes_per_robot<T>(n);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_shared<T>(workspace, robot_smem, n);

            detail::KinematicsContext<T, HasMimic> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, HasMimic> ctx { model, workspace, v, a, env, external_forces,
                tau };
            ctx.scratch = shared_scratch;
            detail::attach_contacts(ctx);
            articulus::detail::algorithm_core::rnea(ctx, detail::root_acceleration(model, env), exec);
        }

        template <class T>
        __global__ void rnea_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* a, const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, false> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(motion_context);
            articulus::detail::algorithm_core::rnea(
                motion_context, detail::root_acceleration(model, env));
        }

        // Same as rnea_kernel, but with mimic-joint resolution compiled in; separate so
        // the plain kernel keeps its register budget (mirrors
        // aba_kernel/aba_mimic_kernel).
        template <class T>
        __global__ void rnea_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, true> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(motion_context);
            articulus::detail::algorithm_core::rnea(
                motion_context, detail::root_acceleration(model, env));
        }

    } // namespace

    template <class T> void rnea(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const ModelView<T> mv = batch.model_view();
        const bool mimic = mv.nmimic > 0;
        const std::size_t smem_per_robot = rnea_shared_bytes_per_robot<T>(mv.njoints);
        const auto tuning = detail::regime_tuning(detail::RegimeOp::rnea,
            std::is_same_v<T, double>, mv.njoints, batch.workspace_view().has_contacts);
        const auto warp_kernel = mimic ? rnea_multi_regime_kernel<T, true, detail::WarpExec>
                                       : rnea_multi_regime_kernel<T, false, detail::WarpExec>;
        const auto block_kernel = mimic ? rnea_multi_regime_kernel<T, true, detail::BlockExec>
                                        : rnea_multi_regime_kernel<T, false, detail::BlockExec>;
        const detail::LaunchRegime regime = detail::select_regime_adaptive(batch.launch_config(),
            batch.batch_size(), mv.njoints, smem_per_robot, detail::RegimeOp::rnea,
            std::is_same_v<T, double>, warp_kernel, block_kernel,
            mimic ? rnea_mimic_kernel<T> : rnea_kernel<T>, batch.workspace_view().has_contacts,
            tuning.mult, tuning.block_threads);
        const T* ext = articulus::cuda::detail::BatchAccess::external_forces_device(batch);

        if (regime == detail::LaunchRegime::WarpPerItem) {
            detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, warp_kernel, stream,
                "rnea warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                batch.v_data(), batch.a_data(), ext, batch.tau_data());
        } else if (regime == detail::LaunchRegime::BlockPerItem) {
            detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                block_kernel, stream, "rnea block kernel launch", mv, batch.workspace_view(),
                batch.q_data(), batch.v_data(), batch.a_data(), ext, batch.tau_data());
        } else {
            const auto kernel = mimic ? rnea_mimic_kernel<T> : rnea_kernel<T>;
            detail::launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_rnea_threads_(batch), stream,
                "rnea kernel launch", mv, batch.workspace_view(), batch.q_data(), batch.v_data(),
                batch.a_data(), ext, batch.tau_data());
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
