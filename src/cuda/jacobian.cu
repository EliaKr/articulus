#include <articulus/algorithm/cuda/jacobian.hpp>
#include <articulus/algorithm/cuda/kinematics.hpp>

#include <articulus/algorithm/detail/core/jacobian.hpp>

#include "detail/exec_policy.hpp"
#include "detail/jacobian_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T, class Exec>
        __global__ void compute_joint_jacobians_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const Exec exec;
            const int environment = exec.env_index();
            if (environment >= workspace.batch_size) {
                return;
            }
            detail::JacobianContext<T, false> context { model, workspace, nullptr, environment,
                false };
            articulus::detail::algorithm_core::compute_joint_jacobians(context, exec);
        }

        template <class T>
        __global__ void compute_joint_jacobians_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= workspace.batch_size) {
                return;
            }
            detail::JacobianContext<T, false> context { model, workspace, nullptr, environment,
                false };
            articulus::detail::algorithm_core::compute_joint_jacobians(context);
        }

        // Same as compute_joint_jacobians_kernel, but with mimic-joint resolution
        // compiled in.
        template <class T>
        __global__ void compute_joint_jacobians_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= workspace.batch_size) {
                return;
            }
            detail::JacobianContext<T, true> context { model, workspace, nullptr, environment,
                false };
            articulus::detail::algorithm_core::compute_joint_jacobians(context);
        }

        template <class T>
        __global__ void target_jacobian_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, int target_body, int target_frame, ReferenceFrame reference,
            bool prepare_path, bool cached_jacobians, T* output)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= workspace.batch_size) {
                return;
            }
            detail::JacobianContext<T, false> context { model, workspace, q, environment,
                cached_jacobians };
            if (prepare_path) {
                const int body
                    = target_frame >= 0 ? model.frames[target_frame].parent_body : target_body;
                articulus::detail::algorithm_core::forward_kinematics_path_iterative(context, body);
            }
            articulus::detail::algorithm_core::compute_target_jacobian(
                context, target_body, target_frame, output, reference);
        }

        // Same as target_jacobian_kernel, but with mimic-joint resolution compiled in.
        template <class T>
        __global__ void target_jacobian_mimic_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, int target_body, int target_frame,
            ReferenceFrame reference, bool prepare_path, bool cached_jacobians, T* output)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= workspace.batch_size) {
                return;
            }
            detail::JacobianContext<T, true> context { model, workspace, q, environment,
                cached_jacobians };
            if (prepare_path) {
                const int body
                    = target_frame >= 0 ? model.frames[target_frame].parent_body : target_body;
                articulus::detail::algorithm_core::forward_kinematics_path_iterative(context, body);
            }
            articulus::detail::algorithm_core::compute_target_jacobian(
                context, target_body, target_frame, output, reference);
        }

    } // namespace

    template <class T>
    void compute_jacobians(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || batch.has_jacobians()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        if (!batch.has_body_poses()) {
            forward_kinematics(model, batch, stream);
        }
        const bool mimic = model.view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                compute_joint_jacobians_multi_regime_kernel<T, detail::WarpExec>,
                compute_joint_jacobians_multi_regime_kernel<T, detail::BlockExec>,
                compute_joint_jacobians_kernel<T>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    compute_joint_jacobians_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "compute_jacobians warp kernel launch", mv, batch.workspace_view());
                articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, compute_joint_jacobians_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "compute_jacobians block kernel launch", mv, batch.workspace_view());
                articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
                return;
            }
        }
        const auto kernel
            = mimic ? compute_joint_jacobians_mimic_kernel<T> : compute_joint_jacobians_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_jacobian_threads_(batch), stream,
            "compute_jacobians kernel launch", batch.model_view(), batch.workspace_view());
        articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
    }

    template <class T>
    void body_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int body,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        if (body < 0 || body >= model.view().njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_mimic_kernel<T> : target_jacobian_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_target_jacobian_threads_(batch), stream,
            "body Jacobian kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), body, -1, reference, !batch.has_body_poses(), batch.has_jacobians(),
            batch.jacobian_device());
        articulus::cuda::detail::BatchAccess::mark_jacobian(batch);
    }

    template <class T>
    void frame_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        if (frame < 0 || frame >= model.view().nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_mimic_kernel<T> : target_jacobian_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_target_jacobian_threads_(batch), stream,
            "frame Jacobian kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), -1, frame, reference, !batch.has_body_poses(), batch.has_jacobians(),
            batch.jacobian_device());
        articulus::cuda::detail::BatchAccess::mark_jacobian(batch);
    }

    template void compute_jacobians<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void compute_jacobians<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void body_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void body_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
