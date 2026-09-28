#include <articulus/algorithm/cuda/jacobian.hpp>

#include <articulus/algorithm/detail/core/jacobian.hpp>

#include "detail/jacobian_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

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

        // Same as compute_joint_jacobians_kernel, but with mimic-joint resolution compiled in.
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
        batch.ensure_jacobian_storage();
        if (!batch.has_body_poses()) {
            forward_kinematics(model, batch, stream);
        }
        const bool mimic = model.view().nmimic > 0;
        const auto kernel
            = mimic ? compute_joint_jacobians_mimic_kernel<T> : compute_joint_jacobians_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view());
        detail::check(cudaGetLastError(), "compute_jacobians kernel launch");
        batch.mark_jacobians();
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
        batch.ensure_jacobian_storage();
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_mimic_kernel<T> : target_jacobian_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), body, -1, reference, !batch.has_body_poses(), batch.has_jacobians(),
            batch.jacobian_device());
        detail::check(cudaGetLastError(), "body Jacobian kernel launch");
        batch.mark_jacobian();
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
        batch.ensure_jacobian_storage();
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_mimic_kernel<T> : target_jacobian_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), -1, frame, reference, !batch.has_body_poses(), batch.has_jacobians(),
            batch.jacobian_device());
        detail::check(cudaGetLastError(), "frame Jacobian kernel launch");
        batch.mark_jacobian();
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
