#include <articulus/algorithm/cuda/jacobian.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ bool is_body_on_support_path(
            const ModelView<T>& model, int target_body, int body)
        {
            for (int current = target_body; current >= 0; current = model.parent[current]) {
                if (current == body) {
                    return true;
                }
            }
            return false;
        }

        template <class T>
        __device__ void write_jacobian_output(ModelView<T> model, BatchWorkspaceView<T> workspace,
            int env, int target_body, int target_frame, ReferenceFrame reference, T* output)
        {
            const bool write_frame = target_frame >= 0;
            const int body = write_frame ? model.frames[target_frame].parent_body : target_body;
            for (int column = 0; column < model.nv; ++column) {
                const std::size_t index
                    = (static_cast<std::size_t>(body) * model.nv + column) * workspace.batch_size
                    + env;
                const SpatialMotion<T> local_value = write_frame
                    ? model.frames[target_frame].Xframe.apply_motion(workspace.body_jacobian[index])
                    : workspace.body_jacobian[index];
                SpatialMotion<T> value = local_value;
                if (reference == ReferenceFrame::World) {
                    const SE3<T> target_pose = write_frame
                        ? workspace
                                .pose[static_cast<std::size_t>(body) * workspace.batch_size + env]
                            * model.frames[target_frame].Xframe.to_pose()
                        : workspace
                              .pose[static_cast<std::size_t>(body) * workspace.batch_size + env];
                    value = { target_pose.rotation.act(local_value.angular),
                        target_pose.rotation.act(local_value.linear) };
                }
                const std::size_t output_index
                    = static_cast<std::size_t>(6 * column) * workspace.batch_size + env;
                output[output_index + 0 * workspace.batch_size] = value.angular.x;
                output[output_index + 1 * workspace.batch_size] = value.angular.y;
                output[output_index + 2 * workspace.batch_size] = value.angular.z;
                output[output_index + 3 * workspace.batch_size] = value.linear.x;
                output[output_index + 4 * workspace.batch_size] = value.linear.y;
                output[output_index + 5 * workspace.batch_size] = value.linear.z;
            }
        }

        template <class T>
        __global__ void jacobian_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            int target_body, int target_frame, ReferenceFrame reference, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            const int support_body
                = target_frame >= 0 ? model.frames[target_frame].parent_body : target_body;
            for (int i = 0; i < model.njoints; ++i) {
                if (support_body >= 0 && !is_body_on_support_path(model, support_body, i)) {
                    continue;
                }
                const int parent = model.parent[i];
                for (int column = 0; column < model.nv; ++column) {
                    const std::size_t index
                        = (static_cast<std::size_t>(i) * model.nv + column) * workspace.batch_size
                        + env;
                    SpatialMotion<T> value { };
                    if (parent >= 0) {
                        const std::size_t parent_index
                            = (static_cast<std::size_t>(parent) * model.nv + column)
                                * workspace.batch_size
                            + env;
                        value = workspace
                                    .Xup[static_cast<std::size_t>(i) * workspace.batch_size + env]
                                    .apply_motion(workspace.body_jacobian[parent_index]);
                    }
                    workspace.body_jacobian[index] = value;
                }

                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int column = 0; column < model.joint_nv[i]; ++column) {
                        const std::size_t index
                            = (static_cast<std::size_t>(i) * model.nv + vi + column)
                                * workspace.batch_size
                            + env;
                        workspace.body_jacobian[index] += model.joint_subspaces[i * 6 + column];
                    }
                }
            }

            if (output != nullptr) {
                write_jacobian_output(
                    model, workspace, env, target_body, target_frame, reference, output);
            }
        }

        template <class T>
        __global__ void write_jacobian_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            int target_body, int target_frame, ReferenceFrame reference, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            write_jacobian_output(
                model, workspace, env, target_body, target_frame, reference, output);
        }

    } // namespace

    template <class T>
    void compute_jacobians(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || batch.has_body_jacobians()) {
            return;
        }
        batch.ensure_jacobian_storage();
        if (!batch.has_body_poses()) {
            forward_kinematics(model, batch, stream);
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(jacobian_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        jacobian_kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(), -1,
            -1, ReferenceFrame::Local, static_cast<T*>(nullptr));
        detail::check(cudaGetLastError(), "compute_jacobians kernel launch");
        batch.mark_body_jacobians();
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
        if (!batch.has_body_poses()) {
            forward_kinematics(model, batch, stream);
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(jacobian_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        if (batch.has_body_jacobians()) {
            write_jacobian_kernel<<<blocks, block_size, 0, stream>>>(
                model.view(), batch.workspace_view(), body, -1, reference, batch.jacobian_device());
            detail::check(cudaGetLastError(), "body_jacobian cached kernel launch");
        } else {
            jacobian_kernel<<<blocks, block_size, 0, stream>>>(
                model.view(), batch.workspace_view(), body, -1, reference, batch.jacobian_device());
            detail::check(cudaGetLastError(), "body_jacobian kernel launch");
        }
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
        if (!batch.has_body_poses()) {
            forward_kinematics(model, batch, stream);
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_
                    = detail::automatic_threads_per_block(jacobian_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        if (batch.has_body_jacobians()) {
            write_jacobian_kernel<<<blocks, block_size, 0, stream>>>(model.view(),
                batch.workspace_view(), -1, frame, reference, batch.jacobian_device());
            detail::check(cudaGetLastError(), "frame_jacobian cached kernel launch");
        } else {
            jacobian_kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
                -1, frame, reference, batch.jacobian_device());
            detail::check(cudaGetLastError(), "frame_jacobian kernel launch");
        }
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
