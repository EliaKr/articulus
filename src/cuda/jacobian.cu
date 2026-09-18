#include <articulus/algorithm/cuda/jacobian.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> joint_world_motion(const ModelView<T>& model,
            const BatchWorkspaceView<T>& workspace, int body, int column, int env, bool use_cache)
        {
            const std::size_t index
                = (static_cast<std::size_t>(body) * 6 + column) * workspace.batch_size + env;
            if (use_cache) {
                return workspace.joint_jacobian[index];
            }
            const std::size_t pose_index
                = static_cast<std::size_t>(body) * workspace.batch_size + env;
            const SpatialTransform<T> world_from_body
                = SpatialTransform<T>::from_pose(workspace.pose[pose_index].inverse());
            return world_from_body.apply_motion(model.joint_subspaces[body * 6 + column]);
        }

        template <class T>
        __device__ void write_jacobian_output(const ModelView<T>& model,
            const BatchWorkspaceView<T>& workspace, int env, int target_body, int target_frame,
            ReferenceFrame reference, bool use_cache, T* output)
        {
            const bool write_frame = target_frame >= 0;
            const int body = write_frame ? model.frames[target_frame].parent_body : target_body;
            const std::size_t pose_index
                = static_cast<std::size_t>(body) * workspace.batch_size + env;
            const SpatialTransform<T> local_from_world
                = SpatialTransform<T>::from_pose(workspace.pose[pose_index]);
            const SpatialTransform<T> frame_transform = write_frame
                ? SpatialTransform<T>::from_pose(model.frames[target_frame].Xframe.to_pose())
                : SpatialTransform<T>::identity();
            const SE3<T> target_pose = write_frame
                ? workspace.pose[pose_index] * model.frames[target_frame].Xframe.to_pose()
                : workspace.pose[pose_index];

            for (int column = 0; column < model.nv; ++column) {
                const std::size_t output_index
                    = static_cast<std::size_t>(6 * column) * workspace.batch_size + env;
                for (int row = 0; row < 6; ++row) {
                    output[output_index + static_cast<std::size_t>(row) * workspace.batch_size]
                        = T(0);
                }
            }

            for (int current = body; current >= 0; current = model.parent[current]) {
                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                for (int joint_column = 0; joint_column < dimension; ++joint_column) {
                    const SpatialMotion<T> world_value = joint_world_motion(
                        model, workspace, current, joint_column, env, use_cache);
                    const SpatialMotion<T> body_value = local_from_world.apply_motion(world_value);
                    const SpatialMotion<T> frame_value
                        = write_frame ? frame_transform.apply_motion(body_value) : body_value;
                    const SpatialMotion<T> value = reference == ReferenceFrame::World
                        ? SpatialMotion<T> { target_pose.rotation.act(frame_value.angular),
                              target_pose.rotation.act(frame_value.linear) }
                        : frame_value;
                    const std::size_t output_index
                        = static_cast<std::size_t>(6 * (vi + joint_column)) * workspace.batch_size
                        + env;
                    output[output_index + 0 * workspace.batch_size] = value.angular.x;
                    output[output_index + 1 * workspace.batch_size] = value.angular.y;
                    output[output_index + 2 * workspace.batch_size] = value.angular.z;
                    output[output_index + 3 * workspace.batch_size] = value.linear.x;
                    output[output_index + 4 * workspace.batch_size] = value.linear.y;
                    output[output_index + 5 * workspace.batch_size] = value.linear.z;
                }
            }
        }

        template <class T>
        __global__ void compute_joint_jacobians_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int body = 0; body < model.njoints; ++body) {
                const int dimension = model.joint_nv[body];
                if (dimension == 0) {
                    continue;
                }
                const std::size_t pose_index
                    = static_cast<std::size_t>(body) * workspace.batch_size + env;
                const SpatialTransform<T> world_from_body
                    = SpatialTransform<T>::from_pose(workspace.pose[pose_index].inverse());
                for (int column = 0; column < dimension; ++column) {
                    const std::size_t index
                        = (static_cast<std::size_t>(body) * 6 + column) * workspace.batch_size
                        + env;
                    workspace.joint_jacobian[index]
                        = world_from_body.apply_motion(model.joint_subspaces[body * 6 + column]);
                }
            }
        }

        template <class T>
        __device__ bool on_support_path(const ModelView<T>& model, int target, int candidate)
        {
            for (int current = target; current >= 0; current = model.parent[current]) {
                if (current == candidate) {
                    return true;
                }
            }
            return false;
        }

        template <class T>
        __global__ void target_kinematics_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, int target_body)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            // Body indices are topological, as required by the full FK path.
            // Restricting the loop to the target support path avoids touching
            // unrelated branches while preserving parent-before-child order.
            for (int body = 0; body < model.njoints; ++body) {
                if (!on_support_path(model, target_body, body)) {
                    continue;
                }
                const int qi = model.q_index[body];
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nq[body]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[body].pose(joint_q);
                const SE3<T> local = model.Xtree[body].to_pose() * motion;
                const std::size_t index
                    = static_cast<std::size_t>(body) * workspace.batch_size + env;
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[body];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;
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
            write_jacobian_output(
                model, workspace, env, target_body, target_frame, reference, false, output);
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
                model, workspace, env, target_body, target_frame, reference, true, output);
        }

        template <class T>
        void compute_target_kinematics(
            const DeviceModel<T>& model, Batch<T>& batch, int target_body, cudaStream_t stream)
        {
            int block_size = batch.launch_config().threads_per_block;
            if (block_size == LaunchConfig::automatic) {
                block_size
                    = detail::automatic_threads_per_block(jacobian_kernel<T>, batch.batch_size());
            }
            const int blocks = detail::blocks_for(batch.batch_size(), block_size);
            target_kinematics_kernel<<<blocks, block_size, 0, stream>>>(
                model.view(), batch.workspace_view(), batch.q_data(), target_body);
            detail::check(cudaGetLastError(), "target kinematics kernel launch");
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
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_jacobian_threads_ == 0) {
                batch.automatic_jacobian_threads_ = detail::automatic_threads_per_block(
                    compute_joint_jacobians_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_jacobian_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        compute_joint_jacobians_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view());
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
        if (!batch.has_body_poses()) {
            compute_target_kinematics(model, batch, body, stream);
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
        if (batch.has_jacobians()) {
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
            compute_target_kinematics(model, batch, model.host_frames()[frame].parent_body, stream);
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
        if (batch.has_jacobians()) {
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
