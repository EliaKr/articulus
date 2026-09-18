#include <articulus/algorithm/cuda/kinematics.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void forward_kinematics_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nq[i]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(joint_q);
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;
            }
        }

        template <class T>
        __global__ void update_frames_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                const FrameModelView<T>& frame = model.frames[i];
                const std::size_t frame_index
                    = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const std::size_t body_index
                    = static_cast<std::size_t>(frame.parent_body) * workspace.batch_size + env;
                workspace.frame_pose[frame_index]
                    = workspace.pose[body_index] * frame.Xframe.to_pose();
            }
        }

    } // namespace

    template <class T>
    void forward_kinematics(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_kinematics_threads_ == 0) {
                batch.automatic_forward_kinematics_threads_ = detail::automatic_threads_per_block(
                    forward_kinematics_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_forward_kinematics_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        forward_kinematics_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_data());
        detail::check(cudaGetLastError(), "forward_kinematics kernel launch");
        batch.mark_body_poses();
    }

    template <class T>
    void update_frames(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.require_body_poses();
#endif
        batch.ensure_frame_pose_storage();
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_update_frames_threads_ == 0) {
                batch.automatic_update_frames_threads_ = detail::automatic_threads_per_block(
                    update_frames_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_update_frames_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        update_frames_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view());
        detail::check(cudaGetLastError(), "update_frames kernel launch");
        batch.mark_frame_poses();
    }

    template <class T>
    void forward_frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_kinematics(model, batch, stream);
        update_frames(model, batch, stream);
    }

    template void forward_kinematics<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void update_frames<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void update_frames<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void forward_frame_kinematics<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_frame_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
