#include <articulus/algorithm/cuda/kinematics.hpp>

#include "detail/dynamics.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void forward_velocities_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int qi = model.q_index[i];
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nq[i]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> local = model.Xtree[i].to_pose() * model.joint_models[i].pose(joint_q);
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;

                T joint_v[6] { };
                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nv[i]; ++coordinate) {
                        joint_v[coordinate] = v[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = detail::joint_motion(model, i, joint_v);
                const SpatialMotion<T> parent_v = parent >= 0
                    ? workspace.v[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                workspace.v[index] = workspace.Xup[index].apply_motion(parent_v) + vj;
                workspace.c[index] = cross_motion(workspace.v[index], vj);
            }
        }

        template <class T>
        __global__ void forward_accelerations_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int qi = model.q_index[i];
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nq[i]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> local = model.Xtree[i].to_pose() * model.joint_models[i].pose(joint_q);
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;

                T joint_v[6] { };
                T joint_a[6] { };
                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nv[i]; ++coordinate) {
                        joint_v[coordinate] = v[(vi + coordinate) * workspace.batch_size + env];
                        joint_a[coordinate] = a[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = detail::joint_motion(model, i, joint_v);
                const SpatialMotion<T> a_motion = detail::joint_motion(model, i, joint_a);
                const SpatialMotion<T> parent_v = parent >= 0
                    ? workspace.v[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                const SpatialMotion<T> parent_a = parent >= 0
                    ? workspace.a[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                workspace.v[index] = workspace.Xup[index].apply_motion(parent_v) + vj;
                workspace.c[index] = cross_motion(workspace.v[index], vj);
                workspace.a[index]
                    = workspace.Xup[index].apply_motion(parent_a) + a_motion + workspace.c[index];
            }
        }

        template <class T>
        __global__ void update_frame_velocities_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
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
                workspace.frame_v[frame_index] = frame.Xframe.apply_motion(workspace.v[body_index]);
            }
        }

        template <class T>
        __global__ void update_frame_accelerations_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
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
                workspace.frame_a[frame_index] = frame.Xframe.apply_motion(workspace.a[body_index]);
            }
        }

    } // namespace

    template <class T>
    void forward_velocities(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_velocities_threads_ == 0) {
                batch.automatic_forward_velocities_threads_ = detail::automatic_threads_per_block(
                    forward_velocities_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_forward_velocities_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        forward_velocities_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_data(), batch.v_data());
        detail::check(cudaGetLastError(), "forward_velocities kernel launch");
        batch.mark_body_velocities();
    }

    template <class T>
    void update_frame_velocities(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.require_body_velocities();
#endif
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_update_frame_velocities_threads_ == 0) {
                batch.automatic_update_frame_velocities_threads_
                    = detail::automatic_threads_per_block(
                        update_frame_velocities_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_update_frame_velocities_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        update_frame_velocities_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view());
        detail::check(cudaGetLastError(), "update_frame_velocities kernel launch");
        batch.mark_frame_velocities();
    }

    template <class T>
    void forward_frame_velocities(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_velocities(model, batch, stream);
        update_frame_velocities(model, batch, stream);
    }

    template <class T>
    void forward_accelerations(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_accelerations_threads_ == 0) {
                batch.automatic_forward_accelerations_threads_
                    = detail::automatic_threads_per_block(
                        forward_accelerations_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_forward_accelerations_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        forward_accelerations_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data());
        detail::check(cudaGetLastError(), "forward_accelerations kernel launch");
        batch.mark_body_accelerations();
    }

    template <class T>
    void update_frame_accelerations(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.require_body_accelerations();
#endif
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_update_frame_accelerations_threads_ == 0) {
                batch.automatic_update_frame_accelerations_threads_
                    = detail::automatic_threads_per_block(
                        update_frame_accelerations_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_update_frame_accelerations_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        update_frame_accelerations_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view());
        detail::check(cudaGetLastError(), "update_frame_accelerations kernel launch");
        batch.mark_frame_accelerations();
    }

    template <class T>
    void forward_frame_accelerations(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_accelerations(model, batch, stream);
        update_frame_accelerations(model, batch, stream);
    }

    template void forward_velocities<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void update_frame_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void update_frame_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void forward_frame_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_frame_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void forward_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void update_frame_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void update_frame_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void forward_frame_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_frame_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
