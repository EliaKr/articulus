#include <articulus/algorithm/cuda/kinematics.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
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
            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
        }

        // Same as forward_kinematics_kernel, but with mimic-joint resolution compiled in;
        // separate so the plain kernel keeps its register budget.
        template <class T>
        __global__ void forward_kinematics_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
        }

        template <class T>
        __global__ void update_frames_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T> context { model, workspace, nullptr, env };
            articulus::detail::algorithm_core::update_frames(context);
        }

        template <class T>
        __global__ void forward_velocities_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
            detail::DynamicsContext<T, false> motion_context { model, workspace, v, nullptr, env };
            articulus::detail::algorithm_core::forward_velocities(motion_context);
        }

        // Same as forward_velocities_kernel, but with mimic-joint resolution compiled in.
        template <class T>
        __global__ void forward_velocities_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
            detail::DynamicsContext<T, true> motion_context { model, workspace, v, nullptr, env };
            articulus::detail::algorithm_core::forward_velocities(motion_context);
        }

        template <class T>
        __global__ void forward_accelerations_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
            detail::DynamicsContext<T, false> motion_context { model, workspace, v, a, env };
            articulus::detail::algorithm_core::forward_velocities(motion_context);
            articulus::detail::algorithm_core::forward_accelerations(motion_context);
        }

        // Same as forward_accelerations_kernel, but with mimic-joint resolution compiled in.
        template <class T>
        __global__ void forward_accelerations_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context);
            detail::DynamicsContext<T, true> motion_context { model, workspace, v, a, env };
            articulus::detail::algorithm_core::forward_velocities(motion_context);
            articulus::detail::algorithm_core::forward_accelerations(motion_context);
        }

        template <class T>
        __global__ void update_frame_velocities_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_velocities(context);
        }

        template <class T>
        __global__ void frame_velocity_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, int frame)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_velocity(context, frame);
        }

        template <class T>
        __global__ void update_frame_accelerations_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_accelerations(context);
        }

        template <class T>
        __global__ void frame_acceleration_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, int frame)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_acceleration(context, frame);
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
        const bool mimic = model.view().nmimic > 0;
        const auto kernel
            = mimic ? forward_kinematics_mimic_kernel<T> : forward_kinematics_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_kinematics_threads_ == 0) {
                batch.automatic_forward_kinematics_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_forward_kinematics_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(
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

    template <class T>
    void forward_velocities(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = model.view().nmimic > 0;
        const auto kernel
            = mimic ? forward_velocities_mimic_kernel<T> : forward_velocities_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_velocities_threads_ == 0) {
                batch.automatic_forward_velocities_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_forward_velocities_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(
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
    void frame_velocity(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_valid_reference_frame(reference);
        if (frame < 0 || frame >= model.view().nframes) {
            throw std::out_of_range("Articulus CUDA frame velocity index is out of range");
        }
        batch.require_body_velocities();
#else
        (void)reference;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_update_frame_velocities_threads_ == 0) {
                batch.automatic_update_frame_velocities_threads_
                    = detail::automatic_threads_per_block(
                        frame_velocity_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_update_frame_velocities_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        frame_velocity_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), frame);
        detail::check(cudaGetLastError(), "frame_velocity kernel launch");
        batch.mark_frame_velocity_target(frame);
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
        const bool mimic = model.view().nmimic > 0;
        const auto kernel
            = mimic ? forward_accelerations_mimic_kernel<T> : forward_accelerations_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_forward_accelerations_threads_ == 0) {
                batch.automatic_forward_accelerations_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_forward_accelerations_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(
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
    void frame_acceleration(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_valid_reference_frame(reference);
        if (frame < 0 || frame >= model.view().nframes) {
            throw std::out_of_range("Articulus CUDA frame acceleration index is out of range");
        }
        batch.require_body_accelerations();
#else
        (void)reference;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_update_frame_accelerations_threads_ == 0) {
                batch.automatic_update_frame_accelerations_threads_
                    = detail::automatic_threads_per_block(
                        frame_acceleration_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_update_frame_accelerations_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        frame_acceleration_kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), frame);
        detail::check(cudaGetLastError(), "frame_acceleration kernel launch");
        batch.mark_frame_acceleration_target(frame);
    }

    template <class T>
    void forward_frame_accelerations(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_accelerations(model, batch, stream);
        update_frame_accelerations(model, batch, stream);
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
    template void forward_velocities<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void update_frame_velocities<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void update_frame_velocities<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void frame_velocity<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void frame_velocity<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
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
    template void frame_acceleration<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void frame_acceleration<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void forward_frame_accelerations<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_frame_accelerations<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
