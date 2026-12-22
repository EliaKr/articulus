#include <articulus/algorithm/cuda/kinematics.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        // The batch's body states, exported (see body_states): poses as 12 entries,
        // motions as 6 in `reference`, robot-major.
        template <class T>
        __global__ void body_states_kernel(BatchWorkspaceView<T> workspace, T* pose, T* velocity,
            T* acceleration, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const int bodies = workspace.njoints;
            const auto index = [&](int body, int entries, int entry) {
                return (static_cast<std::size_t>(env) * bodies + body) * entries + entry;
            };
            const auto store_motion = [&](T* array, int body, const SpatialMotion<T>& motion) {
                array[index(body, 6, 0)] = motion.angular.x;
                array[index(body, 6, 1)] = motion.angular.y;
                array[index(body, 6, 2)] = motion.angular.z;
                array[index(body, 6, 3)] = motion.linear.x;
                array[index(body, 6, 4)] = motion.linear.y;
                array[index(body, 6, 5)] = motion.linear.z;
            };
            for (int body = 0; body < bodies; ++body) {
                const std::size_t element
                    = static_cast<std::size_t>(body) * workspace.batch_size + env;
                const SE3<T>& world = workspace.pose[element];
                if (pose != nullptr) {
                    const Mat3<T>& rotation = world.rotation.matrix();
                    for (int entry = 0; entry < 9; ++entry) {
                        pose[index(body, 12, entry)] = rotation.v[entry];
                    }
                    pose[index(body, 12, 9)] = world.translation.x;
                    pose[index(body, 12, 10)] = world.translation.y;
                    pose[index(body, 12, 11)] = world.translation.z;
                }
                if (velocity != nullptr) {
                    store_motion(
                        velocity, body, express_motion(workspace.v[element], world, reference));
                }
                if (acceleration != nullptr) {
                    store_motion(
                        acceleration, body, express_motion(workspace.a[element], world, reference));
                }
            }
        }

        template <class T, class Exec>
        __global__ void forward_kinematics_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q)
        {
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context, exec);
        }

        template <class T, class Exec>
        __global__ void update_frames_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T> context { model, workspace, nullptr, env };
            articulus::detail::algorithm_core::update_frames(context, exec);
        }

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

        // Same as forward_kinematics_kernel, but with mimic-joint resolution compiled
        // in; separate so the plain kernel keeps its register budget.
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

        // Same as forward_velocities_kernel, but with mimic-joint resolution compiled
        // in.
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

        // Same as forward_accelerations_kernel, but with mimic-joint resolution
        // compiled in.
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
        __global__ void frame_velocity_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            int frame, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_velocity(context, frame);
            if (reference != ReferenceFrame::Local) {
                const auto& fd = model.frames[frame];
                const SE3<T>& parent_pose
                    = workspace.pose[static_cast<std::size_t>(fd.parent_body) * workspace.batch_size
                        + env];
                const SE3<T> frame_pose = parent_pose * fd.Xframe.to_pose();
                context.frame_velocity(frame) = articulus::express_motion(
                    context.frame_velocity(frame), frame_pose, reference);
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
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_accelerations(context);
        }

        template <class T>
        __global__ void frame_acceleration_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, int frame, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T> context { model, workspace, nullptr, nullptr, env };
            articulus::detail::algorithm_core::update_frame_acceleration(context, frame);
            if (reference != ReferenceFrame::Local) {
                const auto& fd = model.frames[frame];
                const SE3<T>& parent_pose
                    = workspace.pose[static_cast<std::size_t>(fd.parent_body) * workspace.batch_size
                        + env];
                const SE3<T> frame_pose = parent_pose * fd.Xframe.to_pose();
                context.frame_acceleration(frame) = articulus::express_motion(
                    context.frame_acceleration(frame), frame_pose, reference);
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
        const bool mimic = model.view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                forward_kinematics_multi_regime_kernel<T, detail::WarpExec>,
                forward_kinematics_multi_regime_kernel<T, detail::BlockExec>,
                forward_kinematics_kernel<T>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    forward_kinematics_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "forward_kinematics warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data());
                articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, forward_kinematics_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "forward_kinematics block kernel launch", mv, batch.workspace_view(),
                    batch.q_data());
                articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
                return;
            }
        }
        const auto kernel
            = mimic ? forward_kinematics_mimic_kernel<T> : forward_kinematics_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_forward_kinematics_threads_(batch),
            stream, "forward_kinematics kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data());
        articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
    }

    template <class T>
    void update_frames(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::cuda::detail::BatchAccess::require_body_poses(batch);
#endif
        articulus::cuda::detail::BatchAccess::ensure_frame_pose_storage(batch);
        {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.nframes, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                update_frames_multi_regime_kernel<T, detail::WarpExec>,
                update_frames_multi_regime_kernel<T, detail::BlockExec>,
                update_frames_kernel<T>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    update_frames_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "update_frames warp kernel launch", mv, batch.workspace_view());
                articulus::cuda::detail::BatchAccess::mark_frame_poses(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.nframes),
                    0, update_frames_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "update_frames block kernel launch", mv, batch.workspace_view());
                articulus::cuda::detail::BatchAccess::mark_frame_poses(batch);
                return;
            }
        }
        detail::launch_kernel(batch, update_frames_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_update_frames_threads_(batch), stream,
            "update_frames kernel launch", batch.model_view(), batch.workspace_view());
        articulus::cuda::detail::BatchAccess::mark_frame_poses(batch);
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
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_forward_velocities_threads_(batch),
            stream, "forward_velocities kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data());
        articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
    }

    template <class T>
    void update_frame_velocities(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::cuda::detail::BatchAccess::require_body_velocities(batch);
#endif
        detail::launch_kernel(batch, update_frame_velocities_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_update_frame_velocities_threads_(batch),
            stream, "update_frame_velocities kernel launch", batch.model_view(),
            batch.workspace_view());
        articulus::cuda::detail::BatchAccess::mark_frame_velocities(batch);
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
        articulus::cuda::detail::BatchAccess::require_body_velocities(batch);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, frame_velocity_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_frame_velocity_threads_(batch), stream,
            "frame_velocity kernel launch", batch.model_view(), batch.workspace_view(), frame,
            reference);
        articulus::cuda::detail::BatchAccess::mark_frame_velocity_target(batch, frame, reference);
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
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_forward_accelerations_threads_(batch),
            stream, "forward_accelerations kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data());
        articulus::cuda::detail::BatchAccess::mark_body_accelerations(batch);
    }

    template <class T>
    void update_frame_accelerations(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::cuda::detail::BatchAccess::require_body_accelerations(batch);
#endif
        detail::launch_kernel(batch, update_frame_accelerations_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_update_frame_accelerations_threads_(
                batch),
            stream, "update_frame_accelerations kernel launch", batch.model_view(),
            batch.workspace_view());
        articulus::cuda::detail::BatchAccess::mark_frame_accelerations(batch);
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
        articulus::cuda::detail::BatchAccess::require_body_accelerations(batch);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, frame_acceleration_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_frame_acceleration_threads_(batch),
            stream, "frame_acceleration kernel launch", batch.model_view(), batch.workspace_view(),
            frame, reference);
        articulus::cuda::detail::BatchAccess::mark_frame_acceleration_target(
            batch, frame, reference);
    }

    template <class T>
    void forward_frame_accelerations(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_accelerations(model, batch, stream);
        update_frame_accelerations(model, batch, stream);
    }

    template <class T>
    void body_states(const DeviceModel<T>& model, Batch<T>& batch, T* pose, T* velocity,
        T* acceleration, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_valid_reference_frame(reference);
        if ((pose != nullptr || reference != ReferenceFrame::Local) && !batch.has_body_poses()) {
            throw std::logic_error("CUDA body_states needs the body poses computed first");
        }
        if (velocity != nullptr && !batch.has_body_velocities()) {
            throw std::logic_error("CUDA body_states needs the body velocities computed first");
        }
        if (acceleration != nullptr && !batch.has_body_accelerations()) {
            throw std::logic_error("CUDA body_states needs the body accelerations computed first");
        }
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, body_states_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_body_states_threads_(batch), stream,
            "body_states kernel launch", batch.workspace_view(), pose, velocity, acceleration,
            reference);
    }

    template void body_states<float>(const DeviceModel<float>&, Batch<float>&, float*, float*,
        float*, ReferenceFrame, cudaStream_t);
    template void body_states<double>(const DeviceModel<double>&, Batch<double>&, double*, double*,
        double*, ReferenceFrame, cudaStream_t);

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
