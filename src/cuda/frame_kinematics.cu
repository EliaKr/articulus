#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/detail/core/frame_kinematics_derivatives.hpp>

#include <articulus/algorithm/detail/core/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/detail/core/frame_kinematics_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <stdexcept>

namespace articulus::cuda
{
    namespace
    {

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const int* support, int support_count, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = frame_count;
            articulus::detail::algorithm_core::frame_kinematics(context, frames, frame_count,
                support, support_count, pose, velocity, acceleration, reference);
        }

        template <class T, class Exec>
        __global__ void frame_kinematics_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const int* support, int support_count, T* pose, T* velocity,
            T* acceleration, ReferenceFrame reference)
        {
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics, exec);
            detail::DynamicsContext<T, false> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = frame_count;
            articulus::detail::algorithm_core::frame_kinematics(context, frames, frame_count,
                support, support_count, pose, velocity, acceleration, reference, exec);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const T* dq,
            const T* dv, const T* da, const int* frames, int frame_count, const int* support,
            int support_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent,
            T* pose, T* velocity, T* acceleration, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = frame_count;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            articulus::detail::algorithm_core::frame_kinematics_jvp(context, frames, frame_count,
                support, support_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                velocity, acceleration, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_jvp_primal_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const int* support, int support_count, bool need_velocity,
            bool need_acceleration, T* pose, T* velocity, T* acceleration, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = frame_count;
            articulus::detail::algorithm_core::frame_kinematics_jvp_primal(context, frames,
                frame_count, support, support_count, need_velocity, need_acceleration, pose,
                velocity, acceleration, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* v_primal, const T* a_primal, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, const int* support, int support_count,
            bool need_velocity, bool need_acceleration, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, ReferenceFrame reference)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            const int primal_env = row / count;
            const std::size_t primal_stride = static_cast<std::size_t>(primal_ws.batch_size);
            const std::size_t tangent_stride = static_cast<std::size_t>(tangent_ws.batch_size);
            if (need_velocity || need_acceleration) {
                for (int index = 0; index < support_count; ++index) {
                    const int body = support[index];
                    const std::size_t src
                        = static_cast<std::size_t>(body) * primal_stride + primal_env;
                    const std::size_t dst = static_cast<std::size_t>(body) * tangent_stride + row;
                    if (need_velocity) {
                        tangent_ws.v[dst] = primal_ws.v[src];
                        tangent_ws.c[dst] = primal_ws.c[src];
                    }
                    if (need_acceleration) {
                        tangent_ws.a[dst] = primal_ws.a[src];
                    }
                }
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, v_primal, a_primal,
                row, nullptr, nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.primal_v = v_primal;
            context.primal_x = a_primal;
            context.frame_blocks = frame_count;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            articulus::detail::algorithm_core::frame_kinematics_jvp_tangent(context, frames,
                frame_count, support, support_count, pose_tangent, velocity_tangent,
                acceleration_tangent, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const int* support, int support_count, const T* pose_bar,
            const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar,
            ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = frame_count;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            articulus::detail::algorithm_core::frame_kinematics_vjp(context, frames, frame_count,
                support, support_count, pose_bar, velocity_bar, acceleration_bar, reference);
        }

        template <class T, bool HasMimic, class Target>
        __global__ void target_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, Target target,
            const int* support, int support_count, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::target_jacobian_columns(
                context, target, support, support_count, jacobian, jacobian_tangent, reference);
        }

        template <class T, bool HasMimic, class Target>
        __global__ void target_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, Target target, const int* support,
            int support_count, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::target_jacobian_vjp(
                context, target, support, support_count, jacobian_bar, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frames_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, const int* frames,
            int frame_count, const int* support, int support_count, const int* chain_offsets,
            const int* chain_bodies, T* jacobian, T* jacobian_tangent, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = frame_count * model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::frames_jacobian_columns(context, frames, frame_count,
                chain_offsets, chain_bodies, model.nv, jacobian, jacobian_tangent, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frames_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const int* frames, int frame_count,
            const int* support, int support_count, const int* chain_offsets,
            const int* chain_bodies, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = frame_count * model.nv;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::frames_jacobian_vjp(context, frames, frame_count,
                chain_offsets, chain_bodies, model.nv, jacobian_bar, reference);
        }

        template <class T, bool HasMimic>
        __global__ void bodies_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, const int* bodies,
            int body_count, const int* support, int support_count, const int* chain_offsets,
            const int* chain_bodies, T* jacobian, T* jacobian_tangent, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = body_count * model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies, body_count,
                chain_offsets, chain_bodies, model.nv, jacobian, jacobian_tangent, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_derivatives_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const int* support, int support_count, T* dv_dq, T* dv_dv, T* da_dq,
            T* da_dv, T* da_da, T* velocity, T* acceleration, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const bool need_accel = (da_dq != nullptr) || (da_dv != nullptr) || (da_da != nullptr)
                || (acceleration != nullptr);
            const bool need_vel
                = (dv_dq != nullptr) || (dv_dv != nullptr) || (velocity != nullptr) || need_accel;
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            articulus::detail::algorithm_core::frame_kinematics_derivatives_forward(
                context, support, support_count, need_vel, need_accel);
            context.frame_blocks = frame_count;
            articulus::detail::algorithm_core::frame_kinematics_derivatives_primals(
                context, frames, frame_count, velocity, acceleration, reference);
            context.frame_blocks = frame_count * model.nv;
            articulus::detail::algorithm_core::frame_kinematics_derivatives_columns(context, frames,
                frame_count, model.nv, dv_dq, dv_dv, da_dq, da_dv, da_da, reference);
        }

        template <class T, bool HasMimic>
        __global__ void bodies_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const int* bodies, int body_count,
            const int* support, int support_count, const int* chain_offsets,
            const int* chain_bodies, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_support_transforms(
                kinematics, support, support_count);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = body_count * model.nv;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::bodies_jacobian_vjp(context, bodies, body_count,
                chain_offsets, chain_bodies, model.nv, jacobian_bar, reference);
        }

        template <class T, bool HasMimic, class Target>
        __global__ void target_jacobian_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, Target target, const int* support, int support_count, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row,
                nullptr, nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.frame_blocks = model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::target_jacobian_columns(context, target, support,
                support_count, static_cast<T*>(nullptr), jacobian_tangent, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frames_jacobian_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, const int* frames, int frame_count, const int* chain_offsets,
            const int* chain_bodies, T* jacobian_tangent, ReferenceFrame reference)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row,
                nullptr, nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.frame_blocks = frame_count * model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::frames_jacobian_columns(context, frames, frame_count,
                chain_offsets, chain_bodies, model.nv, static_cast<T*>(nullptr), jacobian_tangent,
                reference);
        }

        template <class T, bool HasMimic>
        __global__ void bodies_jacobian_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, const int* bodies, int body_count, const int* chain_offsets,
            const int* chain_bodies, T* jacobian_tangent, ReferenceFrame reference)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row,
                nullptr, nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.frame_blocks = body_count * model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies, body_count,
                chain_offsets, chain_bodies, model.nv, static_cast<T*>(nullptr), jacobian_tangent,
                reference);
        }

    } // namespace

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianFrameTarget;
        const std::vector<int> frames { frame };
        const int* list = batch.frame_list_device(frames, stream);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_jvp_kernel<T, true, Target>
                                  : target_jacobian_jvp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_jacobian_jvp_threads_(batch),
            stream, "frame Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.dq_data(), Target { frame }, list + 1,
            batch.frame_support_count(), jacobian, jacobian_tangent, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const T* jacobian_bar, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianFrameTarget;
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const std::vector<int> frames { frame };
        const int* list = batch.frame_list_device(frames, stream);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_vjp_kernel<T, true, Target>
                                  : target_jacobian_vjp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_jacobian_vjp_threads_(batch),
            stream, "frame Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), Target { frame }, list + 1, batch.frame_support_count(), jacobian_bar,
            q_bar, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianBodyTarget;
        const int* support = batch.body_support_device(body, stream);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_jvp_kernel<T, true, Target>
                                  : target_jacobian_jvp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_body_jacobian_jvp_threads_(batch),
            stream, "body Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.dq_data(), Target { body }, support, batch.body_support_count(),
            jacobian, jacobian_tangent, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const T* jacobian_bar, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianBodyTarget;
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const int* support = batch.body_support_device(body, stream);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_vjp_kernel<T, true, Target>
                                  : target_jacobian_vjp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_body_jacobian_vjp_threads_(batch),
            stream, "body Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), Target { body }, support, batch.body_support_count(), jacobian_bar,
            q_bar, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || bodies.empty()) {
            return;
        }
        const int count = static_cast<int>(bodies.size());
        const std::size_t entries = static_cast<std::size_t>(batch.batch_size()) * count
            * static_cast<std::size_t>(batch.model_view().nv) * 6;
        if (jacobian != nullptr) {
            detail::check(cudaMemsetAsync(jacobian, 0, entries * sizeof(T), stream),
                "cudaMemsetAsync bodies jacobian");
        }
        if (jacobian_tangent != nullptr) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, entries * sizeof(T), stream),
                "cudaMemsetAsync bodies jacobian tangent");
        }
        const int* list = batch.body_list_device(bodies, stream);
        const int support_count = batch.body_support_count();
        const int* support = list + count;
        const int* chain_offsets = support + support_count;
        const int* chain_bodies = chain_offsets + count + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? bodies_jacobian_jvp_kernel<T, true> : bodies_jacobian_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_body_jacobian_jvp_threads_(batch),
            stream, "bodies Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), jacobian_tangent != nullptr ? batch.dq_data() : nullptr, list, count,
            support, support_count, chain_offsets, chain_bodies, jacobian, jacobian_tangent,
            reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, const T* jacobian_bar, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        if (bodies.empty()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const int count = static_cast<int>(bodies.size());
        const int* list = batch.body_list_device(bodies, stream);
        const int support_count = batch.body_support_count();
        const int* support = list + count;
        const int* chain_offsets = support + support_count;
        const int* chain_bodies = chain_offsets + count + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? bodies_jacobian_vjp_kernel<T, true> : bodies_jacobian_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_body_jacobian_vjp_threads_(batch),
            stream, "bodies Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), list, count, support, support_count, chain_offsets, chain_bodies,
            jacobian_bar, q_bar, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int, float*,
        float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        double*, double*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const double*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, ReferenceFrame, cudaStream_t);

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        const int count = static_cast<int>(frames.size());
        const std::size_t entries = static_cast<std::size_t>(batch.batch_size()) * count
            * static_cast<std::size_t>(batch.model_view().nv) * 6;
        if (jacobian != nullptr) {
            detail::check(cudaMemsetAsync(jacobian, 0, entries * sizeof(T), stream),
                "cudaMemsetAsync frames jacobian");
        }
        if (jacobian_tangent != nullptr) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, entries * sizeof(T), stream),
                "cudaMemsetAsync frames jacobian tangent");
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int support_count = batch.frame_support_count();
        const int* support = list + count;
        const int* chain_offsets = support + support_count;
        const int* chain_bodies = chain_offsets + count + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frames_jacobian_jvp_kernel<T, true> : frames_jacobian_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_jacobian_jvp_threads_(batch),
            stream, "frames Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), jacobian_tangent != nullptr ? batch.dq_data() : nullptr, list, count,
            support, support_count, chain_offsets, chain_bodies, jacobian, jacobian_tangent,
            reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* jacobian_bar, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        if (frames.empty()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const int count = static_cast<int>(frames.size());
        const int* list = batch.frame_list_device(frames, stream);
        const int support_count = batch.frame_support_count();
        const int* support = list + count;
        const int* chain_offsets = support + support_count;
        const int* chain_bodies = chain_offsets + count + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frames_jacobian_vjp_kernel<T, true> : frames_jacobian_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_jacobian_vjp_threads_(batch),
            stream, "frames Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), list, count, support, support_count, chain_offsets, chain_bodies,
            jacobian_bar, q_bar, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int, float*,
        float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const double*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, ReferenceFrame, cudaStream_t);

    template <class T>
    void frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose, T* velocity, T* acceleration,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int count = static_cast<int>(frames.size());
        const bool mimic = batch.model_view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                frame_kinematics_multi_regime_kernel<T, detail::WarpExec>,
                frame_kinematics_multi_regime_kernel<T, detail::BlockExec>,
                frame_kinematics_kernel<T, false>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    frame_kinematics_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "frame kinematics warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), batch.a_data(), list, count, list + count,
                    batch.frame_support_count(), pose, velocity, acceleration, reference);
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, frame_kinematics_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "frame kinematics block kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), batch.a_data(), list, count, list + count,
                    batch.frame_support_count(), pose, velocity, acceleration, reference);
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
        }
        const auto kernel
            = mimic ? frame_kinematics_kernel<T, true> : frame_kinematics_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_kinematics_threads_(batch),
            stream, "frame kinematics kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), list, count, list + count,
            batch.frame_support_count(), pose, velocity, acceleration, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, T* pose, T* velocity, T* acceleration, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        const int* list = batch.frame_list_device(frames, stream);
        const int count = static_cast<int>(frames.size());
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frame_kinematics_jvp_kernel<T, true> : frame_kinematics_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_kinematics_jvp_threads_(batch),
            stream, "frame kinematics JVP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(), batch.dq_data(),
            batch.dv_data(), batch.da_data(), list, count, list + count,
            batch.frame_support_count(), pose_tangent, velocity_tangent, acceleration_tangent, pose,
            velocity, acceleration, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const TangentGroup<T>& tangents, T* pose_tangent,
        T* velocity_tangent, T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty() || tangents.count <= 0) {
            return;
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int frame_count = static_cast<int>(frames.size());
        const int support_count = batch.frame_support_count();
        const bool need_velocity = velocity != nullptr || acceleration != nullptr
            || velocity_tangent != nullptr || acceleration_tangent != nullptr;
        const bool need_acceleration = acceleration != nullptr || acceleration_tangent != nullptr;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto primal_kernel = mimic ? frame_kinematics_jvp_primal_kernel<T, true>
                                         : frame_kinematics_jvp_primal_kernel<T, false>;
        {
            constexpr int block = 128;
            const unsigned blocks = static_cast<unsigned>((batch.batch_size() + block - 1) / block);
            primal_kernel<<<blocks, block, 0, stream>>>(batch.model_view(), batch.workspace_view(),
                batch.q_data(), batch.v_data(), batch.a_data(), list, frame_count,
                list + frame_count, support_count, need_velocity, need_acceleration, pose, velocity,
                acceleration, reference);
            detail::check(cudaGetLastError(), "frame kinematics JVP primal kernel launch");
        }

        Batch<T>& tangent = batch.tangent_batch(tangents.count);
        detail::DynamicsProductAccess<T>::ensure_jvp(tangent);
        const auto tangent_kernel = mimic ? frame_kinematics_jvp_tangent_group_kernel<T, true>
                                          : frame_kinematics_jvp_tangent_group_kernel<T, false>;
        {
            constexpr int block = 128;
            const unsigned blocks
                = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
            tangent_kernel<<<blocks, block, 0, stream>>>(tangent.model_view(),
                batch.workspace_view(), tangent.workspace_view(), tangents.count,
                need_velocity ? batch.v_data() : nullptr,
                need_acceleration ? batch.a_data() : nullptr, tangents.dq, tangents.dv, tangents.da,
                list, frame_count, list + frame_count, support_count, need_velocity,
                need_acceleration, pose_tangent, velocity_tangent, acceleration_tangent, reference);
            detail::check(cudaGetLastError(), "frame kinematics JVP tangent group kernel launch");
        }
        detail::DynamicsProductAccess<T>::invalidate(batch);
    }

    template <class T>
    void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        const int* list = batch.frame_list_device(frames, stream);
        const int count = static_cast<int>(frames.size());
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        T* a_bar = batch.rnea_vjp_a_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        detail::check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync v_bar");
        detail::check(cudaMemsetAsync(a_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync a_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frame_kinematics_vjp_kernel<T, true> : frame_kinematics_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_frame_kinematics_vjp_threads_(batch),
            stream, "frame kinematics VJP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(), list, count,
            list + count, batch.frame_support_count(), pose_bar, velocity_bar, acceleration_bar,
            q_bar, v_bar, a_bar, reference);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void frame_kinematics<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_kinematics<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, float*, float*, float*, ReferenceFrame,
        cudaStream_t);
    template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, double*, double*, double*,
        ReferenceFrame, cudaStream_t);
    template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, float*, float*, float*,
        float*, ReferenceFrame, cudaStream_t);
    template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, double*, double*,
        double*, double*, ReferenceFrame, cudaStream_t);

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream)
    {
        if (batch.batch_size() == 0 || tangents.count <= 0) {
            return;
        }
        frame_jacobian_jvp(
            model, batch, frame, jacobian, static_cast<T*>(nullptr), reference, stream);
        if (jacobian_tangent == nullptr) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianFrameTarget;
        const std::vector<int> frames { frame };
        const int* list = batch.frame_list_device(frames, stream);
        const bool mimic = batch.model_view().nmimic > 0;
        Batch<T>& tangent = batch.tangent_batch(tangents.count);
        const std::size_t tangent_bytes = static_cast<std::size_t>(tangent.batch_size())
            * static_cast<std::size_t>(batch.model_view().nv) * 6 * sizeof(T);
        if (tangent_bytes > 0) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, tangent_bytes, stream),
                "frame Jacobian JVP tangent group zeroing");
        }
        const auto kernel = mimic ? target_jacobian_jvp_tangent_group_kernel<T, true, Target>
                                  : target_jacobian_jvp_tangent_group_kernel<T, false, Target>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), tangents.count, tangents.dq, Target { frame }, list + 1,
            batch.frame_support_count(), jacobian_tangent, reference);
        detail::check(cudaGetLastError(), "frame Jacobian JVP tangent group kernel launch");
    }

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const TangentGroup<T>& tangents, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream)
    {
        if (batch.batch_size() == 0 || frames.empty() || tangents.count <= 0) {
            return;
        }
        frame_jacobian_jvp(
            model, batch, frames, jacobian, static_cast<T*>(nullptr), reference, stream);
        if (jacobian_tangent == nullptr) {
            return;
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int fcount = static_cast<int>(frames.size());
        const int scount = batch.frame_support_count();
        const int* chain_offsets = list + fcount + scount;
        const int* chain_bodies = chain_offsets + fcount + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        Batch<T>& tangent = batch.tangent_batch(tangents.count);
        const std::size_t tangent_bytes = static_cast<std::size_t>(tangent.batch_size())
            * static_cast<std::size_t>(fcount) * static_cast<std::size_t>(batch.model_view().nv) * 6
            * sizeof(T);
        if (tangent_bytes > 0) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, tangent_bytes, stream),
                "frames Jacobian JVP tangent group zeroing");
        }
        const auto kernel = mimic ? frames_jacobian_jvp_tangent_group_kernel<T, true>
                                  : frames_jacobian_jvp_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), tangents.count, tangents.dq, list, fcount, chain_offsets,
            chain_bodies, jacobian_tangent, reference);
        detail::check(cudaGetLastError(), "frames Jacobian JVP tangent group kernel launch");
    }

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent, ReferenceFrame reference,
        cudaStream_t stream)
    {
        if (batch.batch_size() == 0 || tangents.count <= 0) {
            return;
        }
        body_jacobian_jvp(
            model, batch, body, jacobian, static_cast<T*>(nullptr), reference, stream);
        if (jacobian_tangent == nullptr) {
            return;
        }
        using Target = articulus::detail::algorithm_core::JacobianBodyTarget;
        const int* support = batch.body_support_device(body, stream);
        const bool mimic = batch.model_view().nmimic > 0;
        Batch<T>& tangent = batch.tangent_batch(tangents.count);
        const std::size_t tangent_bytes = static_cast<std::size_t>(tangent.batch_size())
            * static_cast<std::size_t>(batch.model_view().nv) * 6 * sizeof(T);
        if (tangent_bytes > 0) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, tangent_bytes, stream),
                "body Jacobian JVP tangent group zeroing");
        }
        const auto kernel = mimic ? target_jacobian_jvp_tangent_group_kernel<T, true, Target>
                                  : target_jacobian_jvp_tangent_group_kernel<T, false, Target>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), tangents.count, tangents.dq, Target { body }, support,
            batch.body_support_count(), jacobian_tangent, reference);
        detail::check(cudaGetLastError(), "body Jacobian JVP tangent group kernel launch");
    }

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, const TangentGroup<T>& tangents, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference, cudaStream_t stream)
    {
        if (batch.batch_size() == 0 || bodies.empty() || tangents.count <= 0) {
            return;
        }
        body_jacobian_jvp(
            model, batch, bodies, jacobian, static_cast<T*>(nullptr), reference, stream);
        if (jacobian_tangent == nullptr) {
            return;
        }
        const int* list = batch.body_list_device(bodies, stream);
        const int bcount = static_cast<int>(bodies.size());
        const int scount = batch.body_support_count();
        const int* chain_offsets = list + bcount + scount;
        const int* chain_bodies = chain_offsets + bcount + 1;
        const bool mimic = batch.model_view().nmimic > 0;
        Batch<T>& tangent = batch.tangent_batch(tangents.count);
        const std::size_t tangent_bytes = static_cast<std::size_t>(tangent.batch_size())
            * static_cast<std::size_t>(bcount) * static_cast<std::size_t>(batch.model_view().nv) * 6
            * sizeof(T);
        if (tangent_bytes > 0) {
            detail::check(cudaMemsetAsync(jacobian_tangent, 0, tangent_bytes, stream),
                "bodies Jacobian JVP tangent group zeroing");
        }
        const auto kernel = mimic ? bodies_jacobian_jvp_tangent_group_kernel<T, true>
                                  : bodies_jacobian_jvp_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), tangents.count, tangents.dq, list, bcount, chain_offsets,
            chain_bodies, jacobian_tangent, reference);
        detail::check(cudaGetLastError(), "bodies Jacobian JVP tangent group kernel launch");
    }

    template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        const TangentGroup<float>&, float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const TangentGroup<double>&, double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, ReferenceFrame,
        cudaStream_t);
    template void frame_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, ReferenceFrame,
        cudaStream_t);
    template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&, int,
        const TangentGroup<float>&, float*, float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&, int,
        const TangentGroup<double>&, double*, double*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const TangentGroup<float>&, float*, float*, ReferenceFrame,
        cudaStream_t);
    template void body_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const TangentGroup<double>&, double*, double*, ReferenceFrame,
        cudaStream_t);

    template <class T>
    void frame_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* dv_dq, T* dv_dv, T* velocity, ReferenceFrame reference,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_valid_reference_frame(reference);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        const int fcount = static_cast<int>(frames.size());
        const std::size_t bytes = static_cast<std::size_t>(batch.batch_size())
            * static_cast<std::size_t>(fcount) * static_cast<std::size_t>(batch.model_view().nv) * 6
            * sizeof(T);
        T* outputs[2] = { dv_dq, dv_dv };
        for (int index = 0; index < 2; ++index) {
            if (outputs[index] != nullptr && bytes > 0) {
                detail::check(cudaMemsetAsync(outputs[index], 0, bytes, stream),
                    "frame velocity derivatives zeroing");
            }
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int* support = list + fcount;
        const int scount = batch.frame_support_count();
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? frame_kinematics_derivatives_kernel<T, true>
                                  : frame_kinematics_derivatives_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((batch.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(batch.model_view(), batch.workspace_view(),
            static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
            static_cast<const T*>(nullptr), list, fcount, support, scount, dv_dq, dv_dv,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), static_cast<T*>(nullptr), velocity,
            static_cast<T*>(nullptr), reference);
        detail::check(cudaGetLastError(), "frame velocity derivatives kernel launch");
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void frame_acceleration_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* da_dq, T* da_dv, T* da_da, T* acceleration,
        ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_valid_reference_frame(reference);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        const int fcount = static_cast<int>(frames.size());
        const std::size_t bytes = static_cast<std::size_t>(batch.batch_size())
            * static_cast<std::size_t>(fcount) * static_cast<std::size_t>(batch.model_view().nv) * 6
            * sizeof(T);
        T* outputs[3] = { da_dq, da_dv, da_da };
        for (int index = 0; index < 3; ++index) {
            if (outputs[index] != nullptr && bytes > 0) {
                detail::check(cudaMemsetAsync(outputs[index], 0, bytes, stream),
                    "frame acceleration derivatives zeroing");
            }
        }
        const int* list = batch.frame_list_device(frames, stream);
        const int* support = list + fcount;
        const int scount = batch.frame_support_count();
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? frame_kinematics_derivatives_kernel<T, true>
                                  : frame_kinematics_derivatives_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((batch.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(batch.model_view(), batch.workspace_view(),
            static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
            static_cast<const T*>(batch.a_data()), list, fcount, support, scount,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), da_dq, da_dv, da_da,
            static_cast<T*>(nullptr), acceleration, reference);
        detail::check(cudaGetLastError(), "frame acceleration derivatives kernel launch");
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void frame_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_velocity_derivatives<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_acceleration_derivatives<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_acceleration_derivatives<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, double*, ReferenceFrame, cudaStream_t);

    template void frame_kinematics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, const float*, const float*, ReferenceFrame,
        cudaStream_t);
    template void frame_kinematics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, const double*, const double*, ReferenceFrame,
        cudaStream_t);

} // namespace articulus::cuda
