#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_vjp.hpp>

#include <articulus/algorithm/detail/core/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/detail/core/frame_kinematics_vjp.hpp>

#include "detail/dynamics_context.hpp"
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
            bool robot_major, ReferenceFrame reference)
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
            context.frame_major_count = robot_major ? frame_count : 0;
            articulus::detail::algorithm_core::frame_kinematics(context, frames, frame_count,
                support, support_count, pose, velocity, acceleration, reference);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const T* dq,
            const T* dv, const T* da, const int* frames, int frame_count, const int* support,
            int support_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent,
            bool robot_major)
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
            context.frame_major_count = robot_major ? frame_count : 0;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            articulus::detail::algorithm_core::frame_kinematics_jvp(context, frames, frame_count,
                support, support_count, pose_tangent, velocity_tangent, acceleration_tangent);
        }

        template <class T, bool HasMimic>
        __global__ void frame_kinematics_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const int* support, int support_count, const T* pose_bar,
            const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar,
            bool robot_major)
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
            context.frame_major_count = robot_major ? frame_count : 0;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            articulus::detail::algorithm_core::frame_kinematics_vjp(context, frames, frame_count,
                support, support_count, pose_bar, velocity_bar, acceleration_bar);
        }

        template <class T, bool HasMimic, class Target>
        __global__ void target_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, Target target,
            const int* support, int support_count, T* jacobian, T* jacobian_tangent,
            bool robot_major)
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
            context.frame_major_count = robot_major ? model.nv : 0;
            context.dq_input = dq;
            articulus::detail::algorithm_core::target_jacobian_columns(
                context, target, support, support_count, jacobian, jacobian_tangent);
        }

        template <class T, bool HasMimic, class Target>
        __global__ void target_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, Target target, const int* support,
            int support_count, const T* jacobian_bar, T* q_bar, bool robot_major)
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
            context.frame_major_count = robot_major ? model.nv : 0;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::target_jacobian_vjp(
                context, target, support, support_count, jacobian_bar);
        }

    } // namespace

    template <class T>
    void frame_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int frame, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream)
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
        const int* list = batch.frame_list_device(frames);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_jvp_kernel<T, true, Target>
                                  : target_jacobian_jvp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel, batch.automatic_frame_jacobian_jvp_threads_, stream,
            "frame Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.dq_data(), Target { frame }, list + 1,
            batch.frame_support_count(), jacobian, jacobian_tangent, robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void frame_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream)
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
        batch.ensure_world_transform_storage();
        const std::vector<int> frames { frame };
        const int* list = batch.frame_list_device(frames);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_vjp_kernel<T, true, Target>
                                  : target_jacobian_vjp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel, batch.automatic_frame_jacobian_vjp_threads_, stream,
            "frame Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), Target { frame }, list + 1, batch.frame_support_count(), jacobian_bar,
            q_bar, robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void body_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, int body, T* jacobian,
        T* jacobian_tangent, bool robot_major, cudaStream_t stream)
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
        const int* support = batch.body_support_device(body);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_jvp_kernel<T, true, Target>
                                  : target_jacobian_jvp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel, batch.automatic_body_jacobian_jvp_threads_, stream,
            "body Jacobian JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.dq_data(), Target { body }, support, batch.body_support_count(),
            jacobian, jacobian_tangent, robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void body_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch, int body,
        const T* jacobian_bar, bool robot_major, cudaStream_t stream)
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
        batch.ensure_world_transform_storage();
        const int* support = batch.body_support_device(body);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_vjp_kernel<T, true, Target>
                                  : target_jacobian_vjp_kernel<T, false, Target>;
        detail::launch_kernel(batch, kernel, batch.automatic_body_jacobian_vjp_threads_, stream,
            "body Jacobian VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), Target { body }, support, batch.body_support_count(), jacobian_bar,
            q_bar, robot_major);
        batch.invalidate_computed_state();
    }

    template void body_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, int, float*, float*, bool, cudaStream_t);
    template void body_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, int, double*, double*, bool, cudaStream_t);
    template void body_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, bool, cudaStream_t);
    template void body_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, int, const double*, bool, cudaStream_t);

    template void frame_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, int, float*, float*, bool, cudaStream_t);
    template void frame_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, int, double*, double*, bool, cudaStream_t);
    template void frame_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, int, const float*, bool, cudaStream_t);
    template void frame_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, int, const double*, bool, cudaStream_t);

    template <class T>
    void frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose, T* velocity, T* acceleration, bool robot_major,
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
        const int* list = batch.frame_list_device(frames);
        const int count = static_cast<int>(frames.size());
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frame_kinematics_kernel<T, true> : frame_kinematics_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_frame_kinematics_threads_, stream,
            "frame kinematics kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), list, count, list + count,
            batch.frame_support_count(), pose, velocity, acceleration, robot_major, reference);
        batch.invalidate_computed_state();
    }

    template <class T>
    void frame_kinematics_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, bool robot_major, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        batch.ensure_jvp_scratch_storage();
        const int* list = batch.frame_list_device(frames);
        const int count = static_cast<int>(frames.size());
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? frame_kinematics_jvp_kernel<T, true> : frame_kinematics_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_frame_kinematics_jvp_threads_, stream,
            "frame kinematics JVP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), batch.dq_data(), batch.dv_data(),
            batch.da_data(), list, count, list + count, batch.frame_support_count(), pose_tangent,
            velocity_tangent, acceleration_tangent, robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void frame_kinematics_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, const T* pose_bar, const T* velocity_bar,
        const T* acceleration_bar, bool robot_major, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || frames.empty()) {
            return;
        }
        batch.ensure_vjp_scratch_storage();
        const int* list = batch.frame_list_device(frames);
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
        detail::launch_kernel(batch, kernel, batch.automatic_frame_kinematics_vjp_threads_, stream,
            "frame kinematics VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), list, count, list + count,
            batch.frame_support_count(), pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar,
            a_bar, robot_major);
        batch.invalidate_computed_state();
    }

    template void frame_kinematics<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, ReferenceFrame, cudaStream_t);
    template void frame_kinematics<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, ReferenceFrame, cudaStream_t);
    template void frame_kinematics_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, float*, float*, bool, cudaStream_t);
    template void frame_kinematics_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, double*, double*, bool, cudaStream_t);
    template void frame_kinematics_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, const float*, const float*, const float*, bool, cudaStream_t);
    template void frame_kinematics_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, const double*, const double*, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
