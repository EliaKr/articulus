#include <articulus/algorithm/cuda/center_of_mass.hpp>

#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass_vjp.hpp>

#include "detail/center_of_mass_context.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/motion_state.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ void store_vector(T* output, int env, int batch_size, const Vec3<T>& value)
        {
            output[env] = value.x;
            output[batch_size + env] = value.y;
            output[2 * static_cast<std::size_t>(batch_size) + env] = value.z;
        }

        // HasMimic selects whether mimic-joint resolution is compiled in, same as the other
        // kernel families (rnea_kernel/rnea_mimic_kernel, etc.); here it is a template
        // parameter rather than a second named kernel because it must also propagate into
        // prepare_motion_state and CenterOfMassContext.
        template <class T, bool HasMimic>
        __global__ void center_of_mass_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, int level, bool poses, bool velocities,
            bool accelerations, T* com, T* com_velocity, T* com_acceleration)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(
                model, workspace, q, v, a, env, poses, velocities, accelerations);
            detail::CenterOfMassContext<T, HasMimic> context { model, workspace, q, env, false,
                false };
            Vec3<T> position { }, velocity { }, acceleration { };
            using articulus::detail::algorithm_core::center_of_mass_state;
            if (level == 0) {
                center_of_mass_state<decltype(context), false, false>(
                    context, position, &velocity, &acceleration);
            } else if (level == 1) {
                center_of_mass_state<decltype(context), true, false>(
                    context, position, &velocity, &acceleration);
            } else {
                center_of_mass_state<decltype(context), true, true>(
                    context, position, &velocity, &acceleration);
            }
            store_vector(com, env, workspace.batch_size, position);
            if (level >= 1) {
                store_vector(com_velocity, env, workspace.batch_size, velocity);
            }
            if (level >= 2) {
                store_vector(com_acceleration, env, workspace.batch_size, acceleration);
            }
        }

        template <class T, bool HasMimic>
        __global__ void com_jacobian_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, bool poses, bool velocities, bool cached, bool cached_rates,
            bool derivative, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false);
            detail::CenterOfMassContext<T, HasMimic> context { model, workspace, q, env,
                cached && !poses, cached_rates && !poses && !velocities };
            if (derivative) {
                articulus::detail::algorithm_core::compute_com_jacobian_derivative(context, output);
            } else {
                articulus::detail::algorithm_core::compute_com_jacobian(context, output);
            }
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* com_bar, T* q_bar,
            bool robot_major)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_major_count = robot_major ? 1 : 0;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::center_of_mass_vjp(context, com_bar);
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, T* jacobian,
            T* jacobian_tangent, bool robot_major)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_major_count = robot_major ? model.nv : 0;
            context.dq_input = dq;
            articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                context, jacobian, jacobian_tangent);
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* jacobian_bar, T* q_bar,
            bool robot_major)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_major_count = robot_major ? model.nv : 0;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::center_of_mass_jacobian_vjp(context, jacobian_bar);
        }

    } // namespace

    template <class T>
    void center_of_mass_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_kernel<T, true> : center_of_mass_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_threads_, stream,
            "center_of_mass kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), static_cast<const T*>(batch.dq_data()), static_cast<const T*>(nullptr),
            1, true, true, false, batch.com_, batch.com_velocity_, batch.com_acceleration_);
        // The body velocities and the center's velocity are those along dq, not v.
        batch.invalidate_computed_state();
    }

    template <class T>
    void center_of_mass(
        const DeviceModel<T>& model, Batch<T>& batch, int level, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (level < 0 || level > 2) {
            throw std::invalid_argument("Articulus CUDA center-of-mass level must be 0, 1 or 2");
        }
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        const bool poses = !batch.has_body_poses();
        const bool velocities = level >= 1 && (poses || !batch.body_velocities_valid_);
        const bool accelerations = level >= 2 && (poses || !batch.body_accelerations_valid_);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_kernel<T, true> : center_of_mass_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_threads_, stream,
            "center_of_mass kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), level, poses, velocities, accelerations,
            batch.com_, batch.com_velocity_, batch.com_acceleration_);
        if (accelerations) {
            batch.mark_body_accelerations();
        } else if (velocities) {
            batch.mark_body_velocities();
        } else if (poses) {
            batch.mark_body_poses();
        }
        batch.com_valid_ = true;
        if (level >= 1) {
            batch.com_velocity_valid_ = true;
        }
        if (level >= 2) {
            batch.com_acceleration_valid_ = true;
        }
    }

    template <class T>
    void center_of_mass_jacobian(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        batch.ensure_jacobian_storage();
        const bool poses = !batch.has_body_poses();
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_jacobian_threads_,
            stream, "center_of_mass_jacobian kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), poses, false,
            batch.has_jacobians(), false, false, batch.com_jacobian_);
        if (poses) {
            batch.mark_body_poses();
        }
        batch.com_jacobian_valid_ = true;
    }

    template <class T>
    void center_of_mass_jacobian_time_derivative(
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
        batch.ensure_center_of_mass_storage();
        batch.ensure_jacobian_storage();
        const bool poses = !batch.has_body_poses();
        const bool velocities = poses || !batch.body_velocities_valid_;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_jacobian_threads_,
            stream, "center_of_mass_jacobian_time_derivative kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
            batch.has_jacobians(), batch.has_jacobian_rates(), true,
            batch.com_jacobian_derivative_);
        if (velocities) {
            batch.mark_body_velocities();
        }
        batch.com_jacobian_derivative_valid_ = true;
    }

    template void center_of_mass_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void center_of_mass_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void center_of_mass<float>(
        const DeviceModel<float>&, Batch<float>&, int, cudaStream_t);
    template void center_of_mass<double>(
        const DeviceModel<double>&, Batch<double>&, int, cudaStream_t);
    template void center_of_mass_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void center_of_mass_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void center_of_mass_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void center_of_mass_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

    template <class T>
    void center_of_mass_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        bool robot_major, cudaStream_t stream)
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
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_vjp_kernel<T, true> : center_of_mass_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_vjp_threads_, stream,
            "center of mass VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), com_bar, q_bar, robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* jacobian,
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
        batch.ensure_world_transform_storage();
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_jacobian_jvp_kernel<T, true>
                                  : center_of_mass_jacobian_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_jacobian_jvp_threads_,
            stream, "center of mass Jacobian JVP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.dq_data(), jacobian, jacobian_tangent,
            robot_major);
        batch.invalidate_computed_state();
    }

    template <class T>
    void center_of_mass_jacobian_vjp(const DeviceModel<T>& model, Batch<T>& batch,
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
        batch.ensure_world_transform_storage();
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_jacobian_vjp_kernel<T, true>
                                  : center_of_mass_jacobian_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel, batch.automatic_center_of_mass_jacobian_vjp_threads_,
            stream, "center of mass Jacobian VJP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), jacobian_bar, q_bar, robot_major);
        batch.invalidate_computed_state();
    }

    template void center_of_mass_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    template void center_of_mass_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    template void center_of_mass_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    template void center_of_mass_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

    template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
