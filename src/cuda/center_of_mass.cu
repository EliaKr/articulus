#include <articulus/algorithm/cuda/center_of_mass.hpp>

#include <articulus/algorithm/detail/core/center_of_mass.hpp>

#include "detail/center_of_mass_context.hpp"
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

    } // namespace

    template <class T>
    void center_of_mass(
        const DeviceModel<T>& model, Batch<T>& batch, int level, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (level < 0 || level > 2) {
            throw std::invalid_argument("Articulus CUDA center-of-mass level must be 0, 1 or 2");
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        const bool poses = !batch.has_body_poses();
        const bool velocities = level >= 1 && (poses || !batch.body_velocities_valid_);
        const bool accelerations = level >= 2 && (poses || !batch.body_accelerations_valid_);
        const bool mimic = model.view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_kernel<T, true> : center_of_mass_kernel<T, false>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_center_of_mass_threads_ == 0) {
                batch.automatic_center_of_mass_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_center_of_mass_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), level, poses, velocities, accelerations,
            batch.com_, batch.com_velocity_, batch.com_acceleration_);
        detail::check(cudaGetLastError(), "center_of_mass kernel launch");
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
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        batch.ensure_jacobian_storage();
        const bool poses = !batch.has_body_poses();
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_center_of_mass_threads_ == 0) {
                batch.automatic_center_of_mass_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_center_of_mass_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), poses, false, batch.has_jacobians(), false, false,
            batch.com_jacobian_);
        detail::check(cudaGetLastError(), "center_of_mass_jacobian kernel launch");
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
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_center_of_mass_storage();
        batch.ensure_jacobian_storage();
        const bool poses = !batch.has_body_poses();
        const bool velocities = poses || !batch.body_velocities_valid_;
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_center_of_mass_threads_ == 0) {
                batch.automatic_center_of_mass_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_center_of_mass_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), poses, velocities, batch.has_jacobians(),
            batch.has_jacobian_rates(), true, batch.com_jacobian_derivative_);
        detail::check(cudaGetLastError(), "center_of_mass_jacobian_time_derivative kernel launch");
        if (velocities) {
            batch.mark_body_velocities();
        }
        batch.com_jacobian_derivative_valid_ = true;
    }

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
} // namespace articulus::cuda
