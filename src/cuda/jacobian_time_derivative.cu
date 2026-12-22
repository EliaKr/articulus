#include <articulus/algorithm/cuda/jacobian_time_derivative.hpp>

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>

#include "detail/exec_policy.hpp"
#include "detail/jacobian_time_derivative_context.hpp"
#include "detail/launch.hpp"
#include "detail/motion_state.hpp"

namespace articulus::cuda
{
    namespace
    {

        // HasMimic selects whether mimic-joint resolution is compiled in, same as the
        // other kernel families; here it is a template parameter (rather than a second
        // named kernel) because it must also propagate into prepare_motion_state and
        // JacobianDerivativeContext.
        template <class T, bool HasMimic>
        __global__ void target_jacobian_derivative_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, int target_body,
            int target_frame, ReferenceFrame reference, bool poses, bool velocities, bool cached,
            bool cached_rates, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false);
            detail::JacobianDerivativeContext<T, HasMimic> context { model, workspace, q, env,
                cached && !poses, cached_rates && !poses && !velocities };
            articulus::detail::algorithm_core::compute_target_jacobian_derivative(
                context, target_body, target_frame, output, reference);
        }

        template <class T, bool HasMimic, bool IsFrame>
        __global__ void targets_jacobian_derivative_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const int* targets,
            int target_count, ReferenceFrame reference, bool poses, bool velocities, bool cached,
            bool cached_rates, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false);
            const bool have_jacobians = cached && !poses;
            const bool have_rates = cached_rates && !poses && !velocities;
            detail::JacobianDerivativeContext<T, HasMimic> context { model, workspace, q, env,
                have_jacobians, have_rates };
            if (target_count > 1 && !have_rates) {
                if (!have_jacobians) {
                    articulus::detail::algorithm_core::compute_joint_jacobians(context);
                    context.cached_jacobians = true;
                }
                articulus::detail::algorithm_core::compute_joint_jacobian_rates(context);
                context.cached_rates = true;
            }
            context.column_stride = target_count * model.nv;
            if constexpr (IsFrame) {
                articulus::detail::algorithm_core::compute_frames_jacobian_derivative(
                    context, targets, target_count, output, reference);
            } else {
                articulus::detail::algorithm_core::compute_bodies_jacobian_derivative(
                    context, targets, target_count, output, reference);
            }
        }

        template <class T, bool HasMimic>
        __global__ void target_velocity_derivatives_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, int target_body,
            int target_frame, ReferenceFrame reference, bool poses, bool velocities, bool cached,
            T* dv_dq, T* dv_dv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false);
            detail::JacobianDerivativeContext<T, HasMimic> context { model, workspace, q, env,
                cached && !poses, false };
            articulus::detail::algorithm_core::compute_target_velocity_derivatives(
                context, target_body, target_frame, dv_dq, dv_dv, reference);
        }

        template <class T, bool HasMimic>
        __global__ void joint_jacobian_rates_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, bool poses, bool velocities,
            bool cached)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, HasMimic>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false);
            detail::JacobianDerivativeContext<T, HasMimic> context { model, workspace, q, env,
                false, false };
            if (!cached || poses) {
                articulus::detail::algorithm_core::compute_joint_jacobians(context);
            }
            articulus::detail::algorithm_core::compute_joint_jacobian_rates(context);
        }

        template <class T, class Exec>
        __global__ void joint_jacobian_rates_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, bool poses, bool velocities,
            bool cached)
        {
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, false>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false, exec);
            detail::JacobianDerivativeContext<T, false> context { model, workspace, q, env, false,
                false };
            if (!cached || poses) {
                articulus::detail::algorithm_core::compute_joint_jacobians(context, exec);
            }
            articulus::detail::algorithm_core::compute_joint_jacobian_rates(context, exec);
        }

    } // namespace

    template <class T>
    void target_jacobian_derivative_launch(const DeviceModel<T>& model, Batch<T>& batch,
        int target_body, int target_frame, ReferenceFrame reference, cudaStream_t stream)
    {
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_derivative_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_rate_storage(batch);
        const bool poses = !batch.has_body_poses();
        const bool velocities
            = poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch);
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_jacobian_derivative_kernel<T, true>
                                  : target_jacobian_derivative_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_jacobian_time_derivative_threads_(
                batch),
            stream, "Jacobian time derivative kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), target_body, target_frame,
            reference, poses, velocities, batch.has_jacobians(), batch.has_jacobian_rates(),
            articulus::cuda::detail::BatchAccess::jacobian_derivative_(batch).get());
        if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        }
        articulus::cuda::detail::BatchAccess::jacobian_derivative_valid_(batch) = true;
    }

    template <class T>
    void compute_jacobians_time_derivative(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || batch.has_jacobian_rates()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_rate_storage(batch);
        const bool poses = !batch.has_body_poses();
        const bool velocities
            = poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch);
        const bool mimic = model.view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                joint_jacobian_rates_multi_regime_kernel<T, detail::WarpExec>,
                joint_jacobian_rates_multi_regime_kernel<T, detail::BlockExec>,
                joint_jacobian_rates_kernel<T, false>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    joint_jacobian_rates_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "compute_jacobians_time_derivative warp kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
                    batch.has_jacobians());
                if (velocities) {
                    articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
                }
                articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
                articulus::cuda::detail::BatchAccess::jacobian_rates_valid_(batch) = true;
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, joint_jacobian_rates_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "compute_jacobians_time_derivative block kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
                    batch.has_jacobians());
                if (velocities) {
                    articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
                }
                articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
                articulus::cuda::detail::BatchAccess::jacobian_rates_valid_(batch) = true;
                return;
            }
        }
        const auto kernel
            = mimic ? joint_jacobian_rates_kernel<T, true> : joint_jacobian_rates_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_joint_jacobian_rates_threads_(batch),
            stream, "compute_jacobians_time_derivative kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
            batch.has_jacobians());
        if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        }
        articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
        articulus::cuda::detail::BatchAccess::jacobian_rates_valid_(batch) = true;
    }

    template <class T>
    void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch, int body,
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
        target_jacobian_derivative_launch(model, batch, body, -1, reference, stream);
    }

    template <class T>
    void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch, int frame,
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
        target_jacobian_derivative_launch(model, batch, -1, frame, reference, stream);
    }

    template <class T, bool IsFrame>
    void targets_jacobian_derivative_launch(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& targets, T* output, ReferenceFrame reference, cudaStream_t stream)
    {
        if (batch.batch_size() == 0 || targets.empty()) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_rate_storage(batch);
        const int* list = IsFrame ? batch.frame_list_device(targets, stream)
                                  : batch.body_list_device(targets, stream);
        const int count = static_cast<int>(targets.size());
        const bool poses = !batch.has_body_poses();
        const bool velocities
            = poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch);
        const bool had_jacobians = batch.has_jacobians() && !poses;
        const bool had_rates = batch.has_jacobian_rates() && !poses && !velocities;
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? targets_jacobian_derivative_kernel<T, true, IsFrame>
                                  : targets_jacobian_derivative_kernel<T, false, IsFrame>;
        int& automatic_threads = IsFrame
            ? articulus::cuda::detail::BatchAccess::
                  automatic_frame_jacobians_time_derivative_threads_(batch)
            : articulus::cuda::detail::BatchAccess::
                  automatic_body_jacobians_time_derivative_threads_(batch);
        detail::launch_kernel(batch, kernel, automatic_threads, stream,
            "multi-target Jacobian time derivative kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), list, count, reference, poses,
            velocities, had_jacobians, had_rates, output);
        if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        }
        if (count > 1 && !had_rates) {
            articulus::cuda::detail::BatchAccess::mark_jacobians(batch);
            articulus::cuda::detail::BatchAccess::jacobian_rates_valid_(batch) = true;
        }
    }

    template <class T>
    void body_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& bodies, T* output, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        for (const int body : bodies) {
            if (body < 0 || body >= model.view().njoints) {
                throw std::out_of_range("Articulus body Jacobian index is out of range");
            }
        }
#endif
        targets_jacobian_derivative_launch<T, false>(
            model, batch, bodies, output, reference, stream);
    }

    template <class T>
    void frame_jacobian_time_derivative(const DeviceModel<T>& model, Batch<T>& batch,
        const std::vector<int>& frames, T* output, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        for (const int frame : frames) {
            if (frame < 0 || frame >= model.view().nframes) {
                throw std::out_of_range("Articulus frame Jacobian index is out of range");
            }
        }
#endif
        targets_jacobian_derivative_launch<T, true>(
            model, batch, frames, output, reference, stream);
    }

    template <class T>
    void target_velocity_derivatives_launch(const DeviceModel<T>& model, Batch<T>& batch,
        int target_body, int target_frame, T* dv_dq, T* dv_dv, ReferenceFrame reference,
        cudaStream_t stream)
    {
        if (dv_dq == nullptr && dv_dv == nullptr) {
            return;
        }
        const bool poses = !batch.has_body_poses();
        const bool velocities
            = poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch);
        const bool mimic = model.view().nmimic > 0;
        const auto kernel = mimic ? target_velocity_derivatives_kernel<T, true>
                                  : target_velocity_derivatives_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_velocity_derivatives_threads_(batch),
            stream, "velocity derivatives kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), target_body, target_frame,
            reference, poses, velocities, batch.has_jacobians(), dv_dq, dv_dv);
        if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        }
    }

    template <class T>
    void body_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int body, T* dv_dq,
        T* dv_dv, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        if (body < 0 || body >= model.view().njoints) {
            throw std::out_of_range("Articulus body index is out of range");
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        target_velocity_derivatives_launch(model, batch, body, -1, dv_dq, dv_dv, reference, stream);
    }

    template <class T>
    void frame_velocity_derivatives(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        T* dv_dq, T* dv_dv, ReferenceFrame reference, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        batch.validate_model(model);
        if (frame < 0 || frame >= model.view().nframes) {
            throw std::out_of_range("Articulus frame index is out of range");
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        target_velocity_derivatives_launch(
            model, batch, -1, frame, dv_dq, dv_dv, reference, stream);
    }

    template void compute_jacobians_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void compute_jacobians_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void body_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void body_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_time_derivative<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_time_derivative<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void body_jacobian_time_derivative<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, ReferenceFrame, cudaStream_t);
    template void body_jacobian_time_derivative<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_time_derivative<float>(const DeviceModel<float>&, Batch<float>&,
        const std::vector<int>&, float*, ReferenceFrame, cudaStream_t);
    template void frame_jacobian_time_derivative<double>(const DeviceModel<double>&, Batch<double>&,
        const std::vector<int>&, double*, ReferenceFrame, cudaStream_t);
    template void body_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&, int,
        float*, float*, ReferenceFrame, cudaStream_t);
    template void body_velocity_derivatives<double>(const DeviceModel<double>&, Batch<double>&, int,
        double*, double*, ReferenceFrame, cudaStream_t);
    template void frame_velocity_derivatives<float>(const DeviceModel<float>&, Batch<float>&, int,
        float*, float*, ReferenceFrame, cudaStream_t);
    template void frame_velocity_derivatives<double>(const DeviceModel<double>&, Batch<double>&,
        int, double*, double*, ReferenceFrame, cudaStream_t);

} // namespace articulus::cuda
