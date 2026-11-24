#include <articulus/algorithm/cuda/detail/rnea_state.hpp>

#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace
    {

        static_assert(sizeof(SpatialTransform<float>) == 12 * sizeof(float));
        static_assert(sizeof(SpatialTransform<double>) == 12 * sizeof(double));

        // The per-body state of `context` in `kept` instead of the workspace (same layout).
        template <class Context, class T>
        __device__ void use_kept_state(
            Context& context, const detail::RneaStateLayout<T>& layout, T* kept)
        {
            context.scratch.Xup = layout.Xup(kept);
            context.scratch.v = layout.v(kept);
            context.scratch.a = layout.a(kept);
            context.scratch.f = layout.f(kept);
        }

        template <class T, bool HasMimic>
        __global__ void rnea_keep_state_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            detail::RneaStateLayout<T> layout, T* kept, const T* q, const T* v, const T* a,
            const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = layout.Xup(kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env,
                external_forces, tau };
            use_kept_state(context, layout, kept);
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::rnea(
                context, SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) });
        }

        template <class T, bool HasMimic>
        __global__ void rnea_vjp_from_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, const T* kept,
            const T* v, const T* a, const T* tau_bar, const T* external_forces, T* q_bar, T* v_bar,
            T* a_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env,
                external_forces, nullptr };
            // The reverse pass only reads the state.
            use_kept_state(context, layout, const_cast<T*>(kept));
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::contact_wrenches_hook(context);
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::rnea_vjp_reverse(context);
        }

    } // namespace

    namespace detail
    {

        template <class T>
        void rnea_keep_state(
            const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel
                = mimic ? rnea_keep_state_kernel<T, true> : rnea_keep_state_kernel<T, false>;
            launch_kernel(batch, kernel, batch.automatic_rnea_state_threads_[0], stream,
                "kept-state rnea kernel launch", batch.model_view(), batch.workspace_view(),
                rnea_state_layout(batch), kept, batch.q_data(), batch.v_data(), batch.a_data(),
                batch.external_forces_device(), batch.tau_data());
            batch.invalidate_computed_state();
        }

        template <class T>
        void rnea_vjp_from_state(
            const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            batch.ensure_vjp_scratch_storage();
            const std::size_t n
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
            T* q_bar = batch.rnea_vjp_q_bar_device();
            T* v_bar = batch.rnea_vjp_v_bar_device();
            T* a_bar = batch.rnea_vjp_a_bar_device();
            check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp v_bar");
            check(cudaMemsetAsync(a_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp a_bar");
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? rnea_vjp_from_state_kernel<T, true>
                                      : rnea_vjp_from_state_kernel<T, false>;
            launch_kernel(batch, kernel, batch.automatic_rnea_state_threads_[1], stream,
                "kept-state rnea-VJP kernel launch", batch.model_view(), batch.workspace_view(),
                rnea_state_layout(batch), kept, batch.v_data(), batch.a_data(),
                batch.vjp_tau_bar_data(), batch.external_forces_device(), q_bar, v_bar, a_bar);
            batch.invalidate_computed_state();
        }

        template void rnea_keep_state<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void rnea_keep_state<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void rnea_vjp_from_state<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void rnea_vjp_from_state<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

    } // namespace detail

} // namespace articulus::cuda
