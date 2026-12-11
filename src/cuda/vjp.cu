#include <articulus/algorithm/cuda/aba_vjp.hpp>
#include <articulus/algorithm/cuda/rnea_vjp.hpp>

#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            const Vec3<T> gravity = model.gravity_of(env);
            return SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } };
        }

        // rnea_vjp(): rnea() itself followed by one reverse pass over it (see
        // detail/core/rnea_vjp.hpp). Mimic gets a separate kernel so the plain kernel
        // keeps its register budget (mirrors rnea_jvp_kernel/rnea_jvp_mimic_kernel).
        template <class T>
        __global__ void rnea_vjp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau,
            T* q_bar, T* v_bar, T* a_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(context);
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::rnea_vjp(context, root_acceleration(model, env));
        }

        template <class T>
        __global__ void rnea_vjp_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau,
            T* q_bar, T* v_bar, T* a_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, v, a, env, external_forces,
                tau };
            detail::attach_contacts(context);
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::rnea_vjp(context, root_acceleration(model, env));
        }

        // aba_vjp(): a matrix-free M(q)^-1 . a_bar solve reusing aba()'s own cached
        // U/D-factor, then a rnea_vjp-style reverse pass seeded with that solve's
        // result (see detail/core/aba_vjp.hpp) -- all in the same kernel invocation as
        // the primal aba() pass. Same failure handling as aba_jvp_kernel: this thread's
        // own backward_aba() result is captured directly and used to re-poison the VJP
        // outputs below, rather than relying on propagation through already-NaN data.
        // BlockScratch: the per-body scratch in shared memory
        // (detail/block_scratch.hpp).
        template <class T, bool BlockScratch, bool HasMultiDof = true>
        __global__ void aba_vjp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces, T* a,
            T* tau_bar, T* q_bar, T* v_bar, T* discard)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::ScratchArrays<T> scratch { };
            if constexpr (BlockScratch) {
                scratch
                    = detail::BlockScratch<T> { true, true }.carve(workspace, block_scratch, model);
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, false, BlockScratch, HasMultiDof>
                context { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::initialize_aba(context);
            const bool ok = articulus::detail::algorithm_core::backward_aba(context);
            if (!ok) {
                context.handle_aba_failure(0);
            } else {
                articulus::detail::algorithm_core::forward_aba(
                    context, root_acceleration(model, env));
            }
            context.finish_aba();

            context.a_input = a;
            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            // discard: rnea_vjp_reverse()'s own a_bar output has no meaning for
            // aba_vjp (ABA has no acceleration input of its own); must be a real,
            // not-aliased buffer, since accumulate_a_bar() does a read-modify-write
            // that would otherwise corrupt whatever real output shares its buffer.
            context.a_bar_output = discard;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::aba_vjp_reverse(context);
            if (!ok) {
                context.poison(tau_bar);
                context.poison(q_bar);
                context.poison(v_bar);
            }
        }

        template <class T>
        __global__ void aba_vjp_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces, T* a,
            T* tau_bar, T* q_bar, T* v_bar, T* discard)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::initialize_aba(context);
            articulus::detail::algorithm_core::initialize_mimic_clusters(context);
            const bool ok
                = articulus::detail::algorithm_core::backward_aba_clustered<true>(context);
            if (!ok) {
                context.handle_aba_failure(0);
            } else {
                articulus::detail::algorithm_core::forward_aba_clustered(
                    context, root_acceleration(model, env));
            }
            context.finish_aba();

            context.a_input = a;
            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = discard;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
            if (!ok) {
                context.poison(tau_bar);
                context.poison(q_bar);
                context.poison(v_bar);
            }
        }

        template <class T, bool HasMimic>
        __global__ void rnea_vjp_param_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau,
            T* q_bar, T* v_bar, T* a_bar, ParameterCotangents<T> param_cotangents)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(context);
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            context.param_cotangents = &param_cotangents;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::rnea_vjp(context, root_acceleration(model, env));
        }

        template <class T, bool HasMimic, bool HasMultiDof = true>
        __global__ void aba_vjp_param_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces, T* a,
            T* tau_bar, T* q_bar, T* v_bar, T* discard, ParameterCotangents<T> param_cotangents)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic, false, false, false, false, HasMultiDof> context {
                model, workspace, v, nullptr, env, external_forces, nullptr, tau, a
            };
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::initialize_aba(context);
            bool ok = false;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                ok = articulus::detail::algorithm_core::backward_aba_clustered<true>(context);
                if (!ok) {
                    context.handle_aba_failure(0);
                } else {
                    articulus::detail::algorithm_core::forward_aba_clustered(
                        context, root_acceleration(model, env));
                }
            } else {
                ok = articulus::detail::algorithm_core::backward_aba(context);
                if (!ok) {
                    context.handle_aba_failure(0);
                } else {
                    articulus::detail::algorithm_core::forward_aba(
                        context, root_acceleration(model, env));
                }
            }
            context.finish_aba();

            context.a_input = a;
            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = discard;
            context.param_cotangents = &param_cotangents;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
            } else {
                articulus::detail::algorithm_core::aba_vjp_reverse(context);
            }
            if (!ok) {
                context.poison(tau_bar);
                context.poison(q_bar);
                context.poison(v_bar);
                context.fill_parameter_cotangents_for_env(std::numeric_limits<T>::quiet_NaN());
            }
        }

    } // namespace

    template <class T>
    void rnea_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        T* a_bar = batch.rnea_vjp_a_bar_device();
        detail::check(
            cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp q_bar");
        detail::check(
            cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp v_bar");
        detail::check(
            cudaMemsetAsync(a_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp a_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? rnea_vjp_mimic_kernel<T> : rnea_vjp_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_rnea_vjp_threads_(batch), stream,
            "RNEA-VJP kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.a_data(), batch.vjp_tau_bar_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.tau_data(),
            q_bar, v_bar, a_bar);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void rnea_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        detail::validate_cuda_parameter_cotangents(batch.model_view(), param_cotangents);
#endif
        if (param_cotangents.empty()) {
            rnea_vjp(model, batch, stream);
            return;
        }
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        const auto mv = batch.model_view();
        const std::size_t n = static_cast<std::size_t>(mv.nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        T* a_bar = batch.rnea_vjp_a_bar_device();
        detail::check(
            cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp q_bar");
        detail::check(
            cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp v_bar");
        detail::check(
            cudaMemsetAsync(a_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync rnea_vjp a_bar");
        detail::zero_cuda_parameter_cotangents(
            param_cotangents, batch.batch_size(), mv.njoints, mv.nv, stream);
        const bool mimic = mv.nmimic > 0;
        const auto kernel
            = mimic ? rnea_vjp_param_kernel<T, true> : rnea_vjp_param_kernel<T, false>;
        const int block = batch.launch_config().threads_per_block == LaunchConfig::automatic
            ? 128
            : batch.launch_config().threads_per_block;
        detail::launch_kernel(batch.batch_size(), block, kernel, stream,
            "RNEA-VJP parameter kernel launch", mv, batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.a_data(), batch.vjp_tau_bar_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.tau_data(),
            q_bar, v_bar, a_bar, param_cotangents);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void aba_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        }
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.aba_vjp_q_bar_device();
        T* v_bar = batch.aba_vjp_v_bar_device();
        detail::check(
            cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync aba_vjp q_bar");
        detail::check(
            cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync aba_vjp v_bar");
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        if (!mimic && batch.launch_config().block_scratch) {
            const auto scratch_kernel
                = multi_dof ? aba_vjp_kernel<T, true, true> : aba_vjp_kernel<T, true, false>;
            const detail::BlockScratch<T> layout { true, true };
            if (articulus::cuda::detail::BatchAccess::block_scratch_aba_vjp_robots_(batch) < 0) {
                articulus::cuda::detail::BatchAccess::block_scratch_aba_vjp_robots_(batch)
                    = detail::block_scratch_robots(
                        scratch_kernel, batch.batch_size(), layout, batch.model_view());
            }
            if (articulus::cuda::detail::BatchAccess::block_scratch_aba_vjp_robots_(batch) > 0) {
                detail::launch_block_scratch_kernel(batch.batch_size(),
                    articulus::cuda::detail::BatchAccess::block_scratch_aba_vjp_robots_(batch),
                    layout, batch.model_view(), scratch_kernel, stream, "ABA-VJP kernel launch",
                    batch.model_view(), batch.workspace_view(), batch.q_data(), batch.v_data(),
                    batch.tau_data(), batch.vjp_a_bar_data(),
                    articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                    batch.a_data(), batch.aba_vjp_tau_bar_device(), q_bar, v_bar,
                    batch.vjp_discard_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                return;
            }
        }
        const auto kernel = mimic
            ? aba_vjp_mimic_kernel<T>
            : (multi_dof ? aba_vjp_kernel<T, false, true> : aba_vjp_kernel<T, false, false>);
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_aba_vjp_threads_(batch), stream,
            "ABA-VJP kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data(),
            batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
    }

    template <class T>
    void aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        detail::validate_cuda_parameter_cotangents(batch.model_view(), param_cotangents);
#endif
        if (param_cotangents.empty()) {
            aba_vjp(model, batch, stream);
            return;
        }
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
        const auto mv = batch.model_view();
        const bool mimic = mv.nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        }
        const std::size_t n = static_cast<std::size_t>(mv.nv) * batch.batch_size();
        T* q_bar = batch.aba_vjp_q_bar_device();
        T* v_bar = batch.aba_vjp_v_bar_device();
        detail::check(
            cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync aba_vjp q_bar");
        detail::check(
            cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync aba_vjp v_bar");
        detail::zero_cuda_parameter_cotangents(
            param_cotangents, batch.batch_size(), mv.njoints, mv.nv, stream);
        const bool multi_dof = mv.multi_dof_d_factor_size > 0;
        const auto kernel = mimic ? aba_vjp_param_kernel<T, true, true>
                                  : (multi_dof ? aba_vjp_param_kernel<T, false, true>
                                               : aba_vjp_param_kernel<T, false, false>);
        const int block = batch.launch_config().threads_per_block == LaunchConfig::automatic
            ? 128
            : batch.launch_config().threads_per_block;
        detail::launch_kernel(batch.batch_size(), block, kernel, stream,
            "ABA-VJP parameter kernel launch", mv, batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data(),
            batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device(),
            param_cotangents);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
    }

    template void rnea_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void rnea_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, ParameterCotangents<float>, cudaStream_t);
    template void rnea_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, ParameterCotangents<double>, cudaStream_t);
    template void aba_vjp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba_vjp<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, ParameterCotangents<float>, cudaStream_t);
    template void aba_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, ParameterCotangents<double>, cudaStream_t);

} // namespace articulus::cuda
