#include <articulus/algorithm/cuda/detail/aba_factors.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kept_factors_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            return SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) };
        }

        // BlockScratch: the per-body scratch other than the kept factors in shared
        // memory, as in aba_kernel / aba_vjp_kernel (detail/block_scratch.hpp).
        template <class T, bool HasMimic, bool PrecomputedInertia, bool BlockScratch,
            bool HasMultiDof = true>
        __global__ void aba_keep_factors_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            detail::AbaFactorLayout<T> layout, T* kept, const T* q, const T* v, const T* tau,
            const T* external_forces, T* a)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::ScratchArrays<T> scratch { };
            if constexpr (BlockScratch) {
                scratch = detail::BlockScratch<T> { false, false, true, false }.carve(
                    workspace, block_scratch, model);
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::KeptFactorsContext<T, HasMimic, PrecomputedInertia, BlockScratch, HasMultiDof>
                context { { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a } };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            context.layout = layout;
            context.kept = kept;
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_clustered(
                    context, root_acceleration(model, env));
            } else {
                articulus::detail::algorithm_core::aba(context, root_acceleration(model, env));
            }
            T* kept_a = layout.a(kept) + static_cast<std::size_t>(env) * model.nv;
            const T* robot_a = a + static_cast<std::size_t>(env) * model.nv;
            for (int coordinate = 0; coordinate < model.nv; ++coordinate) {
                kept_a[coordinate] = robot_a[coordinate];
            }
        }

        template <class T, bool HasMimic, bool PrecomputedInertia, bool BlockScratch,
            bool HasMultiDof = true>
        __global__ void aba_vjp_from_factors_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, const T* kept,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces,
            T* tau_bar, T* q_bar, T* v_bar, T* discard)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::ScratchArrays<T> scratch { };
            if constexpr (BlockScratch) {
                scratch = detail::BlockScratch<T> { true, true, true, true }.carve(
                    workspace, block_scratch, model);
            }
            // Only the factor accessors' setters write through it, and the backward calls
            // none.
            T* factors = const_cast<T*>(kept);
            const T* a = layout.a(factors);
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::KeptFactorsContext<T, HasMimic, PrecomputedInertia, BlockScratch, HasMultiDof>
                context { { model, workspace, v, a, env, external_forces, nullptr, tau, nullptr } };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            context.layout = layout;
            context.kept = factors;
            detail::attach_contacts(context);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            // A robot the forward poisoned (a NaN a) stays poisoned.
            bool failed = false;
            for (int coordinate = 0; coordinate < model.nv; ++coordinate) {
                const T value = a[static_cast<std::size_t>(env) * model.nv + coordinate];
                failed = failed || !(value == value);
            }
#endif
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::contact_wrenches_hook(context);
            articulus::detail::algorithm_core::forward_accelerations(
                context, root_acceleration(model, env));

            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            // See aba_vjp_kernel: read and updated, so it must not alias a real output.
            context.a_bar_output = discard;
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
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (failed) {
                context.poison(tau_bar);
                context.poison(q_bar);
                context.poison(v_bar);
            }
#endif
        }

    } // namespace

    namespace detail
    {

        template <class T> AbaFactorLayout<T> aba_factor_layout(Batch<T>& batch)
        {
            const ModelView<T>& model = batch.model_view();
            const MimicLayout<T>& clusters = batch.workspace_view().mimic_layout;
            const bool mimic = model.nmimic > 0;
            return { batch.batch_size(), model.njoints, mimic ? clusters.k : 0,
                mimic ? clusters.k2 : 0, model.nv };
        }

        template <class T>
        void aba_keep_factors(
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
            if (mimic) {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
            if (!mimic && batch.launch_config().block_scratch) {
                const auto scratch_kernel = multi_dof
                    ? (shared ? aba_keep_factors_kernel<T, false, true, true, true>
                              : aba_keep_factors_kernel<T, false, false, true, true>)
                    : (shared ? aba_keep_factors_kernel<T, false, true, true, false>
                              : aba_keep_factors_kernel<T, false, false, true, false>);
                const BlockScratch<T> layout { false, false, true, false };
                int& robots
                    = articulus::cuda::detail::BatchAccess::block_scratch_aba_factor_robots_(
                        batch)[0][shared ? 1 : 0];
                if (robots < 0) {
                    robots = block_scratch_robots(
                        scratch_kernel, batch.batch_size(), layout, batch.model_view());
                }
                if (robots > 0) {
                    launch_block_scratch_kernel(batch.batch_size(), robots, layout,
                        batch.model_view(), scratch_kernel, stream, "kept-factor ABA kernel launch",
                        batch.model_view(), batch.workspace_view(), aba_factor_layout(batch), kept,
                        batch.q_data(), batch.v_data(), batch.tau_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.a_data());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                    return;
                }
            }
            const auto kernel = mimic
                ? aba_keep_factors_kernel<T, true, false, false, true>
                : (multi_dof ? (shared ? aba_keep_factors_kernel<T, false, true, false, true>
                                       : aba_keep_factors_kernel<T, false, false, false, true>)
                             : (shared ? aba_keep_factors_kernel<T, false, true, false, false>
                                       : aba_keep_factors_kernel<T, false, false, false, false>));
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_aba_factor_threads_(
                    batch)[0][!mimic && shared ? 1 : 0],
                stream, "kept-factor ABA kernel launch", batch.model_view(), batch.workspace_view(),
                aba_factor_layout(batch), kept, batch.q_data(), batch.v_data(), batch.tau_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                batch.a_data());
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
            articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
        }

        template <class T>
        void aba_vjp_from_factors(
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
            articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
            articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }
            const std::size_t n
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
            T* q_bar = batch.aba_vjp_q_bar_device();
            T* v_bar = batch.aba_vjp_v_bar_device();
            check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp v_bar");
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
            if (!mimic && batch.launch_config().block_scratch) {
                const auto scratch_kernel = multi_dof
                    ? (shared ? aba_vjp_from_factors_kernel<T, false, true, true, true>
                              : aba_vjp_from_factors_kernel<T, false, false, true, true>)
                    : (shared ? aba_vjp_from_factors_kernel<T, false, true, true, false>
                              : aba_vjp_from_factors_kernel<T, false, false, true, false>);
                const BlockScratch<T> layout { true, true, true, true };
                int& robots
                    = articulus::cuda::detail::BatchAccess::block_scratch_aba_factor_robots_(
                        batch)[1][shared ? 1 : 0];
                if (robots < 0) {
                    robots = block_scratch_robots(
                        scratch_kernel, batch.batch_size(), layout, batch.model_view());
                }
                if (robots > 0) {
                    launch_block_scratch_kernel(batch.batch_size(), robots, layout,
                        batch.model_view(), scratch_kernel, stream,
                        "kept-factor ABA-VJP kernel launch", batch.model_view(),
                        batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                        batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
            }
            const auto kernel = mimic
                ? aba_vjp_from_factors_kernel<T, true, false, false, true>
                : (multi_dof
                          ? (shared ? aba_vjp_from_factors_kernel<T, false, true, false, true>
                                    : aba_vjp_from_factors_kernel<T, false, false, false, true>)
                          : (shared ? aba_vjp_from_factors_kernel<T, false, true, false, false>
                                    : aba_vjp_from_factors_kernel<T, false, false, false, false>));
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_aba_factor_threads_(
                    batch)[1][!mimic && shared ? 1 : 0],
                stream, "kept-factor ABA-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        }

        template AbaFactorLayout<float> aba_factor_layout<float>(Batch<float>&);
        template AbaFactorLayout<double> aba_factor_layout<double>(Batch<double>&);
        template void aba_keep_factors<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void aba_keep_factors<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void aba_vjp_from_factors<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void aba_vjp_from_factors<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

    } // namespace detail

} // namespace articulus::cuda
