#include <articulus/algorithm/cuda/detail/aba_factors.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kept_factors_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __host__ __device__ std::size_t aba_keep_factors_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v, a, c
                + detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>)) // articulated_inertia
                + detail::align16(nb * sizeof(SpatialForce<T>)) // articulated_bias
                + detail::align16(nvs * sizeof(T)); // articulated_u
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_aba_keep_factors_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>));
            s.articulated_bias = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            (void)nvs;
            return s;
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void aba_keep_factors_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, T* kept, const T* q,
            const T* v, const T* tau, const T* external_forces, T* a)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes
                = aba_keep_factors_shared_bytes_per_robot<T>(model.njoints, model.nv);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_aba_keep_factors_shared<T>(workspace, robot_smem, model.njoints, model.nv);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::KeptFactorsContext<T, false, false, true, HasMultiDof> context {
                { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a }
            };
            context.scratch = shared_scratch;
            context.layout = layout;
            context.kept = kept;
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context, exec);
            articulus::detail::algorithm_core::initialize_aba(context, exec);
            const bool ok = articulus::detail::algorithm_core::backward_aba(context, exec);
            if (!ok) {
                if (exec.is_leader()) {
                    context.handle_aba_failure(0);
                }
                exec.sync();
            } else {
                articulus::detail::algorithm_core::forward_aba(
                    context, detail::root_acceleration(model, env), exec);
                if (exec.is_leader()) {
                    context.finish_aba();
                }
                exec.sync();
            }

            T* kept_a = layout.a(kept) + static_cast<std::size_t>(env) * model.nv;
            const T* robot_a = a + static_cast<std::size_t>(env) * model.nv;
            exec.par_for(model.nv, [&](int coordinate) { kept_a[coordinate] = robot_a[coordinate]; });
        }

        template <class T>
        __host__ __device__ std::size_t aba_vjp_factors_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 5 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v, a, c, jvp_a, vjp_f_cot
                + 4 * detail::align16(nb * sizeof(SpatialForce<T>)) // f, jvp_f, vjp_v_cot, vjp_a_cot
                + detail::align16(nvs * sizeof(T)); // articulated_u
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_aba_vjp_factors_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_force_cotangent = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.vjp_velocity_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_acceleration_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            (void)nvs;
            return s;
        }

        template <class T, class Exec, bool HasMultiDof = true>
        __global__ void aba_vjp_from_factors_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, const T* kept,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces,
            T* tau_bar, T* q_bar, T* v_bar, T* discard)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes
                = aba_vjp_factors_shared_bytes_per_robot<T>(model.njoints, model.nv);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_aba_vjp_factors_shared<T>(workspace, robot_smem, model.njoints, model.nv);

            const std::size_t base = static_cast<std::size_t>(env) * model.nv;
            exec.par_for(model.nv, [&](int i) {
                q_bar[base + i] = T(0);
                v_bar[base + i] = T(0);
            });

            T* factors = const_cast<T*>(kept);
            const T* a = layout.a(factors);
            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::KeptFactorsContext<T, false, false, true, HasMultiDof> context {
                { model, workspace, v, a, env, external_forces, nullptr, tau, nullptr }
            };
            context.scratch = shared_scratch;
            context.layout = layout;
            context.kept = factors;
            detail::attach_contacts(context);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            bool local_failed = false;
            exec.par_for(model.nv, [&](int coordinate) {
                const T value = a[base + coordinate];
                if (!(value == value)) {
                    local_failed = true;
                }
            });
            const bool failed = exec.any_true(local_failed);
            if (failed) {
                if (exec.is_leader()) {
                    context.poison(tau_bar);
                    context.poison(q_bar);
                    context.poison(v_bar);
                }
                return;
            }
#endif
            articulus::detail::algorithm_core::forward_velocities(context, exec);
            if (exec.is_leader()) {
                articulus::detail::algorithm_core::contact_wrenches_hook(context);
            }
            exec.sync();
            articulus::detail::algorithm_core::forward_accelerations(
                context, detail::root_acceleration(model, env), exec);

            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = discard;
            exec.par_for(model.njoints, [&](int body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            });
            exec.sync();
            articulus::detail::algorithm_core::aba_vjp_reverse(context, exec);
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
                    context, detail::root_acceleration(model, env));
            } else {
                articulus::detail::algorithm_core::aba(
                    context, detail::root_acceleration(model, env));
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
                context, detail::root_acceleration(model, env));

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
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot
                    = aba_keep_factors_shared_bytes_per_robot<T>(mv.njoints, mv.nv);
                const auto tuning = regime_tuning(RegimeOp::aba_factors, std::is_same_v<T, double>,
                    mv.njoints, false, multi_dof);
                const auto warp_kernel = multi_dof
                    ? aba_keep_factors_multi_regime_kernel<T, WarpExec, true>
                    : aba_keep_factors_multi_regime_kernel<T, WarpExec, false>;
                const auto block_kernel = multi_dof
                    ? aba_keep_factors_multi_regime_kernel<T, BlockExec, true>
                    : aba_keep_factors_multi_regime_kernel<T, BlockExec, false>;
                const auto thread_kernel = multi_dof
                    ? (shared ? aba_keep_factors_kernel<T, false, true, true, true>
                              : aba_keep_factors_kernel<T, false, false, true, true>)
                    : (shared ? aba_keep_factors_kernel<T, false, true, true, false>
                              : aba_keep_factors_kernel<T, false, false, true, false>);
                const LaunchRegime regime = select_regime_adaptive(batch.launch_config(),
                    batch.batch_size(), mv.njoints, smem_per_robot, RegimeOp::aba_factors,
                    std::is_same_v<T, double>, warp_kernel, block_kernel, thread_kernel, false,
                    tuning.mult, tuning.block_threads);
                if (regime == LaunchRegime::WarpPerItem) {
                    launch_warp_per_item(batch.batch_size(), smem_per_robot, warp_kernel, stream,
                        "kept-factor ABA warp kernel launch", mv, batch.workspace_view(),
                        aba_factor_layout(batch), kept, batch.q_data(), batch.v_data(),
                        batch.tau_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.a_data());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    const auto kernel = multi_dof
                        ? aba_keep_factors_multi_regime_kernel<T, BlockExec, true>
                        : aba_keep_factors_multi_regime_kernel<T, BlockExec, false>;
                    launch_block_per_item(batch.batch_size(), effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                        kernel, stream, "kept-factor ABA block kernel launch", mv,
                        batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                        batch.v_data(), batch.tau_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.a_data());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
                    return;
                }
            }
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
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot
                    = aba_vjp_factors_shared_bytes_per_robot<T>(mv.njoints, mv.nv);
                const auto tuning = regime_tuning(RegimeOp::aba_factors, std::is_same_v<T, double>,
                    mv.njoints, false, multi_dof);
                const auto warp_kernel = multi_dof
                    ? aba_vjp_from_factors_multi_regime_kernel<T, WarpExec, true>
                    : aba_vjp_from_factors_multi_regime_kernel<T, WarpExec, false>;
                const auto block_kernel = multi_dof
                    ? aba_vjp_from_factors_multi_regime_kernel<T, BlockExec, true>
                    : aba_vjp_from_factors_multi_regime_kernel<T, BlockExec, false>;
                const auto thread_kernel = multi_dof
                    ? (shared ? aba_vjp_from_factors_kernel<T, false, true, true, true>
                              : aba_vjp_from_factors_kernel<T, false, false, true, true>)
                    : (shared ? aba_vjp_from_factors_kernel<T, false, true, true, false>
                              : aba_vjp_from_factors_kernel<T, false, false, true, false>);
                const LaunchRegime regime = select_regime_adaptive(batch.launch_config(),
                    batch.batch_size(), mv.njoints, smem_per_robot, RegimeOp::aba_factors,
                    std::is_same_v<T, double>, warp_kernel, block_kernel, thread_kernel, false,
                    tuning.mult, tuning.block_threads);
                if (regime == LaunchRegime::WarpPerItem) {
                    launch_warp_per_item(batch.batch_size(), smem_per_robot, warp_kernel, stream,
                        "kept-factor ABA-VJP warp kernel launch", mv, batch.workspace_view(),
                        aba_factor_layout(batch), kept, batch.q_data(), batch.v_data(),
                        batch.tau_data(), batch.vjp_a_bar_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    const auto kernel = multi_dof
                        ? aba_vjp_from_factors_multi_regime_kernel<T, BlockExec, true>
                        : aba_vjp_from_factors_multi_regime_kernel<T, BlockExec, false>;
                    launch_block_per_item(batch.batch_size(), effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                        kernel, stream, "kept-factor ABA-VJP block kernel launch", mv,
                        batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                        batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
            }
            check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp v_bar");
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
