#include <articulus/algorithm/cuda/detail/rnea_state.hpp>

#include <articulus/algorithm/detail/core/centroidal.hpp>
#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace
    {

        static_assert(sizeof(SpatialTransform<float>) == 12 * sizeof(float));
        static_assert(sizeof(SpatialTransform<double>) == 12 * sizeof(double));

        // The per-body state of `context` in `kept` instead of the workspace (same
        // layout).
        template <class Context, class T>
        __device__ void use_kept_state(
            Context& context, const detail::RneaStateLayout<T>& layout, T* kept)
        {
            context.scratch.Xup = layout.Xup(kept);
            context.scratch.v = layout.v(kept);
            context.scratch.a = layout.a(kept);
            context.scratch.f = layout.f(kept);
        }

        template <class T>
        __host__ __device__ std::size_t rnea_keep_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_rnea_keep_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void rnea_keep_state_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, T* kept,
            const T* q, const T* v, const T* a, const T* external_forces, T* tau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes = rnea_keep_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_keep_shared<T>(workspace, robot_smem, model.njoints);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, tau };
            context.scratch = shared_scratch;
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::rnea(
                context, detail::root_acceleration(model, env), exec);

            const std::size_t stride = static_cast<std::size_t>(workspace.batch_size);
            auto* k_xup = layout.Xup(kept);
            auto* k_v = layout.v(kept);
            auto* k_a = layout.a(kept);
            auto* k_f = layout.f(kept);
            exec.par_for(model.njoints, [&](int body) {
                const std::size_t dst = static_cast<std::size_t>(body) * stride + env;
                k_xup[dst] = shared_scratch.Xup[body];
                k_v[dst] = shared_scratch.v[body];
                k_a[dst] = shared_scratch.a[body];
                k_f[dst] = shared_scratch.f[body];
            });
        }

        template <class T>
        __host__ __device__ std::size_t rnea_vjp_state_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v, a, force_cotangent
                + 3 * detail::align16(nb * sizeof(SpatialForce<T>)); // f, v_cot, a_cot
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_rnea_vjp_state_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_force_cotangent = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.vjp_velocity_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.vjp_acceleration_cotangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void rnea_vjp_from_state_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, const T* kept,
            const T* v, const T* a, const T* tau_bar, const T* external_forces, T* q_bar, T* v_bar,
            T* a_bar)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes
                = rnea_vjp_state_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_vjp_state_shared<T>(workspace, robot_smem, model.njoints);

            const std::size_t base = static_cast<std::size_t>(env) * model.nv;
            exec.par_for(model.nv, [&](int i) {
                q_bar[base + i] = T(0);
                v_bar[base + i] = T(0);
                a_bar[base + i] = T(0);
            });

            const std::size_t stride = static_cast<std::size_t>(workspace.batch_size);
            T* k = const_cast<T*>(kept);
            const auto* k_xup = layout.Xup(k);
            const auto* k_v = layout.v(k);
            const auto* k_a = layout.a(k);
            const auto* k_f = layout.f(k);
            exec.par_for(model.njoints, [&](int body) {
                const std::size_t src = static_cast<std::size_t>(body) * stride + env;
                shared_scratch.Xup[body] = k_xup[src];
                shared_scratch.v[body] = k_v[src];
                shared_scratch.a[body] = k_a[src];
                shared_scratch.f[body] = k_f[src];
                shared_scratch.vjp_velocity_cotangent[body] = SpatialForce<T> { };
                shared_scratch.vjp_acceleration_cotangent[body] = SpatialForce<T> { };
                shared_scratch.vjp_force_cotangent[body] = SpatialMotion<T> { };
            });
            exec.sync();

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, nullptr };
            context.scratch = shared_scratch;
            detail::attach_contacts(context);
            if (exec.is_leader()) {
                articulus::detail::algorithm_core::contact_wrenches_hook(context);
            }
            exec.sync();
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            articulus::detail::algorithm_core::rnea_vjp_reverse(context, exec);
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
            articulus::detail::algorithm_core::rnea(context, detail::root_acceleration(model, env));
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

        template <class T, bool HasMimic>
        __global__ void nonlinear_effects_keep_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, T* kept, const T* q,
            const T* v, const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = layout.Xup(kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> base { model, workspace, v, nullptr, env,
                external_forces, tau };
            use_kept_state(base, layout, kept);
            detail::attach_contacts(base);
            articulus::detail::algorithm_core::ZeroAccelerationContext<
                detail::DynamicsContext<T, HasMimic>>
                context(base);
            articulus::detail::algorithm_core::rnea(context, detail::root_acceleration(model, env));
        }

        template <class T, bool HasMimic>
        __global__ void nonlinear_effects_vjp_from_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, const T* kept,
            const T* v, const T* tau_bar, const T* external_forces, T* q_bar, T* v_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> base { model, workspace, v, nullptr, env,
                external_forces, nullptr };
            use_kept_state(base, layout, const_cast<T*>(kept));
            detail::attach_contacts(base);
            articulus::detail::algorithm_core::ZeroAccelerationContext<
                detail::DynamicsContext<T, HasMimic>>
                context(base);
            articulus::detail::algorithm_core::contact_wrenches_hook(context);
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::rnea_vjp_reverse(context);
        }

        template <class T, bool HasMimic>
        __global__ void generalized_gravity_keep_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, T* kept, const T* q,
            T* y)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = layout.Xup(kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            use_kept_state(context, layout, kept);
            const SpatialMotion<T> root = detail::root_acceleration(model, env);
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                const auto m = context.xup(body).apply_motion(
                    parent >= 0 ? context.acceleration(parent) : root);
                context.acceleration(body) = m;
                const auto p = body >= 1 ? context.inertia(body).mul(m) : SpatialForce<T> { };
                context.velocity(body) = articulus::detail::algorithm_core::as_motion(p);
                context.force(body) = p;
            }
            for (int body = context.body_count() - 1; body >= 1; --body) {
                articulus::detail::algorithm_core::add_column_products(
                    context, body, context.force(body), y);
                context.force(context.parent(body))
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }

        template <class T, bool HasMimic>
        __global__ void generalized_gravity_vjp_from_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, const T* kept,
            const T* g_bar, T* q_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            T* const kept_mut = const_cast<T*>(kept);
            context.scratch.Xup = layout.Xup(kept_mut);
            const SpatialMotion<T>* const kept_m = layout.a(kept_mut);
            const SpatialMotion<T>* const kept_p = layout.v(kept_mut);
            const SpatialForce<T>* const kept_P = layout.f(kept_mut);
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                const auto& X = context.xup(body);
                context.velocity(body) = (parent >= 0 ? X.apply_motion(context.velocity(parent))
                                                      : SpatialMotion<T> { })
                    + articulus::detail::algorithm_core::input_motion(context, body, g_bar);
                if (body >= 1) {
                    const auto inertia = context.inertia(body);
                    const auto& V_i = context.velocity(body);
                    const std::size_t idx = context.scratch.index(static_cast<std::size_t>(body));
                    const auto& m_i = kept_m[idx];
                    const auto p_i = articulus::detail::algorithm_core::as_force(kept_p[idx]);
                    context.articulated_bias(body)
                        = articulus::detail::algorithm_core::force_negated(
                            cross_force(m_i, inertia.mul(V_i)) + cross_force(V_i, p_i));
                } else {
                    context.articulated_bias(body) = SpatialForce<T> { };
                }
            }
            for (int body = context.body_count() - 1; body >= 1; --body) {
                const std::size_t idx = context.scratch.index(static_cast<std::size_t>(body));
                context.articulated_bias(body) += cross_force(
                    articulus::detail::algorithm_core::input_motion(context, body, g_bar),
                    kept_P[idx]);
                articulus::detail::algorithm_core::add_column_products(
                    context, body, context.articulated_bias(body), q_bar);
                const int parent = context.parent(body);
                context.articulated_bias(parent)
                    += context.xup(body).apply_force_to_parent(context.articulated_bias(body));
            }
        }

        template <class T, bool HasMimic>
        __global__ void centroidal_rate_keep_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, T* kept, const T* q,
            const T* v, const T* a, T* dh)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = layout.Xup(kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = 1;
            use_kept_state(context, layout, kept);
            // composite_center uses a and f as scratch, so run it before
            // world_momentum_rate populates the final (v, a, f) in `kept`.
            const auto center = articulus::detail::algorithm_core::composite_center(
                context, static_cast<const T*>(nullptr));
            const auto rate = articulus::detail::algorithm_core::world_momentum_rate(context);
            articulus::detail::algorithm_core::store_wrench(
                context, dh, articulus::detail::algorithm_core::wrench_at_center(rate, center.com));
            const T inverse = T(1) / center.mass;
            articulus::detail::algorithm_core::store_wrench(context, kept + layout.entries(),
                SpatialForce<T> { center.com, rate.force * inverse });
        }

        template <class T, bool HasMimic>
        __global__ void centroidal_rate_vjp_from_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> layout, const T* kept,
            const T* v, const T* a, const T* dh_bar, T* q_bar, T* v_bar, T* a_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            context.frame_blocks = 1;
            use_kept_state(context, layout, const_cast<T*>(kept));
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            const SpatialForce<T> kept_center
                = context.load_frame_force(kept + layout.entries(), 0);
            const SpatialForce<T> f = context.load_frame_force(dh_bar, 0);
            const auto twist
                = articulus::detail::algorithm_core::twist_at_origin(f, kept_center.torque);
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                const auto pushed = context.xup(body).apply_motion(
                    parent >= 0 ? context.force_cotangent(parent) : twist);
                if (parent >= 0) {
                    articulus::detail::algorithm_core::add_transport_cotangent(
                        context, body, pushed, context.force(body), context.q_bar_output);
                }
                context.force_cotangent(body) = pushed;
            }
            articulus::detail::algorithm_core::reverse_initialize_rnea_forces(context);
            articulus::detail::algorithm_core::reverse_forward_accelerations(context);
            articulus::detail::algorithm_core::reverse_forward_velocities(context);
            // add_world_translation_transpose uses acceleration().linear and force() as
            // scratch; switch those back to the workspace so `kept` remains read-only.
            context.scratch.a = workspace.a;
            context.scratch.f = workspace.f;
            articulus::detail::algorithm_core::add_world_translation_transpose(
                context, f.torque.cross(kept_center.force), context.q_bar_output);
        }

    } // namespace

    namespace detail
    {

        template <class T> struct RneaStateAccess
        {
            static int& threads(Batch<T>& batch, int slot)
            {
                return articulus::cuda::detail::BatchAccess::automatic_rnea_state_threads_(
                    batch)[slot];
            }

            static const T* external_forces(Batch<T>& batch)
            {
                return articulus::cuda::detail::BatchAccess::external_forces_device(batch);
            }

            static void validate(const DeviceModel<T>& model, Batch<T>& batch)
            {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                batch.validate_model(model);
#else
                (void)model;
                (void)batch;
#endif
            }

            static void ensure_vjp(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
            }

            static void invalidate(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
            }
        };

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
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot = rnea_keep_shared_bytes_per_robot<T>(mv.njoints);
                const LaunchRegime regime = select_regime(batch.launch_config(), batch.batch_size(),
                    mv.njoints, mv.tree_num_levels, smem_per_robot, WorkClass::parallel_sweep,
                    std::is_same_v<T, double>, rnea_keep_state_multi_regime_kernel<T, WarpExec>,
                    rnea_keep_state_multi_regime_kernel<T, BlockExec>,
                    rnea_keep_state_kernel<T, false>);
                if (regime == LaunchRegime::WarpPerItem) {
                    launch_warp_per_item(batch.batch_size(), smem_per_robot,
                        rnea_keep_state_multi_regime_kernel<T, WarpExec>, stream,
                        "kept-state rnea warp kernel launch", mv, batch.workspace_view(),
                        rnea_state_layout(batch), kept, batch.q_data(), batch.v_data(),
                        batch.a_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.tau_data());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    launch_block_per_item(batch.batch_size(),
                        effective_block_threads(
                            batch.launch_config(), WorkClass::parallel_sweep, mv.njoints),
                        smem_per_robot, rnea_keep_state_multi_regime_kernel<T, BlockExec>, stream,
                        "kept-state rnea block kernel launch", mv, batch.workspace_view(),
                        rnea_state_layout(batch), kept, batch.q_data(), batch.v_data(),
                        batch.a_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                        batch.tau_data());
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
            }
            const auto kernel
                = mimic ? rnea_keep_state_kernel<T, true> : rnea_keep_state_kernel<T, false>;
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_rnea_state_threads_(batch)[0],
                stream, "kept-state rnea kernel launch", batch.model_view(), batch.workspace_view(),
                rnea_state_layout(batch), kept, batch.q_data(), batch.v_data(), batch.a_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch),
                batch.tau_data());
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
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
            articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
            const std::size_t n
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
            T* q_bar = batch.rnea_vjp_q_bar_device();
            T* v_bar = batch.rnea_vjp_v_bar_device();
            T* a_bar = batch.rnea_vjp_a_bar_device();
            const bool mimic = batch.model_view().nmimic > 0;
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot
                    = rnea_vjp_state_shared_bytes_per_robot<T>(mv.njoints);
                const LaunchRegime regime = select_regime(batch.launch_config(), batch.batch_size(),
                    mv.njoints, mv.tree_num_levels, smem_per_robot, WorkClass::parallel_sweep,
                    std::is_same_v<T, double>,
                    rnea_vjp_from_state_multi_regime_kernel<T, WarpExec>,
                    rnea_vjp_from_state_multi_regime_kernel<T, BlockExec>,
                    rnea_vjp_from_state_kernel<T, false>);
                if (regime == LaunchRegime::WarpPerItem) {
                    launch_warp_per_item(batch.batch_size(), smem_per_robot,
                        rnea_vjp_from_state_multi_regime_kernel<T, WarpExec>, stream,
                        "kept-state rnea-VJP warp kernel launch", mv, batch.workspace_view(),
                        rnea_state_layout(batch), kept, batch.v_data(), batch.a_data(),
                        batch.vjp_tau_bar_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch), q_bar,
                        v_bar, a_bar);
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    launch_block_per_item(batch.batch_size(),
                        effective_block_threads(
                            batch.launch_config(), WorkClass::parallel_sweep, mv.njoints),
                        smem_per_robot, rnea_vjp_from_state_multi_regime_kernel<T, BlockExec>,
                        stream,
                        "kept-state rnea-VJP block kernel launch", mv, batch.workspace_view(),
                        rnea_state_layout(batch), kept, batch.v_data(), batch.a_data(),
                        batch.vjp_tau_bar_data(),
                        articulus::cuda::detail::BatchAccess::external_forces_device(batch), q_bar,
                        v_bar, a_bar);
                    articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                    return;
                }
            }
            check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp v_bar");
            check(cudaMemsetAsync(a_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-state rnea_vjp a_bar");
            const auto kernel = mimic ? rnea_vjp_from_state_kernel<T, true>
                                      : rnea_vjp_from_state_kernel<T, false>;
            launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_rnea_state_threads_(batch)[1],
                stream, "kept-state rnea-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.v_data(),
                batch.a_data(), batch.vjp_tau_bar_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch), q_bar, v_bar,
                a_bar);
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        }

        template <class T>
        void nonlinear_effects_keep_state(
            const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? nonlinear_effects_keep_state_kernel<T, true>
                                      : nonlinear_effects_keep_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 2), stream,
                "kept-state nonlinear_effects kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.q_data(),
                batch.v_data(), Access::external_forces(batch), batch.tau_data());
            Access::invalidate(batch);
        }

        template <class T>
        void nonlinear_effects_vjp_from_state(
            const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            Access::ensure_vjp(batch);
            const std::size_t bytes
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
            T* q_bar = batch.rnea_vjp_q_bar_device();
            T* v_bar = batch.rnea_vjp_v_bar_device();
            check(cudaMemsetAsync(q_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state nonlinear_effects_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state nonlinear_effects_vjp v_bar");
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? nonlinear_effects_vjp_from_state_kernel<T, true>
                                      : nonlinear_effects_vjp_from_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 3), stream,
                "kept-state nonlinear_effects-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.v_data(),
                batch.vjp_tau_bar_data(), Access::external_forces(batch), q_bar, v_bar);
            Access::invalidate(batch);
        }

        template <class T>
        void generalized_gravity_keep_state(
            const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            const std::size_t bytes
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
            check(cudaMemsetAsync(batch.tau_data(), 0, bytes, stream),
                "cudaMemsetAsync kept-state generalized_gravity y");
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? generalized_gravity_keep_state_kernel<T, true>
                                      : generalized_gravity_keep_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 4), stream,
                "kept-state generalized_gravity kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.q_data(),
                batch.tau_data());
            Access::invalidate(batch);
        }

        template <class T>
        void generalized_gravity_vjp_from_state(
            const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            const std::size_t bytes
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
            T* q_bar = batch.rnea_vjp_q_bar_device();
            check(cudaMemsetAsync(q_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state generalized_gravity_vjp q_bar");
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? generalized_gravity_vjp_from_state_kernel<T, true>
                                      : generalized_gravity_vjp_from_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 5), stream,
                "kept-state generalized_gravity-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.vjp_tau_bar_data(),
                q_bar);
            Access::invalidate(batch);
        }

        template <class T>
        void centroidal_momentum_time_variation_keep_state(
            const DeviceModel<T>& model, Batch<T>& batch, T* dh, T* kept, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? centroidal_rate_keep_state_kernel<T, true>
                                      : centroidal_rate_keep_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 6), stream,
                "kept-state centroidal_rate kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.q_data(),
                batch.v_data(), batch.a_data(), dh);
            Access::invalidate(batch);
        }

        template <class T>
        void centroidal_momentum_time_variation_vjp_from_state(const DeviceModel<T>& model,
            Batch<T>& batch, const T* kept, const T* dh_bar, cudaStream_t stream)
        {
            using Access = RneaStateAccess<T>;
            Access::validate(model, batch);
            if (batch.batch_size() == 0) {
                return;
            }
            Access::ensure_vjp(batch);
            const std::size_t bytes
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
            T* q_bar = batch.rnea_vjp_q_bar_device();
            T* v_bar = batch.rnea_vjp_v_bar_device();
            T* a_bar = batch.rnea_vjp_a_bar_device();
            check(cudaMemsetAsync(q_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state centroidal_rate_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state centroidal_rate_vjp v_bar");
            check(cudaMemsetAsync(a_bar, 0, bytes, stream),
                "cudaMemsetAsync kept-state centroidal_rate_vjp a_bar");
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel = mimic ? centroidal_rate_vjp_from_state_kernel<T, true>
                                      : centroidal_rate_vjp_from_state_kernel<T, false>;
            launch_kernel(batch, kernel, Access::threads(batch, 7), stream,
                "kept-state centroidal_rate-VJP kernel launch", batch.model_view(),
                batch.workspace_view(), rnea_state_layout(batch), kept, batch.v_data(),
                batch.a_data(), dh_bar, q_bar, v_bar, a_bar);
            Access::invalidate(batch);
        }

        template void rnea_keep_state<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void rnea_keep_state<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void rnea_vjp_from_state<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void rnea_vjp_from_state<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
        template void nonlinear_effects_keep_state<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void nonlinear_effects_keep_state<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void nonlinear_effects_vjp_from_state<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void nonlinear_effects_vjp_from_state<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
        template void generalized_gravity_keep_state<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void generalized_gravity_keep_state<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void generalized_gravity_vjp_from_state<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void generalized_gravity_vjp_from_state<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
        template void centroidal_momentum_time_variation_keep_state<float>(
            const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
        template void centroidal_momentum_time_variation_keep_state<double>(
            const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
        template void centroidal_momentum_time_variation_vjp_from_state<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
        template void centroidal_momentum_time_variation_vjp_from_state<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);

    } // namespace detail

} // namespace articulus::cuda
