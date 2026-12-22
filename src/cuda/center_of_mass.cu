#include <articulus/algorithm/cuda/center_of_mass.hpp>

#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass_vjp.hpp>

#include "detail/center_of_mass_context.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"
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
            (void)batch_size;
            T* robot = output + static_cast<std::size_t>(env) * 3;
            robot[0] = value.x;
            robot[1] = value.y;
            robot[2] = value.z;
        }

        // HasMimic selects whether mimic-joint resolution is compiled in, same as the
        // other kernel families (rnea_kernel/rnea_mimic_kernel, etc.); here it is a
        // template parameter rather than a second named kernel because it must also
        // propagate into prepare_motion_state and CenterOfMassContext.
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

        template <class T, class Exec>
        __global__ void com_jacobian_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, bool poses, bool velocities,
            bool cached, bool cached_rates, bool derivative, T* output)
        {
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            detail::prepare_motion_state<T, false>(model, workspace, q, v,
                static_cast<const T*>(nullptr), env, poses, velocities, false, exec);
            detail::CenterOfMassContext<T, false> context { model, workspace, q, env,
                cached && !poses, cached_rates && !poses && !velocities };
            if (derivative) {
                articulus::detail::algorithm_core::compute_com_jacobian_derivative(
                    context, output, exec);
            } else {
                articulus::detail::algorithm_core::compute_com_jacobian(context, output, exec);
            }
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* com_bar, T* q_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = 1;
            context.q_bar_output = q_bar;
            articulus::detail::algorithm_core::center_of_mass_vjp(context, com_bar);
        }

        template <class T, bool HasMimic, bool WithVelocity, bool WithAcceleration>
        __global__ void center_of_mass_motion_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, const T* com_bar,
            const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace,
                WithVelocity ? v : static_cast<const T*>(nullptr),
                WithAcceleration ? a : static_cast<const T*>(nullptr), env, nullptr, nullptr };
            context.frame_blocks = 1;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            articulus::detail::algorithm_core::center_of_mass_motion_vjp<WithVelocity,
                WithAcceleration>(context, com_bar, velocity_bar, acceleration_bar);
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_jacobian_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, T* jacobian,
            T* jacobian_tangent)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
            context.dq_input = dq;
            articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                context, jacobian, jacobian_tangent);
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_jacobian_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, T* jacobian_tangent)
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
            articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                context, static_cast<T*>(nullptr), jacobian_tangent);
        }

        template <class T, bool HasMimic, bool WithVelocity, bool WithAcceleration>
        __global__ void center_of_mass_jvp_group_primal_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, T* com, T* vel,
            T* acc)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace,
                WithVelocity ? v : static_cast<const T*>(nullptr),
                WithAcceleration ? a : static_cast<const T*>(nullptr), env, nullptr, nullptr };
            Vec3<T> p_com { }, p_vel { }, p_acc { };
            const T inv_mass
                = articulus::detail::algorithm_core::center_of_mass_jvp_primal<WithVelocity,
                    WithAcceleration>(context, p_com, &p_vel, &p_acc);
            // Save 1 / total_mass in body 0's c.linear.x for the tangent kernel.
            workspace.c[env].linear.x = inv_mass;
            if (com != nullptr) {
                store_vector(com, env, workspace.batch_size, p_com);
            }
            if constexpr (WithVelocity) {
                if (vel != nullptr) {
                    store_vector(vel, env, workspace.batch_size, p_vel);
                }
            }
            if constexpr (WithAcceleration) {
                if (acc != nullptr) {
                    store_vector(acc, env, workspace.batch_size, p_acc);
                }
            }
        }

        template <class T, bool HasMimic, bool WithVelocity, bool WithAcceleration>
        __global__ void center_of_mass_jvp_group_tangent_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* v_primal, const T* dq, const T* dv, const T* da, T* dcom, T* dvel, T* dacc)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            const int primal_env = row / count;
            const T inv_mass = primal_ws.c[primal_env].linear.x;
            if constexpr (WithVelocity) {
                const std::size_t p_stride = static_cast<std::size_t>(primal_ws.batch_size);
                const std::size_t t_stride = static_cast<std::size_t>(tangent_ws.batch_size);
                for (int body = 0; body < model.njoints; ++body) {
                    const std::size_t src = static_cast<std::size_t>(body) * p_stride + primal_env;
                    const std::size_t dst = static_cast<std::size_t>(body) * t_stride + row;
                    tangent_ws.v[dst] = primal_ws.v[src];
                    tangent_ws.f[dst] = primal_ws.f[src];
                    if constexpr (WithAcceleration) {
                        tangent_ws.a[dst] = primal_ws.a[src];
                    }
                }
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws,
                WithVelocity ? v_primal : static_cast<const T*>(nullptr), nullptr, row, nullptr,
                nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.primal_v = WithVelocity ? v_primal : static_cast<const T*>(nullptr);
            context.dq_input = dq;
            context.dv_input = WithVelocity ? dv : static_cast<const T*>(nullptr);
            context.da_input = WithAcceleration ? da : static_cast<const T*>(nullptr);
            Vec3<T> t_com { }, t_vel { }, t_acc { };
            articulus::detail::algorithm_core::center_of_mass_jvp_tangent<WithVelocity,
                WithAcceleration>(context, inv_mass, t_com, &t_vel, &t_acc);
            if (dcom != nullptr) {
                store_vector(dcom, row, tangent_ws.batch_size, t_com);
            }
            if constexpr (WithVelocity) {
                if (dvel != nullptr) {
                    store_vector(dvel, row, tangent_ws.batch_size, t_vel);
                }
            }
            if constexpr (WithAcceleration) {
                if (dacc != nullptr) {
                    store_vector(dacc, row, tangent_ws.batch_size, t_acc);
                }
            }
        }

        template <class T, bool HasMimic, bool WithVelocity, bool WithAcceleration>
        void launch_center_of_mass_jvp_group(Batch<T>& batch, const TangentGroup<T>& tangents,
            T* com, T* dcom, T* vel, T* dvel, T* acc, T* dacc, cudaStream_t stream)
        {
            const int count = tangents.count;
            constexpr int block = 128;
            const unsigned primal_blocks
                = static_cast<unsigned>((batch.batch_size() + block - 1) / block);
            center_of_mass_jvp_group_primal_kernel<T, HasMimic, WithVelocity, WithAcceleration>
                <<<primal_blocks, block, 0, stream>>>(batch.model_view(), batch.workspace_view(),
                    batch.q_data(), batch.v_data(), batch.a_data(), com, vel, acc);
            detail::check(cudaGetLastError(), "center_of_mass JVP group primal kernel launch");

            Batch<T>& tangent = batch.tangent_batch(count);
            detail::DynamicsProductAccess<T>::ensure_jvp(tangent);
            const unsigned tangent_blocks
                = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
            center_of_mass_jvp_group_tangent_kernel<T, HasMimic, WithVelocity, WithAcceleration>
                <<<tangent_blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
                    tangent.workspace_view(), count, batch.v_data(), tangents.dq, tangents.dv,
                    tangents.da, dcom, dvel, dacc);
            detail::check(cudaGetLastError(), "center_of_mass JVP group tangent kernel launch");
        }

        template <class T, bool HasMimic>
        __global__ void center_of_mass_jacobian_vjp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* jacobian_bar, T* q_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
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
        articulus::cuda::detail::BatchAccess::ensure_center_of_mass_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_kernel<T, true> : center_of_mass_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_threads_(batch), stream,
            "center_of_mass kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), static_cast<const T*>(batch.dq_data()), static_cast<const T*>(nullptr),
            1, true, true, false, articulus::cuda::detail::BatchAccess::com_(batch).get(),
            articulus::cuda::detail::BatchAccess::com_velocity_(batch).get(),
            articulus::cuda::detail::BatchAccess::com_acceleration_(batch).get());
        // The body velocities and the center's velocity are those along dq, not v.
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void center_of_mass_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* com, T* dcom, T* vel, T* dvel, T* acc, T* dacc,
        cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA center_of_mass_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const bool with_acc = acc != nullptr || dacc != nullptr;
        const bool with_vel = with_acc || vel != nullptr || dvel != nullptr;
        if (with_acc) {
            if (mimic) {
                launch_center_of_mass_jvp_group<T, true, true, true>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            } else {
                launch_center_of_mass_jvp_group<T, false, true, true>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            }
        } else if (with_vel) {
            if (mimic) {
                launch_center_of_mass_jvp_group<T, true, true, false>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            } else {
                launch_center_of_mass_jvp_group<T, false, true, false>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            }
        } else {
            if (mimic) {
                launch_center_of_mass_jvp_group<T, true, false, false>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            } else {
                launch_center_of_mass_jvp_group<T, false, false, false>(
                    batch, tangents, com, dcom, vel, dvel, acc, dacc, stream);
            }
        }
        detail::DynamicsProductAccess<T>::invalidate(batch);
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
        articulus::cuda::detail::BatchAccess::ensure_center_of_mass_storage(batch);
        const bool poses = !batch.has_body_poses();
        const bool velocities = level >= 1
            && (poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch));
        const bool accelerations = level >= 2
            && (poses || !articulus::cuda::detail::BatchAccess::body_accelerations_valid_(batch));
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? center_of_mass_kernel<T, true> : center_of_mass_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_threads_(batch), stream,
            "center_of_mass kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), level, poses, velocities, accelerations,
            articulus::cuda::detail::BatchAccess::com_(batch).get(),
            articulus::cuda::detail::BatchAccess::com_velocity_(batch).get(),
            articulus::cuda::detail::BatchAccess::com_acceleration_(batch).get());
        if (accelerations) {
            articulus::cuda::detail::BatchAccess::mark_body_accelerations(batch);
        } else if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        } else if (poses) {
            articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
        }
        articulus::cuda::detail::BatchAccess::com_valid_(batch) = true;
        if (level >= 1) {
            articulus::cuda::detail::BatchAccess::com_velocity_valid_(batch) = true;
        }
        if (level >= 2) {
            articulus::cuda::detail::BatchAccess::com_acceleration_valid_(batch) = true;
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
        articulus::cuda::detail::BatchAccess::ensure_center_of_mass_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        const bool poses = !batch.has_body_poses();
        const bool mimic = batch.model_view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                com_jacobian_multi_regime_kernel<T, detail::WarpExec>,
                com_jacobian_multi_regime_kernel<T, detail::BlockExec>,
                com_jacobian_kernel<T, false>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    com_jacobian_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "center_of_mass_jacobian warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), poses, false, batch.has_jacobians(), false,
                    false, articulus::cuda::detail::BatchAccess::com_jacobian_(batch).get());
                if (poses) {
                    articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
                }
                articulus::cuda::detail::BatchAccess::com_jacobian_valid_(batch) = true;
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, com_jacobian_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "center_of_mass_jacobian block kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), poses, false, batch.has_jacobians(), false,
                    false, articulus::cuda::detail::BatchAccess::com_jacobian_(batch).get());
                if (poses) {
                    articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
                }
                articulus::cuda::detail::BatchAccess::com_jacobian_valid_(batch) = true;
                return;
            }
        }
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_jacobian_threads_(batch),
            stream, "center_of_mass_jacobian kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), poses, false,
            batch.has_jacobians(), false, false,
            articulus::cuda::detail::BatchAccess::com_jacobian_(batch).get());
        if (poses) {
            articulus::cuda::detail::BatchAccess::mark_body_poses(batch);
        }
        articulus::cuda::detail::BatchAccess::com_jacobian_valid_(batch) = true;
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
        articulus::cuda::detail::BatchAccess::ensure_center_of_mass_storage(batch);
        articulus::cuda::detail::BatchAccess::ensure_jacobian_storage(batch);
        const bool poses = !batch.has_body_poses();
        const bool velocities
            = poses || !articulus::cuda::detail::BatchAccess::body_velocities_valid_(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (!mimic) {
            const ModelView<T> mv = batch.model_view();
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, 0,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                com_jacobian_multi_regime_kernel<T, detail::WarpExec>,
                com_jacobian_multi_regime_kernel<T, detail::BlockExec>,
                com_jacobian_kernel<T, false>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    com_jacobian_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "center_of_mass_jacobian_time_derivative warp kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
                    batch.has_jacobians(), batch.has_jacobian_rates(), true,
                    articulus::cuda::detail::BatchAccess::com_jacobian_derivative_(batch).get());
                if (velocities) {
                    articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
                }
                articulus::cuda::detail::BatchAccess::com_jacobian_derivative_valid_(batch) = true;
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, com_jacobian_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "center_of_mass_jacobian_time_derivative block kernel launch", mv,
                    batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
                    batch.has_jacobians(), batch.has_jacobian_rates(), true,
                    articulus::cuda::detail::BatchAccess::com_jacobian_derivative_(batch).get());
                if (velocities) {
                    articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
                }
                articulus::cuda::detail::BatchAccess::com_jacobian_derivative_valid_(batch) = true;
                return;
            }
        }
        const auto kernel = mimic ? com_jacobian_kernel<T, true> : com_jacobian_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_jacobian_threads_(batch),
            stream, "center_of_mass_jacobian_time_derivative kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), poses, velocities,
            batch.has_jacobians(), batch.has_jacobian_rates(), true,
            articulus::cuda::detail::BatchAccess::com_jacobian_derivative_(batch).get());
        if (velocities) {
            articulus::cuda::detail::BatchAccess::mark_body_velocities(batch);
        }
        articulus::cuda::detail::BatchAccess::com_jacobian_derivative_valid_(batch) = true;
    }

    template void center_of_mass_jvp<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void center_of_mass_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void center_of_mass_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, float*, float*, float*, float*, cudaStream_t);
    template void center_of_mass_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, double*, double*, double*, double*,
        cudaStream_t);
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
    void center_of_mass_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar, cudaStream_t stream)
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
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_vjp_threads_(batch),
            stream, "center of mass VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), com_bar, q_bar);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void center_of_mass_velocity_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* com_bar,
        const T* velocity_bar, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const std::size_t bytes
            = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, bytes, stream), "cudaMemsetAsync q_bar");
        detail::check(cudaMemsetAsync(v_bar, 0, bytes, stream), "cudaMemsetAsync v_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_motion_vjp_kernel<T, true, true, false>
                                  : center_of_mass_motion_vjp_kernel<T, false, true, false>;
        detail::launch_kernel(batch, kernel,
            detail::DynamicsProductAccess<T>::com_velocity_vjp_threads(batch), stream,
            "center of mass velocity VJP kernel launch", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), static_cast<const T*>(nullptr), com_bar, velocity_bar,
            static_cast<const T*>(nullptr), q_bar, v_bar, static_cast<T*>(nullptr));
        detail::DynamicsProductAccess<T>::invalidate(batch);
    }

    template <class T>
    void center_of_mass_acceleration_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* com_bar, const T* velocity_bar, const T* acceleration_bar, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::DynamicsProductAccess<T>::ensure_vjp(batch);
        const std::size_t bytes
            = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        T* a_bar = batch.rnea_vjp_a_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, bytes, stream), "cudaMemsetAsync q_bar");
        detail::check(cudaMemsetAsync(v_bar, 0, bytes, stream), "cudaMemsetAsync v_bar");
        detail::check(cudaMemsetAsync(a_bar, 0, bytes, stream), "cudaMemsetAsync a_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_motion_vjp_kernel<T, true, true, true>
                                  : center_of_mass_motion_vjp_kernel<T, false, true, true>;
        detail::launch_kernel(batch, kernel,
            detail::DynamicsProductAccess<T>::com_acceleration_vjp_threads(batch), stream,
            "center of mass acceleration VJP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(), com_bar,
            velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
        detail::DynamicsProductAccess<T>::invalidate(batch);
    }

    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* jacobian,
        T* jacobian_tangent, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_jacobian_jvp_kernel<T, true>
                                  : center_of_mass_jacobian_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_jacobian_jvp_threads_(
                batch),
            stream, "center of mass Jacobian JVP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.dq_data(), jacobian, jacobian_tangent);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void center_of_mass_jacobian_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA center_of_mass_jacobian_jvp");
        center_of_mass_jacobian_jvp(model, batch, jacobian, static_cast<T*>(nullptr), stream);
        if (batch.batch_size() == 0 || jacobian_tangent == nullptr) {
            return;
        }
        const int count = tangents.count;
        Batch<T>& tangent = batch.tangent_batch(count);
        detail::DynamicsProductAccess<T>::ensure_world_transform_storage(tangent);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_jacobian_jvp_tangent_group_kernel<T, true>
                                  : center_of_mass_jacobian_jvp_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), count, tangents.dq, jacobian_tangent);
        detail::check(
            cudaGetLastError(), "center of mass Jacobian JVP tangent group kernel launch");
    }

    template <class T>
    void center_of_mass_jacobian_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* jacobian_bar, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const std::size_t n = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        T* q_bar = batch.rnea_vjp_q_bar_device();
        detail::check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream), "cudaMemsetAsync q_bar");
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? center_of_mass_jacobian_vjp_kernel<T, true>
                                  : center_of_mass_jacobian_vjp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_center_of_mass_jacobian_vjp_threads_(
                batch),
            stream, "center of mass Jacobian VJP kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), jacobian_bar, q_bar);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void center_of_mass_jacobian_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void center_of_mass_jacobian_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void center_of_mass_jacobian_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void center_of_mass_jacobian_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void center_of_mass_jacobian_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void center_of_mass_jacobian_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

    template void center_of_mass_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void center_of_mass_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    template void center_of_mass_velocity_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    template void center_of_mass_velocity_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    template void center_of_mass_acceleration_vjp<float>(const DeviceModel<float>&, Batch<float>&,
        const float*, const float*, const float*, cudaStream_t);
    template void center_of_mass_acceleration_vjp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, const double*, const double*, cudaStream_t);

} // namespace articulus::cuda
