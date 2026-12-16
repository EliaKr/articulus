#include <articulus/algorithm/cuda/rnea.hpp>

#include <articulus/algorithm/detail/core/rnea.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T> __host__ __device__ std::size_t rnea_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_rnea_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* robot_base, int n)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            unsigned char* cursor = robot_base;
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

        template <class T, bool HasMimic, class Exec>
        __global__ void rnea_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a,
            const T* external_forces, T* tau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }

            const int n = model.njoints;
            const std::size_t robot_bytes = rnea_shared_bytes_per_robot<T>(n);
            unsigned char* robot_smem = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_shared<T>(workspace, robot_smem, n);

            detail::KinematicsContext<T, HasMimic> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            exec.par_for(n, [&](int body) { kin.xup(body) = kin.compose_joint_transform(body); });
            exec.sync();

            detail::DynamicsContext<T, HasMimic> ctx { model, workspace, v, a, env,
                external_forces, tau };
            ctx.scratch = shared_scratch;
            detail::attach_contacts(ctx);
            const SpatialMotion<T> root_acc = detail::root_acceleration(model, env);

            // Stage 2: fused forward velocities + accelerations along tree levels.
            exec.dag_fwd(model, [&](int body) {
                articulus::detail::algorithm_core::forward_velocity_of_body(ctx, body);
                articulus::detail::algorithm_core::forward_acceleration_of_body(
                    ctx, body, root_acc);
            });

            // Stage 3: contact wrenches (if any) + body bias forces in parallel.
            if (ctx.contact_set != nullptr) {
                if (exec.is_leader()) {
                    articulus::detail::algorithm_core::contact_wrenches_hook(ctx);
                }
                exec.sync();
            }
            const bool has_external = external_forces != nullptr || ctx.contact_set != nullptr;
            exec.par_for(n, [&](int body) {
                const auto& velocity = ctx.velocity(body);
                const auto& inertia = ctx.inertia(body);
                const auto momentum = inertia.momentum(velocity);
                ctx.force(body)
                    = inertia.mul(ctx.acceleration(body)) + cross_force(velocity, momentum);
                if (has_external) {
                    const auto external = ctx.external_force(body);
                    ctx.force(body).torque -= external.torque;
                    ctx.force(body).force -= external.force;
                }
            });
            exec.sync();

            // Stage 4: backward torque projection + conflict-free colored parent scatter.
            exec.dag_bwd_colored(
                model,
                [&](int body) {
                    const int dimension = ctx.joint_dimension(body);
                    for (int column = 0; column < dimension; ++column) {
                        const auto value = articulus::detail::algorithm_core::
                            motion_force_dot_typed(ctx.subspace_kind(body, column),
                                ctx.joint_subspace(body, column), ctx.force(body));
                        ctx.store_torque(body, column, value);
                    }
                },
                [&](int body) {
                    const int parent = ctx.parent(body);
                    if (parent >= 0) {
                        ctx.force(parent)
                            += ctx.xup(body).apply_force_to_parent(ctx.force(body));
                    }
                });

            // Stage 5: mimic projection (if any) + passive/armature joint dynamics.
            if constexpr (HasMimic) {
                if (exec.is_leader()) {
                    articulus::detail::algorithm_core::project_mimic_torques(ctx);
                }
                exec.sync();
            }
            if (ctx.has_joint_dynamics()) {
                exec.par_for(n, [&](int body) {
                    const int dimension = ctx.joint_dimension(body);
                    for (int column = 0; column < dimension; ++column) {
                        ctx.add_torque(body, column, ctx.joint_dynamics_torque(body, column));
                    }
                });
            }
        }

        template <class T>
        __global__ void rnea_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* a, const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, false> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(motion_context);
            articulus::detail::algorithm_core::rnea(
                motion_context, detail::root_acceleration(model, env));
        }

        // Same as rnea_kernel, but with mimic-joint resolution compiled in; separate so
        // the plain kernel keeps its register budget (mirrors
        // aba_kernel/aba_mimic_kernel).
        template <class T>
        __global__ void rnea_mimic_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(context);
            detail::DynamicsContext<T, true> motion_context { model, workspace, v, a, env,
                external_forces, tau };
            detail::attach_contacts(motion_context);
            articulus::detail::algorithm_core::rnea(
                motion_context, detail::root_acceleration(model, env));
        }

    } // namespace

    template <class T> void rnea(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const ModelView<T> mv = batch.model_view();
        const bool mimic = mv.nmimic > 0;
        const std::size_t smem_per_robot = rnea_shared_bytes_per_robot<T>(mv.njoints);
        const int mult = std::is_same_v<T, double> ? (mv.njoints <= 16 ? 6 : 12)
                                                   : (mv.njoints <= 12 ? 24 : 80);
        const detail::LaunchRegime regime = detail::select_regime(
            batch.batch_size(), mv.njoints, mv.schedule_max_level_width, smem_per_robot, mult);
        const T* ext = articulus::cuda::detail::BatchAccess::external_forces_device(batch);

        if (regime == detail::LaunchRegime::WarpPerItem) {
            const auto kernel = mimic ? rnea_multi_regime_kernel<T, true, detail::WarpExec>
                                      : rnea_multi_regime_kernel<T, false, detail::WarpExec>;
            detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                "rnea warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                batch.v_data(), batch.a_data(), ext, batch.tau_data());
        } else if (regime == detail::LaunchRegime::BlockPerItem) {
            const auto kernel = mimic ? rnea_multi_regime_kernel<T, true, detail::BlockExec>
                                      : rnea_multi_regime_kernel<T, false, detail::BlockExec>;
            const int threads = mv.njoints > 64 ? 128 : 64;
            detail::launch_block_per_item(batch.batch_size(), threads, smem_per_robot, kernel,
                stream, "rnea block kernel launch", mv, batch.workspace_view(), batch.q_data(),
                batch.v_data(), batch.a_data(), ext, batch.tau_data());
        } else {
            const auto kernel = mimic ? rnea_mimic_kernel<T> : rnea_kernel<T>;
            detail::launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_rnea_threads_(batch), stream,
                "rnea kernel launch", mv, batch.workspace_view(), batch.q_data(), batch.v_data(),
                batch.a_data(), ext, batch.tau_data());
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
