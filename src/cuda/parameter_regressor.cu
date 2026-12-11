#include <articulus/algorithm/cuda/parameter_regressor.hpp>

#include <articulus/algorithm/detail/core/parameter_regressor.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"

#include <cstddef>
#include <stdexcept>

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

        template <class T>
        __device__ void write_joint_dynamics_for_env(const ModelView<T>& model, int env, const T* v,
            const T* a, T* d_armature, T* d_damping, T* d_friction)
        {
            const int nv = model.nv;
            const std::size_t base = static_cast<std::size_t>(env) * nv;
            const int param_robot = model.parameter_robot(env);
            for (int k = 0; k < nv; ++k) {
                if (d_armature != nullptr) {
                    d_armature[base + k] = a[base + k];
                }
                if (d_damping != nullptr) {
                    d_damping[base + k] = v[base + k];
                }
                if (d_friction != nullptr) {
                    const T vel = v[base + k];
                    const T scale = model.friction_velocity[static_cast<std::size_t>(param_robot)
                            * model.friction_stride
                        + k];
                    d_friction[base + k] = vel / math::sqrt(vel * vel + scale * scale);
                }
            }
        }

        template <bool MimicProject, class T> struct CudaRegressorEmitter
        {
            T* inertial_params { };
            T* placements { };
            T* gravity { };
            std::size_t inertial_cols { };
            std::size_t placement_cols { };
            const std::int32_t* row_map { };
            const T* row_weight { };

            __device__ void add_inertial(int tree_row, int col, T value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                inertial_params[static_cast<std::size_t>(row) * inertial_cols + col]
                    += weight * value;
            }

            __device__ void add_placement(int tree_row, int col, T value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                placements[static_cast<std::size_t>(row) * placement_cols + col] += weight * value;
            }

            __device__ void add_gravity(int tree_row, const Vec3<T>& value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                T* dst = gravity + static_cast<std::size_t>(row) * 3;
                dst[0] += weight * value.x;
                dst[1] += weight * value.y;
                dst[2] += weight * value.z;
            }
        };

        template <class T, bool MimicProject>
        __global__ void joint_torque_regressor_kernel(ModelView<T> tree_model,
            ModelView<T> public_model, BatchWorkspaceView<T> workspace, const T* tree_q,
            const T* tree_v, const T* tree_a, const T* public_v, const T* public_a,
            const T* external_forces, const std::int32_t* row_map, const T* row_weight,
            ParameterRegressorOutputs<T> outputs)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t e = static_cast<std::size_t>(env);
            const std::size_t nv = static_cast<std::size_t>(public_model.nv);
            const std::size_t nb = static_cast<std::size_t>(tree_model.njoints);
            const std::size_t inertial_cols = nb * 10;
            const std::size_t placement_cols = nb * 6;
            const bool want_inertial = outputs.inertial_params != nullptr;
            const bool want_placements = outputs.placements != nullptr;
            const bool want_gravity = outputs.gravity != nullptr;

            T* out_Y = want_inertial ? outputs.inertial_params + e * nv * inertial_cols : nullptr;
            T* out_P = want_placements ? outputs.placements + e * nv * placement_cols : nullptr;
            T* out_G = want_gravity ? outputs.gravity + e * nv * 3 : nullptr;
            if (want_inertial) {
                for (std::size_t i = 0; i < nv * inertial_cols; ++i) {
                    out_Y[i] = T(0);
                }
            }
            if (want_placements) {
                for (std::size_t i = 0; i < nv * placement_cols; ++i) {
                    out_P[i] = T(0);
                }
            }
            if (want_gravity) {
                for (std::size_t i = 0; i < nv * 3; ++i) {
                    out_G[i] = T(0);
                }
            }

            if (want_inertial || want_placements || want_gravity) {
                detail::KinematicsContext<T, false> kinematics { tree_model, workspace, tree_q,
                    env };
                articulus::detail::algorithm_core::compute_transforms(kinematics);

                detail::DynamicsContext<T, false> context { tree_model, workspace, tree_v, tree_a,
                    env, external_forces, nullptr };
                if constexpr (!MimicProject) {
                    detail::attach_contacts(context);
                }

                CudaRegressorEmitter<MimicProject, T> emitter { out_Y, out_P, out_G, inertial_cols,
                    placement_cols, row_map, row_weight };
                articulus::detail::algorithm_core::joint_torque_regressor_core(context,
                    root_acceleration(tree_model, env), want_inertial, want_placements,
                    want_gravity, emitter);
            }

            if (outputs.armature != nullptr || outputs.damping != nullptr
                || outputs.friction != nullptr) {
                write_joint_dynamics_for_env(public_model, env, public_v, public_a,
                    outputs.armature, outputs.damping, outputs.friction);
            }
        }

        template <class T, bool MimicProject>
        __global__ void rnea_gravity_jacobian_kernel(ModelView<T> tree_model,
            BatchWorkspaceView<T> workspace, const T* tree_q, int public_nv,
            const std::int32_t* row_map, const T* row_weight, T* d_tau_d_gravity)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t e = static_cast<std::size_t>(env);
            const std::size_t nv = static_cast<std::size_t>(public_nv);
            T* out_G = d_tau_d_gravity + e * nv * 3;
            for (std::size_t i = 0; i < nv * 3; ++i) {
                out_G[i] = T(0);
            }

            detail::KinematicsContext<T, false> kinematics { tree_model, workspace, tree_q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);

            detail::DynamicsContext<T, false> context { tree_model, workspace, nullptr, nullptr,
                env, nullptr, nullptr };
            articulus::detail::algorithm_core::rnea_gravity_jacobian_pass(
                context, false, [&](int tree_row, const Vec3<T>& value) {
                    const int row = MimicProject ? row_map[tree_row] : tree_row;
                    const T weight = MimicProject ? row_weight[tree_row] : T(1);
                    T* dst = out_G + static_cast<std::size_t>(row) * 3;
                    dst[0] += weight * value.x;
                    dst[1] += weight * value.y;
                    dst[2] += weight * value.z;
                });
        }

        template <class T>
        __global__ void rnea_joint_dynamics_jacobian_kernel(ModelView<T> model, int batch_size,
            const T* v, const T* a, T* d_armature, T* d_damping, T* d_friction)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= batch_size) {
                return;
            }
            write_joint_dynamics_for_env(model, env, v, a, d_armature, d_damping, d_friction);
        }

        template <class T> int regressor_block_size(const Batch<T>& batch)
        {
            return batch.launch_config().threads_per_block == LaunchConfig::automatic
                ? 128
                : batch.launch_config().threads_per_block;
        }

    } // namespace

    template <class T>
    void joint_torque_regressor(
        const DeviceModel<T>& model, Batch<T>& batch, T* Y, cudaStream_t stream)
    {
        ParameterRegressorOutputs<T> outputs { };
        outputs.inertial_params = Y;
        joint_torque_regressor(model, batch, outputs, stream);
    }

    template <class T>
    void joint_torque_regressor(const DeviceModel<T>& model, Batch<T>& batch,
        const ParameterRegressorOutputs<T>& outputs, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (outputs.friction != nullptr && batch.model_view().friction_velocity == nullptr) {
            throw std::invalid_argument(
                "CUDA joint_torque_regressor: friction Jacobian requires friction velocity scale "
                "on model or batch");
        }
#else
        (void)model;
#endif
        const bool empty_outputs = outputs.inertial_params == nullptr
            && outputs.placements == nullptr && outputs.gravity == nullptr
            && outputs.armature == nullptr && outputs.damping == nullptr
            && outputs.friction == nullptr;
        if (batch.batch_size() == 0 || empty_outputs) {
            return;
        }
        const auto public_mv = batch.model_view();
        const bool mimic = public_mv.nmimic > 0;
        if (!mimic) {
            if (outputs.placements != nullptr) {
                detail::BatchAccess::ensure_derivative_storage(batch);
            } else {
                detail::BatchAccess::ensure_minv_storage(batch);
            }
            detail::launch_kernel(batch.batch_size(), regressor_block_size(batch),
                joint_torque_regressor_kernel<T, false>, stream,
                "CUDA joint_torque_regressor launch", public_mv, public_mv, batch.workspace_view(),
                batch.q_data(), batch.v_data(), batch.a_data(), batch.v_data(), batch.a_data(),
                detail::BatchAccess::external_forces_device(batch),
                static_cast<const std::int32_t*>(nullptr), static_cast<const T*>(nullptr), outputs);
            detail::BatchAccess::invalidate_computed_state(batch);
            return;
        }

        Batch<T>& tree_batch = batch.mimic_tree_batch();
        if (outputs.placements != nullptr) {
            detail::BatchAccess::ensure_derivative_storage(tree_batch);
        } else {
            detail::BatchAccess::ensure_minv_storage(tree_batch);
        }
        detail::expand_mimic_state(public_mv, batch.batch_size(), batch.q_data(), batch.v_data(),
            batch.a_data(), tree_batch.q_data(), tree_batch.v_data(), tree_batch.a_data(), stream);
        const auto mlayout = batch.workspace_view().mimic_layout;
        detail::launch_kernel(batch.batch_size(), regressor_block_size(batch),
            joint_torque_regressor_kernel<T, true>, stream,
            "CUDA joint_torque_regressor mimic launch", tree_batch.model_view(), public_mv,
            tree_batch.workspace_view(), tree_batch.q_data(), tree_batch.v_data(),
            tree_batch.a_data(), batch.v_data(), batch.a_data(),
            detail::BatchAccess::external_forces_device(batch), mlayout.tree_map,
            mlayout.tree_weight, outputs);
        detail::BatchAccess::invalidate_computed_state(tree_batch);
        detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void rnea_gravity_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, T* d_tau_d_gravity, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || d_tau_d_gravity == nullptr) {
            return;
        }
        const auto public_mv = batch.model_view();
        const bool mimic = public_mv.nmimic > 0;
        if (!mimic) {
            detail::BatchAccess::ensure_world_transform_storage(batch);
            detail::launch_kernel(batch.batch_size(), regressor_block_size(batch),
                rnea_gravity_jacobian_kernel<T, false>, stream, "CUDA rnea_gravity_jacobian launch",
                public_mv, batch.workspace_view(), batch.q_data(), public_mv.nv,
                static_cast<const std::int32_t*>(nullptr), static_cast<const T*>(nullptr),
                d_tau_d_gravity);
            detail::BatchAccess::invalidate_computed_state(batch);
            return;
        }

        Batch<T>& tree_batch = batch.mimic_tree_batch();
        detail::BatchAccess::ensure_world_transform_storage(tree_batch);
        detail::expand_mimic_state(public_mv, batch.batch_size(), batch.q_data(),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tree_batch.q_data(),
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
        const auto mlayout = batch.workspace_view().mimic_layout;
        detail::launch_kernel(batch.batch_size(), regressor_block_size(batch),
            rnea_gravity_jacobian_kernel<T, true>, stream,
            "CUDA rnea_gravity_jacobian mimic launch", tree_batch.model_view(),
            tree_batch.workspace_view(), tree_batch.q_data(), public_mv.nv, mlayout.tree_map,
            mlayout.tree_weight, d_tau_d_gravity);
        detail::BatchAccess::invalidate_computed_state(tree_batch);
        detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void rnea_joint_dynamics_jacobian(const DeviceModel<T>& model, Batch<T>& batch,
        T* d_tau_d_armature, T* d_tau_d_damping, T* d_tau_d_friction, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (d_tau_d_friction != nullptr && batch.model_view().friction_velocity == nullptr) {
            throw std::invalid_argument(
                "CUDA rnea_joint_dynamics_jacobian: friction Jacobian requires friction velocity "
                "scale on model or batch");
        }
#else
        (void)model;
#endif
        if (batch.batch_size() == 0
            || (d_tau_d_armature == nullptr && d_tau_d_damping == nullptr
                && d_tau_d_friction == nullptr)) {
            return;
        }
        detail::launch_kernel(batch.batch_size(), regressor_block_size(batch),
            rnea_joint_dynamics_jacobian_kernel<T>, stream,
            "CUDA rnea_joint_dynamics_jacobian launch", batch.model_view(), batch.batch_size(),
            batch.v_data(), batch.a_data(), d_tau_d_armature, d_tau_d_damping, d_tau_d_friction);
    }

    template void joint_torque_regressor<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void joint_torque_regressor<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void joint_torque_regressor<float>(const DeviceModel<float>&, Batch<float>&,
        const ParameterRegressorOutputs<float>&, cudaStream_t);
    template void joint_torque_regressor<double>(const DeviceModel<double>&, Batch<double>&,
        const ParameterRegressorOutputs<double>&, cudaStream_t);
    template void rnea_gravity_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void rnea_gravity_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void rnea_joint_dynamics_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, cudaStream_t);
    template void rnea_joint_dynamics_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, double*, cudaStream_t);

} // namespace articulus::cuda
