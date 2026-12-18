#include <articulus/algorithm/cuda/coriolis.hpp>

#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_vjp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects.hpp>

#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

#include <type_traits>

namespace articulus::cuda
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    namespace
    {

        template <class T>
        __host__ __device__ std::size_t coriolis_matrix_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return 2 * detail::align16(nb * sizeof(SpatialTransform<T>)) // Xup, world_transform
                + detail::align16(nvs * sizeof(SpatialMotion<T>)) // world_subspace
                + detail::align16(nb * sizeof(SpatialMotion<T>)) // world_v
                + detail::align16(nvs * sizeof(SpatialMotion<T>)) // coord_dv
                + 2 * detail::align16(nb * sizeof(SpatialMatrix6<T>)) // inertia6, coriolis6
                + detail::align16(nvs * nvs * sizeof(T)); // s_C
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_coriolis_matrix_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv, T*& s_C)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.world_v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.coord_dv = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.inertia6 = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMatrix6<T>));
            s.coriolis6 = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMatrix6<T>));
            s_C = reinterpret_cast<T*>(cursor);
            return s;
        }

        template <class T, class Exec>
        __global__ void coriolis_matrix_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v, T* C)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t robot_bytes
                = coriolis_matrix_shared_bytes_per_robot<T>(model.njoints, model.nv);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            T* s_C = nullptr;
            const detail::ScratchArrays<T> shared_scratch = carve_coriolis_matrix_shared<T>(
                workspace, robot_smem, model.njoints, model.nv, s_C);

            const int nv = model.nv;
            exec.par_for(nv * nv, [&](int idx) { s_C[idx] = T(0); });

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, false, true, true> context {
                model, workspace, v, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            context.scratch = shared_scratch;
            context.dtau_dq_output = s_C;
            articulus::detail::algorithm_core::coriolis_matrix(context, exec);

            T* robot_C = C + static_cast<std::size_t>(env) * nv * nv;
            exec.par_for(nv * nv, [&](int idx) { robot_C[idx] = s_C[idx]; });
        }

        template <class T>
        __device__ __forceinline__ void coriolis_matrix_robot(
            ModelView<T>& model, BatchWorkspaceView<T>& workspace, const T* q, const T* v, T* C)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            // C is coordinate-major staging.
            detail::DynamicsContext<T, false, false, false, true> context { model, workspace, v,
                nullptr, env, nullptr, nullptr, nullptr, nullptr };
            context.dtau_dq_output = C;
            for (int entry = 0; entry < model.nv * model.nv; ++entry) {
                context.matrix_element(C, entry) = T(0);
            }
            articulus::detail::algorithm_core::coriolis_matrix(context);
        }

        template <class T>
        __global__ void coriolis_matrix_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, const T* v, T* C)
        {
            coriolis_matrix_robot(model, workspace, q, v, C);
        }

        // In float on compute capability 8.6 and 8.9 (48 warps per SM), four blocks of
        // 256 threads per SM (at most 64 registers, a little spilled) run the kernel
        // about 25% faster from 1024 robots on than the compiler's own register choice.
        // Measured on 8.6 only; in double the same occupancy spills too much, so every
        // other case keeps coriolis_matrix_kernel.
        constexpr int coriolis_bounded_threads = 256;

        __global__ void __launch_bounds__(coriolis_bounded_threads, 4)
            coriolis_matrix_bounded_kernel(ModelView<float> model,
                BatchWorkspaceView<float> workspace, const float* q, const float* v, float* C)
        {
            coriolis_matrix_robot(model, workspace, q, v, C);
        }

    } // namespace

    template <class T>
    void coriolis_matrix(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || model.view().nv == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_derivative_storage(batch);
        if (model.has_mimic()) {
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                batch.v_data(), batch.a_data(), tree.q_data(), tree.v_data(), tree.a_data(),
                stream);
            coriolis_matrix(*model.tree_model(), tree, stream);
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.dtau_dq_device(), batch.dtau_dq_device(), stream);
        } else {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot
                = coriolis_matrix_shared_bytes_per_robot<T>(mv.njoints, mv.nv);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::coriolis_matrix,
                std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
            const detail::LaunchRegime regime = detail::select_regime_adaptive(
                batch.launch_config(), batch.batch_size(), mv.njoints, smem_per_robot,
                detail::RegimeOp::coriolis_matrix, std::is_same_v<T, double>,
                coriolis_matrix_multi_regime_kernel<T, detail::WarpExec>,
                coriolis_matrix_multi_regime_kernel<T, detail::BlockExec>,
                coriolis_matrix_kernel<T>, false, tuning.mult, tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    coriolis_matrix_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "Coriolis matrix warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), batch.dtau_dq_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads),
                    smem_per_robot, coriolis_matrix_multi_regime_kernel<T, detail::BlockExec>,
                    stream, "Coriolis matrix block kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(), batch.dtau_dq_device());
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
                return;
            }
            T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
            bool bounded = false;
            if constexpr (std::is_same_v<T, float>) {
                const int capability = detail::cached_compute_capability(
                    articulus::cuda::detail::BatchAccess::compute_capability_(batch));
                bounded = capability == 86 || capability == 89;
                if (bounded) {
                    detail::launch_bounded_kernel(batch, coriolis_bounded_threads,
                        coriolis_matrix_bounded_kernel,
                        articulus::cuda::detail::BatchAccess::automatic_coriolis_matrix_threads_(
                            batch),
                        stream, "Coriolis matrix kernel launch", batch.model_view(),
                        batch.workspace_view(), batch.q_data(), batch.v_data(), stage);
                }
            }
            if (!bounded) {
                detail::launch_kernel(batch, coriolis_matrix_kernel<T>,
                    articulus::cuda::detail::BatchAccess::automatic_coriolis_matrix_threads_(batch),
                    stream, "Coriolis matrix kernel launch", batch.model_view(),
                    batch.workspace_view(), batch.q_data(), batch.v_data(), stage);
            }
            detail::stage_to_robot_major(batch, batch.dtau_dq_device(), stage, stream);
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void coriolis_matvec(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_matvec>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_transpose_matvec>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.dx = batch.da_data();
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_matvec_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.dx = batch.da_data();
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_transpose_matvec_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_matvec_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.y_bar = batch.vjp_tau_bar_data();
        arguments.y = batch.tau_data();
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.x_bar = batch.rnea_vjp_a_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_matvec_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_transpose_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.vjp_tau_bar_data();
        arguments.y_bar = batch.a_data();
        arguments.y = batch.rnea_vjp_a_bar_device();
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.x_bar = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::coriolis_matvec_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template void coriolis_matrix<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_matrix<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_matvec<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_matvec<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void coriolis_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void coriolis_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

    template <class T>
    void coriolis_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA coriolis_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.dx = tangents.dx;
        arguments.y = batch.tau_data();
        arguments.dy = dy;
        detail::launch_dynamics_product_jvp_group<DynamicsProduct::coriolis_matvec_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void coriolis_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA coriolis_transpose_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.dx = tangents.dx;
        arguments.y = batch.tau_data();
        arguments.dy = dy;
        detail::launch_dynamics_product_jvp_group<DynamicsProduct::coriolis_transpose_matvec_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template void coriolis_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void coriolis_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);
    template void coriolis_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void coriolis_transpose_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
