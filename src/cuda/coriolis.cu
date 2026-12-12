#include <articulus/algorithm/cuda/coriolis.hpp>

#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_vjp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects.hpp>

#include "detail/dynamics_products.hpp"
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
