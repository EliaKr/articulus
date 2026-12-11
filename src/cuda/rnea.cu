#include <articulus/algorithm/cuda/rnea.hpp>

#include <articulus/algorithm/detail/core/rnea.hpp>

#include "detail/dynamics.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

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
                motion_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) });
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
                motion_context, SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) });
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
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? rnea_mimic_kernel<T> : rnea_kernel<T>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_rnea_threads_(batch), stream,
            "rnea kernel launch", batch.model_view(), batch.workspace_view(), batch.q_data(),
            batch.v_data(), batch.a_data(),
            articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.tau_data());
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
