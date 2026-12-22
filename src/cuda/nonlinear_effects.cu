#include <articulus/algorithm/cuda/nonlinear_effects.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_vjp.hpp>

#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"

namespace articulus::cuda
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    namespace
    {

        template <class T>
        __host__ __device__ std::size_t nle_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
        }

        template <class T, class Exec>
        __global__ void nonlinear_effects_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* external_forces,
            T* tau)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t robot_bytes = nle_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* cursor
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_transform = nullptr;
            s.world_subspace = nullptr;
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> base { model, workspace, v, nullptr, env,
                external_forces, tau };
            base.scratch = s;
            detail::attach_contacts(base);
            articulus::detail::algorithm_core::ZeroAccelerationContext<
                detail::DynamicsContext<T, false>>
                context(base);
            articulus::detail::algorithm_core::rnea(
                context, detail::root_acceleration(model, env), exec);
        }

    } // namespace

    template <class T>
    void nonlinear_effects(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        const ModelView<T> mv = batch.model_view();
        if (mv.nmimic == 0) {
            const std::size_t smem_per_robot = nle_shared_bytes_per_robot<T>(mv.njoints);
            const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                batch.batch_size(), mv.njoints, mv.tree_num_levels, smem_per_robot,
                detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                nonlinear_effects_multi_regime_kernel<T, detail::WarpExec>,
                nonlinear_effects_multi_regime_kernel<T, detail::BlockExec>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    nonlinear_effects_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "nonlinear_effects warp kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(),
                    detail::DynamicsProductAccess<T>::external_forces(batch), batch.tau_data());
                detail::DynamicsProductAccess<T>::invalidate(batch);
                return;
            }
            if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    smem_per_robot, nonlinear_effects_multi_regime_kernel<T, detail::BlockExec>,
                    stream, "nonlinear_effects block kernel launch", mv, batch.workspace_view(),
                    batch.q_data(), batch.v_data(),
                    detail::DynamicsProductAccess<T>::external_forces(batch), batch.tau_data());
                detail::DynamicsProductAccess<T>::invalidate(batch);
                return;
            }
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects>(
            batch, arguments, detail::DynamicsProductAccess<T>::external_forces(batch), stream);
    }

    template <class T>
    void nonlinear_effects_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects_jvp>(
            batch, arguments, detail::DynamicsProductAccess<T>::external_forces(batch), stream);
    }

    template <class T>
    void nonlinear_effects_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.y_bar = batch.vjp_tau_bar_data();
        arguments.y = batch.tau_data();
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects_vjp>(
            batch, arguments, detail::DynamicsProductAccess<T>::external_forces(batch), stream);
    }

    template void nonlinear_effects<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void nonlinear_effects<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void nonlinear_effects_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void nonlinear_effects_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void nonlinear_effects_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void nonlinear_effects_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
