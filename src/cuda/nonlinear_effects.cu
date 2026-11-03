#include <articulus/algorithm/cuda/nonlinear_effects.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_vjp.hpp>

#include "detail/dynamics_products.hpp"

namespace articulus::cuda
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    template <class T>
    void nonlinear_effects(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects>(batch, arguments,
            detail::DynamicsProductAccess<T>::external_forces(batch), false, stream);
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
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects_jvp>(batch, arguments,
            detail::DynamicsProductAccess<T>::external_forces(batch), false, stream);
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
        detail::launch_dynamics_product<DynamicsProduct::nonlinear_effects_vjp>(batch, arguments,
            detail::DynamicsProductAccess<T>::external_forces(batch), false, stream);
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
