#include <articulus/algorithm/cuda/energy.hpp>
#include <articulus/algorithm/cuda/energy_jvp.hpp>
#include <articulus/algorithm/cuda/energy_vjp.hpp>

#include "detail/dynamics_products.hpp"

namespace articulus::cuda
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    template <class T>
    void generalized_gravity(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::generalized_gravity>(
            batch, arguments, static_cast<const T*>(nullptr), false, stream);
    }

    template <class T>
    void generalized_gravity_jvp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.dq = batch.dq_data();
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::generalized_gravity_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), false, stream);
    }

    template <class T>
    void generalized_gravity_vjp(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.y_bar = batch.vjp_tau_bar_data();
        arguments.y = batch.tau_data();
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::generalized_gravity_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), false, stream);
    }

    template <class T>
    void potential_energy(
        const DeviceModel<T>& model, Batch<T>& batch, T* energy, bool gradient, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.h = energy;
        arguments.q_bar = gradient ? batch.rnea_vjp_q_bar_device() : nullptr;
        detail::launch_dynamics_product<DynamicsProduct::potential_energy>(
            batch, arguments, static_cast<const T*>(nullptr), false, stream);
    }

    template <class T>
    void kinetic_energy(
        const DeviceModel<T>& model, Batch<T>& batch, T* energy, bool gradient, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.h = energy;
        arguments.q_bar = gradient ? batch.rnea_vjp_q_bar_device() : nullptr;
        arguments.v_bar = gradient ? batch.rnea_vjp_v_bar_device() : nullptr;
        detail::launch_dynamics_product<DynamicsProduct::kinetic_energy>(
            batch, arguments, static_cast<const T*>(nullptr), false, stream);
    }

    template void generalized_gravity<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void generalized_gravity<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void generalized_gravity_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void generalized_gravity_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void generalized_gravity_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void generalized_gravity_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void potential_energy<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    template void potential_energy<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
    template void kinetic_energy<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    template void kinetic_energy<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);

} // namespace articulus::cuda
