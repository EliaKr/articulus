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
            batch, arguments, static_cast<const T*>(nullptr), stream);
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
            batch, arguments, static_cast<const T*>(nullptr), stream);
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
            batch, arguments, static_cast<const T*>(nullptr), stream);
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
            batch, arguments, static_cast<const T*>(nullptr), stream);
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
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    namespace detail
    {

        template <class T, bool HasMimic>
        __global__ void potential_energy_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* dq, int count, T* energy,
            T* denergy, T* q_bar_scratch)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env, nullptr,
                nullptr };
            context.frame_blocks = 1;
            const Vec3<T> gravity = model.gravity_of(env);
            articulus::detail::algorithm_core::potential_energy_jvp(context,
                SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } }, dq, energy,
                denergy, q_bar_scratch, count);
        }

        template <class T, bool HasMimic>
        __global__ void kinetic_energy_jvp_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* dq, const T* dv,
            int count, T* energy, T* denergy, T* q_bar_scratch, T* v_bar_scratch)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env, nullptr,
                nullptr };
            context.frame_blocks = 1;
            articulus::detail::algorithm_core::kinetic_energy_jvp(
                context, v, dq, dv, energy, denergy, q_bar_scratch, v_bar_scratch, count);
        }

    } // namespace detail

    template <class T>
    void potential_energy_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* energy, T* denergy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA potential_energy_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        using Access = detail::DynamicsProductAccess<T>;
        Access::ensure_vjp(batch);
        const std::size_t nv_bytes
            = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
        T* q_bar = batch.rnea_vjp_q_bar_device();
        if (nv_bytes > 0) {
            detail::check(cudaMemsetAsync(q_bar, 0, nv_bytes, stream),
                "cudaMemsetAsync potential_energy_jvp q_bar");
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? detail::potential_energy_jvp_kernel<T, true>
                                  : detail::potential_energy_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_potential_energy_jvp_threads_(batch),
            stream, "potential_energy_jvp kernel launch", batch.model_view(),
            batch.workspace_view(), static_cast<const T*>(batch.q_data()), tangents.dq,
            tangents.count, energy, denergy, q_bar);
        Access::invalidate(batch);
    }

    template <class T>
    void potential_energy_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* energy, T* denergy, cudaStream_t stream)
    {
        TangentGroup<T> tangents(1);
        tangents.dq = batch.dq_data();
        potential_energy_jvp(model, batch, tangents, energy, denergy, stream);
    }

    template <class T>
    void kinetic_energy_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* energy, T* denergy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA kinetic_energy_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        using Access = detail::DynamicsProductAccess<T>;
        Access::ensure_vjp(batch);
        const std::size_t nv_bytes
            = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
        T* q_bar = batch.rnea_vjp_q_bar_device();
        T* v_bar = batch.rnea_vjp_v_bar_device();
        if (nv_bytes > 0) {
            detail::check(cudaMemsetAsync(q_bar, 0, nv_bytes, stream),
                "cudaMemsetAsync kinetic_energy_jvp q_bar");
            detail::check(cudaMemsetAsync(v_bar, 0, nv_bytes, stream),
                "cudaMemsetAsync kinetic_energy_jvp v_bar");
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? detail::kinetic_energy_jvp_kernel<T, true>
                                  : detail::kinetic_energy_jvp_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::automatic_kinetic_energy_jvp_threads_(batch),
            stream, "kinetic_energy_jvp kernel launch", batch.model_view(), batch.workspace_view(),
            static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
            tangents.dq, tangents.dv, tangents.count, energy, denergy, q_bar, v_bar);
        Access::invalidate(batch);
    }

    template <class T>
    void kinetic_energy_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* energy, T* denergy, cudaStream_t stream)
    {
        TangentGroup<T> tangents(1);
        tangents.dq = batch.dq_data();
        tangents.dv = batch.dv_data();
        kinetic_energy_jvp(model, batch, tangents, energy, denergy, stream);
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
    template void potential_energy_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void potential_energy_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void potential_energy_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void potential_energy_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void kinetic_energy_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void kinetic_energy_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void kinetic_energy_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void kinetic_energy_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);

} // namespace articulus::cuda
