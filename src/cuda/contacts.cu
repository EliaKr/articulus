#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/cuda/contacts_jvp.hpp>
#include <articulus/algorithm/cuda/contacts_vjp.hpp>

#include <articulus/algorithm/detail/core/contact_kinematics_jvp.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <stdexcept>

namespace articulus::cuda
{
    namespace detail
    {

        enum class ContactOperation
        {
            jacobian,
            transpose_matvec,
            transpose_matvec_jvp,
            transpose_matvec_vjp,
            acceleration,
            acceleration_jvp,
            acceleration_vjp,
        };

        // Reaches the Batch's private caches and scratch.
        template <class T> struct ContactAccess
        {
            static int& threads(Batch<T>& batch, ContactOperation operation)
            {
                return batch.automatic_contact_threads_[static_cast<int>(operation)];
            }

            static void ensure_jvp(Batch<T>& batch) { batch.ensure_jvp_scratch_storage(); }
            static void ensure_vjp(Batch<T>& batch) { batch.ensure_vjp_scratch_storage(); }
            static void invalidate(Batch<T>& batch) { batch.invalidate_computed_state(); }
        };

        // The arrays of one operation; the coordinate ones are batch-layout like v_data().
        template <class T> struct ContactArguments
        {
            const T* v { };
            const T* a { };
            const T* dq { };
            const T* dv { };
            const T* da { };
            const T* bar { };
            T* output { };
            T* tangent { };
            T* q_bar { };
            T* v_bar { };
            T* a_bar { };
        };

    } // namespace detail

    namespace
    {

        using detail::ContactOperation;
        namespace core = articulus::detail::algorithm_core;

        template <class T, bool HasMimic, ContactOperation Operation>
        __global__ void contact_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, detail::ContactArguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, arguments.v,
                arguments.a, env, nullptr, nullptr };
            detail::attach_contacts(context);
            if constexpr (Operation == ContactOperation::jacobian) {
                core::contact_jacobian(context, arguments.output);
            } else if constexpr (Operation == ContactOperation::transpose_matvec) {
                core::contact_jacobian_transpose_matvec(context, arguments.output);
            } else if constexpr (Operation == ContactOperation::transpose_matvec_jvp) {
                context.dq_input = arguments.dq;
                core::contact_jacobian_transpose_matvec_jvp(
                    context, arguments.output, arguments.tangent);
            } else if constexpr (Operation == ContactOperation::transpose_matvec_vjp) {
                context.q_bar_output = arguments.q_bar;
                core::contact_jacobian_transpose_matvec_vjp(
                    context, arguments.bar, arguments.output);
            } else if constexpr (Operation == ContactOperation::acceleration) {
                core::contact_acceleration(context, arguments.output);
            } else if constexpr (Operation == ContactOperation::acceleration_jvp) {
                context.dq_input = arguments.dq;
                context.dv_input = arguments.dv;
                context.da_input = arguments.da;
                core::contact_acceleration_jvp(context, arguments.output, arguments.tangent);
            } else {
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                context.a_bar_output = arguments.a_bar;
                for (int body = 0; body < context.body_count(); ++body) {
                    context.velocity_cotangent(body) = SpatialForce<T> { };
                    context.acceleration_cotangent(body) = SpatialForce<T> { };
                    context.force_cotangent(body) = SpatialMotion<T> { };
                }
                core::contact_acceleration_vjp(context, arguments.bar, arguments.output);
            }
        }

        template <class T> void zero(T* array, std::size_t count, cudaStream_t stream)
        {
            if (array != nullptr && count > 0) {
                detail::check(cudaMemsetAsync(array, 0, count * sizeof(T), stream),
                    "cudaMemsetAsync contact output");
            }
        }

        template <ContactOperation Operation, class T>
        void run_contact(const DeviceModel<T>& model, Batch<T>& batch,
            detail::ContactArguments<T> arguments, cudaStream_t stream, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (!batch.has_contacts()) {
                throw std::logic_error(std::string(name) + ": no contact set attached");
            }
            if (batch.batch_size() == 0) {
                return;
            }
            if constexpr (Operation == ContactOperation::transpose_matvec_jvp
                || Operation == ContactOperation::acceleration_jvp) {
                detail::ContactAccess<T>::ensure_jvp(batch);
            }
            if constexpr (Operation == ContactOperation::transpose_matvec_vjp
                || Operation == ContactOperation::acceleration_vjp) {
                detail::ContactAccess<T>::ensure_vjp(batch);
            }
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel
                = mimic ? contact_kernel<T, true, Operation> : contact_kernel<T, false, Operation>;
            detail::launch_kernel(batch, kernel,
                detail::ContactAccess<T>::threads(batch, Operation), stream, name,
                batch.model_view(), batch.workspace_view(), batch.q_data(), arguments);
            detail::ContactAccess<T>::invalidate(batch);
        }

        template <class T> std::size_t coordinates(Batch<T>& batch)
        {
            return static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
        }

        template <class T, bool HasMimic>
        __global__ void contact_transpose_primal_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* y)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            detail::attach_contacts(context);
            core::contact_jacobian_transpose_matvec_primal(context, y);
        }

        template <class T, bool HasMimic>
        __global__ void contact_transpose_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, const T* contact_forces_rows, const T* contact_force_tangents, T* dy)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            const int primal_env = row / count;
            const std::size_t primal_stride = static_cast<std::size_t>(primal_ws.batch_size);
            const std::size_t tangent_stride = static_cast<std::size_t>(tangent_ws.batch_size);
            for (int body = 0; body < model.njoints; ++body) {
                const std::size_t src = static_cast<std::size_t>(body) * primal_stride + primal_env;
                const std::size_t dst = static_cast<std::size_t>(body) * tangent_stride + row;
                tangent_ws.Xup[dst] = primal_ws.Xup[src];
                tangent_ws.contact_wrench[dst] = primal_ws.contact_wrench[src];
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row,
                nullptr, nullptr };
            context.contact_set = primal_ws.contact_set_device;
            context.contact_forces = contact_forces_rows;
            context.contact_force_tangents = contact_force_tangents;
            context.dq_input = dq;
            core::contact_jacobian_transpose_matvec_tangent(context, dy);
        }

        template <class T, bool HasMimic>
        __global__ void contact_acceleration_primal_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, T* r)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, a, env, nullptr,
                nullptr };
            detail::attach_contacts(context);
            core::forward_velocities(context);
            core::forward_accelerations(context, SpatialMotion<T> { });
            core::contact_accelerations(context, r);
        }

        template <class T, bool HasMimic>
        __global__ void contact_acceleration_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* v_rows, const T* a_rows, const T* dq, const T* dv, const T* da, T* dr)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            const int primal_env = row / count;
            const std::size_t primal_stride = static_cast<std::size_t>(primal_ws.batch_size);
            const std::size_t tangent_stride = static_cast<std::size_t>(tangent_ws.batch_size);
            const bool copy_world
                = primal_ws.world_transform != nullptr && tangent_ws.world_transform != nullptr;
            for (int body = 0; body < model.njoints; ++body) {
                const std::size_t src = static_cast<std::size_t>(body) * primal_stride + primal_env;
                const std::size_t dst = static_cast<std::size_t>(body) * tangent_stride + row;
                tangent_ws.Xup[dst] = primal_ws.Xup[src];
                tangent_ws.v[dst] = primal_ws.v[src];
                tangent_ws.c[dst] = primal_ws.c[src];
                tangent_ws.a[dst] = primal_ws.a[src];
                if (copy_world) {
                    tangent_ws.world_transform[dst] = primal_ws.world_transform[src];
                }
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, v_rows, a_rows, row,
                nullptr, nullptr };
            context.contact_set = primal_ws.contact_set_device;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            core::contact_acceleration_tangent(context, dr);
        }

        template <class T>
        __global__ void contact_repeat_rows_kernel(
            const T* src, T* dst, int robots, int dims, int count)
        {
            const std::size_t total
                = static_cast<std::size_t>(robots) * count * static_cast<std::size_t>(dims);
            const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) {
                return;
            }
            const int d = static_cast<int>(idx % dims);
            const std::size_t row = idx / dims;
            const std::size_t robot = row / count;
            dst[idx] = src[robot * dims + d];
        }

    } // namespace

    template <class T>
    void contact_jacobian(const DeviceModel<T>& model, Batch<T>& batch, T* Jc, cudaStream_t stream)
    {
        zero(Jc, coordinates(batch) * batch.contact_force_dimension(), stream);
        detail::ContactArguments<T> arguments;
        arguments.output = Jc;
        run_contact<ContactOperation::jacobian>(
            model, batch, arguments, stream, "CUDA contact_jacobian");
    }

    template <class T>
    void contact_jacobian_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, T* y, cudaStream_t stream)
    {
        zero(y, coordinates(batch), stream);
        detail::ContactArguments<T> arguments;
        arguments.output = y;
        run_contact<ContactOperation::transpose_matvec>(
            model, batch, arguments, stream, "CUDA contact_jacobian_transpose_matvec");
    }

    template <class T>
    void contact_acceleration(
        const DeviceModel<T>& model, Batch<T>& batch, T* r, cudaStream_t stream)
    {
        detail::ContactArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.output = r;
        run_contact<ContactOperation::acceleration>(
            model, batch, arguments, stream, "CUDA contact_acceleration");
    }

    template <class T>
    void contact_jacobian_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* y, T* dy, cudaStream_t stream)
    {
        zero(y, coordinates(batch), stream);
        zero(dy, coordinates(batch), stream);
        detail::ContactArguments<T> arguments;
        arguments.dq = batch.dq_data();
        arguments.output = y;
        arguments.tangent = dy;
        run_contact<ContactOperation::transpose_matvec_jvp>(
            model, batch, arguments, stream, "CUDA contact_jacobian_transpose_matvec_jvp");
    }

    template <class T>
    void contact_acceleration_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* r, T* dr, cudaStream_t stream)
    {
        detail::ContactArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.da = batch.da_data();
        arguments.output = r;
        arguments.tangent = dr;
        run_contact<ContactOperation::acceleration_jvp>(
            model, batch, arguments, stream, "CUDA contact_acceleration_jvp");
    }

    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, const T* contact_force_tangents, T* y, T* dy,
        cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (!batch.has_contacts()) {
            throw std::logic_error(
                "CUDA contact_jacobian_transpose_matvec_jvp: no contact set attached");
        }
        if (batch.batch_size() == 0 || tangents.count <= 0) {
            return;
        }
        const int count = tangents.count;
        const int robots = batch.batch_size();
        const int nv = batch.model_view().nv;
        const int m = batch.contact_force_dimension();
        zero(y, static_cast<std::size_t>(robots) * nv, stream);
        zero(dy, static_cast<std::size_t>(robots) * count * nv, stream);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto primal_kernel = mimic ? contact_transpose_primal_kernel<T, true>
                                         : contact_transpose_primal_kernel<T, false>;
        detail::launch_kernel(batch, primal_kernel,
            detail::ContactAccess<T>::threads(batch, ContactOperation::transpose_matvec), stream,
            "CUDA contact_jacobian_transpose_matvec_jvp primal", batch.model_view(),
            batch.workspace_view(), batch.q_data(), y);

        Batch<T>& tangent = batch.tangent_batch(count);
        detail::ContactAccess<T>::ensure_jvp(tangent);
        const T* contact_forces_rows = nullptr;
        if (batch.workspace_view().contact_forces != nullptr && m > 0) {
            const std::size_t total = static_cast<std::size_t>(robots) * count * m;
            T* dst = tangent.scratch_device(0, total);
            constexpr int block = 256;
            const unsigned blocks = static_cast<unsigned>((total + block - 1) / block);
            contact_repeat_rows_kernel<T><<<blocks, block, 0, stream>>>(
                batch.workspace_view().contact_forces, dst, robots, m, count);
            detail::check(cudaGetLastError(), "CUDA contact_repeat_rows_kernel launch");
            contact_forces_rows = dst;
        }
        const auto tangent_kernel = mimic ? contact_transpose_tangent_group_kernel<T, true>
                                          : contact_transpose_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        tangent_kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), count, tangents.dq, contact_forces_rows,
            contact_force_tangents, dy);
        detail::check(
            cudaGetLastError(), "CUDA contact_jacobian_transpose_matvec_jvp tangent group launch");
        detail::ContactAccess<T>::invalidate(batch);
    }

    template <class T>
    void contact_acceleration_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* r, T* dr, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (!batch.has_contacts()) {
            throw std::logic_error("CUDA contact_acceleration_jvp: no contact set attached");
        }
        if (batch.batch_size() == 0 || tangents.count <= 0) {
            return;
        }
        const int count = tangents.count;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto primal_kernel = mimic ? contact_acceleration_primal_kernel<T, true>
                                         : contact_acceleration_primal_kernel<T, false>;
        detail::launch_kernel(batch, primal_kernel,
            detail::ContactAccess<T>::threads(batch, ContactOperation::acceleration), stream,
            "CUDA contact_acceleration_jvp primal", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), r);

        Batch<T>& tangent = batch.tangent_batch(count);
        detail::ContactAccess<T>::ensure_jvp(tangent);
        const int robots = batch.batch_size();
        const int nv = batch.model_view().nv;
        const std::size_t rows = static_cast<std::size_t>(robots) * count;
        T* scratch = tangent.scratch_device(0, rows * nv * 2);
        T* v_rows = scratch;
        T* a_rows = scratch + rows * nv;
        {
            constexpr int block = 256;
            const unsigned blocks = static_cast<unsigned>((rows * nv + block - 1) / block);
            contact_repeat_rows_kernel<T>
                <<<blocks, block, 0, stream>>>(batch.v_data(), v_rows, robots, nv, count);
            contact_repeat_rows_kernel<T>
                <<<blocks, block, 0, stream>>>(batch.a_data(), a_rows, robots, nv, count);
            detail::check(cudaGetLastError(), "CUDA contact_repeat_rows_kernel launch");
        }
        const auto tangent_kernel = mimic ? contact_acceleration_tangent_group_kernel<T, true>
                                          : contact_acceleration_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        tangent_kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), count, v_rows, a_rows, tangents.dq, tangents.dv, tangents.da,
            dr);
        detail::check(cudaGetLastError(), "CUDA contact_acceleration_jvp tangent group launch");
        detail::ContactAccess<T>::invalidate(batch);
    }

    template <class T>
    void contact_jacobian_transpose_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* y_bar, T* y, cudaStream_t stream)
    {
        zero(y, coordinates(batch), stream);
        T* q_bar = batch.rnea_vjp_q_bar_device();
        zero(q_bar, coordinates(batch), stream);
        detail::ContactArguments<T> arguments;
        arguments.bar = y_bar;
        arguments.output = y;
        arguments.q_bar = q_bar;
        run_contact<ContactOperation::transpose_matvec_vjp>(
            model, batch, arguments, stream, "CUDA contact_jacobian_transpose_matvec_vjp");
    }

    template <class T>
    void contact_acceleration_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* r_bar, T* r, cudaStream_t stream)
    {
        detail::ContactArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.bar = r_bar;
        arguments.output = r;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.a_bar = batch.rnea_vjp_a_bar_device();
        zero(arguments.q_bar, coordinates(batch), stream);
        zero(arguments.v_bar, coordinates(batch), stream);
        zero(arguments.a_bar, coordinates(batch), stream);
        run_contact<ContactOperation::acceleration_vjp>(
            model, batch, arguments, stream, "CUDA contact_acceleration_vjp");
    }

    template void contact_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void contact_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void contact_jacobian_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void contact_jacobian_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void contact_acceleration<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void contact_acceleration<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void contact_acceleration_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void contact_acceleration_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, const float*, float*, float*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, const double*, double*, double*, cudaStream_t);
    template void contact_acceleration_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void contact_acceleration_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void contact_acceleration_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void contact_acceleration_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);

} // namespace articulus::cuda
