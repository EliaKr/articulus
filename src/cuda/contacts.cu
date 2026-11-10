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
            bool robot_major { };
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
                context.contact_robot_major = arguments.robot_major;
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

    } // namespace

    template <class T>
    void contact_jacobian(const DeviceModel<T>& model, Batch<T>& batch, T* Jc, cudaStream_t stream)
    {
        contact_jacobian(model, batch, Jc, false, stream);
    }

    template <class T>
    void contact_jacobian(
        const DeviceModel<T>& model, Batch<T>& batch, T* Jc, bool robot_major, cudaStream_t stream)
    {
        zero(Jc, coordinates(batch) * batch.contact_force_dimension(), stream);
        detail::ContactArguments<T> arguments;
        arguments.output = Jc;
        arguments.robot_major = robot_major;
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
    template void contact_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, float*, bool, cudaStream_t);
    template void contact_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, double*, bool, cudaStream_t);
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
    template void contact_jacobian_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void contact_jacobian_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void contact_acceleration_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void contact_acceleration_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);

} // namespace articulus::cuda
