#include "jax_ffi_cuda_common.hpp"

#include <articulus/algorithm/cuda/aba.hpp>
#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/aba_vjp.hpp>
#include <articulus/algorithm/cuda/coriolis.hpp>
#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_vjp.hpp>
#include <articulus/algorithm/cuda/crba.hpp>
#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/cuda/detail/step_factors.hpp>
#include <articulus/algorithm/cuda/energy.hpp>
#include <articulus/algorithm/cuda/energy_jvp.hpp>
#include <articulus/algorithm/cuda/energy_vjp.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matrix.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matvec.hpp>
#include <articulus/algorithm/cuda/kinematics.hpp>
#include <articulus/algorithm/cuda/mass_matvec.hpp>
#include <articulus/algorithm/cuda/mass_matvec_vjp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/cuda/rnea.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_vjp.hpp>
#include <articulus/algorithm/cuda/step.hpp>

#include <cstdint>
#include <initializer_list>

namespace articulus_py::jax_ffi
{
    namespace
    {
        template <class T, class WarmupFn>
        ffi::Error cuda_initialize_op(cudaStream_t stream, std::int32_t device_ordinal,
            std::int64_t batch, std::int64_t model_handle, std::uint64_t op_bit, bool need_ext,
            bool need_dext, std::initializer_list<cu::BatchArray> ensure_arrays,
            WarmupFn&& warmup_fn)
        {
            return run_ffi([&]() -> ffi::Error {
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cuda_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CUDA model", model_handle);
                }
                auto dev = entry->get_or_create_device(device_ordinal);
                auto& slot = dev->get_or_create_slot(static_cast<int>(batch));
                std::lock_guard<std::mutex> lock(slot.mutex);
                const DeviceGuard guard(dev->device_id);
                slot.ensure_ext_storage(need_ext, need_dext);
                if ((slot.warmed_ops & op_bit) == 0) {
                    for (const cu::BatchArray arr : ensure_arrays) {
                        (void)slot.batch.array_data(arr);
                    }
                    warmup_fn(dev->device_model, slot.batch, stream);
                    slot.warmed_ops |= op_bit;
                }
                return ffi::Error::Success();
            });
        }

        template <class T, class WarmupFn, class ExecFn>
        ffi::Error cuda_execute_op(cudaStream_t stream, std::int32_t device_ordinal,
            std::int64_t batch, std::int64_t model_handle, std::uint64_t op_bit, bool need_ext,
            bool need_dext, std::initializer_list<cu::BatchArray> ensure_arrays,
            WarmupFn&& warmup_fn, ExecFn&& exec_fn)
        {
            return run_ffi([&]() -> ffi::Error {
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cuda_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CUDA model", model_handle);
                }
                auto dev = entry->find_device(device_ordinal);
                CudaBatchSlot<T>* slot = dev ? dev->find_slot(static_cast<int>(batch)) : nullptr;
                const bool needs_warmup = !dev || !slot || (slot->warmed_ops & op_bit) == 0
                    || (need_ext && !slot->ext_forces_allocated)
                    || (need_dext && !slot->ext_force_tangents_allocated);
                if (needs_warmup) {
                    if (is_stream_capturing(stream)) {
                        return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                            "articulus CUDA FFI op called during stream capture without "
                            "initialization");
                    }
                    dev = entry->get_or_create_device(device_ordinal);
                    slot = &dev->get_or_create_slot(static_cast<int>(batch));
                    const CudaSlotLock<T> lock(*slot, stream);
                    const DeviceGuard guard(dev->device_id);
                    slot->ensure_ext_storage(need_ext, need_dext);
                    if ((slot->warmed_ops & op_bit) == 0) {
                        for (const cu::BatchArray arr : ensure_arrays) {
                            (void)slot->batch.array_data(arr);
                        }
                        warmup_fn(dev->device_model, slot->batch, stream);
                        slot->warmed_ops |= op_bit;
                    }
                }

                const DeviceGuard guard(dev->device_id);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                exec_fn(dev->device_model, slot->batch, binder, stream);
                binder.flush_deferred_outputs();
                return ffi::Error::Success();
            });
        }

        // ---- rnea ----------------------------------------------------------------------------
        template <class T>
        ffi::Error rnea_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRnea,
                ext.element_count() > 0, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a, cu::BatchArray::tau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea(dm, b, st); });
        }

        template <class T>
        ffi::Error rnea_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> tau, std::int64_t mh,
            std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRnea, ext_p != nullptr, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a, cu::BatchArray::tau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                    cu::rnea(dm, b, st);
                });
        }

        template <class T>
        ffi::Error rnea_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_jvp(dm, b, st); });
        }

        template <class T>
        ffi::Error rnea_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>> dtau,
            std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_jvp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dtau->typed_data());
                    cu::rnea_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error rnea_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaVjp,
                ext.element_count() > 0, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_vjp(dm, b, st); });
        }

        template <class T>
        ffi::Error rnea_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> tau_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaVjp, ext_p != nullptr, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_vjp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::tau_bar, tau_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    cu::rnea_vjp(dm, b, st);
                });
        }

        // ---- aba -----------------------------------------------------------------------------
        template <class T>
        ffi::Error aba_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAba,
                ext.element_count() > 0, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::tau, cu::BatchArray::a },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba(dm, b, st); });
        }

        template <class T>
        ffi::Error aba_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> a, std::int64_t mh,
            std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAba, ext_p != nullptr, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::tau, cu::BatchArray::a },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::a, a->typed_data());
                    cu::aba(dm, b, st);
                });
        }

        template <class T>
        ffi::Error aba_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau,
                    cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_jvp(dm, b, st); });
        }

        template <class T>
        ffi::Error aba_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> dtau,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>> da, std::int64_t mh,
            std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau,
                    cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_jvp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    binder.bind_output(cu::BatchArray::aba_jvp_da, da->typed_data());
                    cu::aba_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error aba_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaVjp,
                ext.element_count() > 0, false,
                { cu::BatchArray::a_bar, cu::BatchArray::aba_vjp_q_bar,
                    cu::BatchArray::aba_vjp_v_bar, cu::BatchArray::aba_vjp_tau_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_vjp(dm, b, st); });
        }

        template <class T>
        ffi::Error aba_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> a_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaVjp, ext_p != nullptr, false,
                { cu::BatchArray::a_bar, cu::BatchArray::aba_vjp_q_bar,
                    cu::BatchArray::aba_vjp_v_bar, cu::BatchArray::aba_vjp_tau_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_vjp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::a_bar, a_bar.typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_tau_bar, tau_bar->typed_data());
                    cu::aba_vjp(dm, b, st);
                });
        }

        // ---- forward_velocities --------------------------------------------------------------
        template <class T>
        ffi::Error forward_vel_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpForwardVel, false, false,
                { }, [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0,
                        static_cast<std::size_t>(b.batch_size()) * dm.host_model().num_bodies()
                            * 6);
                    cu::forward_velocities(dm, b, st);
                    cu::body_states(dm, b, static_cast<T*>(nullptr), tmp, static_cast<T*>(nullptr),
                        articulus::ReferenceFrame::Local, st);
                });
        }

        template <class T>
        ffi::Error forward_vel_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> out, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpForwardVel, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0,
                        static_cast<std::size_t>(b.batch_size()) * dm.host_model().num_bodies()
                            * 6);
                    cu::forward_velocities(dm, b, st);
                    cu::body_states(dm, b, static_cast<T*>(nullptr), tmp, static_cast<T*>(nullptr),
                        articulus::ReferenceFrame::Local, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::forward_velocities(dm, b, st);
                    cu::body_states(dm, b, static_cast<T*>(nullptr), out->typed_data(),
                        static_cast<T*>(nullptr), articulus::ReferenceFrame::Local, st);
                });
        }

        // ---- crba ----------------------------------------------------------------------------
        template <class T>
        ffi::Error crba_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpCrba, false, false,
                { cu::BatchArray::mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::crba(dm, b, st); });
        }

        template <class T>
        ffi::Error crba_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> M, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpCrba, false, false,
                { cu::BatchArray::mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::crba(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::mass_matrix, M->typed_data());
                    cu::crba(dm, b, st);
                });
        }

        // ---- inverse_mass_matrix -------------------------------------------------------------
        template <class T>
        ffi::Error inverse_mass_matrix_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInverseMassMatrix, false,
                false, { cu::BatchArray::inverse_mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matrix(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inverse_mass_matrix_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>> Minv, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInverseMassMatrix, false, false,
                { cu::BatchArray::inverse_mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matrix(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::inverse_mass_matrix, Minv->typed_data());
                    cu::inverse_mass_matrix(dm, b, st);
                });
        }

        // ---- mass_matvec & inverse_mass_matvec -----------------------------------------------
        template <class T>
        ffi::Error mass_matvec_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpMassMatvec, false, false,
                { cu::BatchArray::da, cu::BatchArray::mass_matvec_Mx },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::mass_matvec(dm, b, st); });
        }

        template <class T>
        ffi::Error mass_matvec_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> y, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpMassMatvec, false, false,
                { cu::BatchArray::da, cu::BatchArray::mass_matvec_Mx },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::mass_matvec(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::da, x.typed_data());
                    binder.bind_output(cu::BatchArray::mass_matvec_Mx, y->typed_data());
                    cu::mass_matvec(dm, b, st);
                });
        }

        template <class T>
        ffi::Error mass_matvec_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpMassMatvecJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::da, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error mass_matvec_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpMassMatvecJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::da, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::mass_matvec_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy->typed_data());
                    cu::detail::mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error mass_matvec_vjp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpMassMatvecVjp, false,
                false,
                { cu::BatchArray::da, cu::BatchArray::y_bar, cu::BatchArray::mass_matvec_vjp_q_bar,
                    cu::BatchArray::mass_matvec_vjp_x_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::mass_matvec_vjp(dm, b, st); });
        }

        template <class T>
        ffi::Error mass_matvec_vjp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpMassMatvecVjp, false, false,
                { cu::BatchArray::da, cu::BatchArray::y_bar, cu::BatchArray::mass_matvec_vjp_q_bar,
                    cu::BatchArray::mass_matvec_vjp_x_bar },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::mass_matvec_vjp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::da, x.typed_data());
                    binder.bind_input(cu::BatchArray::y_bar, y_bar.typed_data());
                    binder.bind_output(cu::BatchArray::mass_matvec_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::mass_matvec_vjp_x_bar, x_bar->typed_data());
                    cu::mass_matvec_vjp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvec, false,
                false, { cu::BatchArray::dtau, cu::BatchArray::inverse_mass_matvec_z },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matvec(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> z, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvec, false, false,
                { cu::BatchArray::dtau, cu::BatchArray::inverse_mass_matvec_z },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matvec(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, x.typed_data());
                    binder.bind_output(cu::BatchArray::inverse_mass_matvec_z, z->typed_data());
                    cu::inverse_mass_matvec(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvecJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::dtau, cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> dz, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvecJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dtau, cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dx.typed_data());
                    binder.bind_output(cu::BatchArray::aba_jvp_da, dz->typed_data());
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_vjp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvecVjp, false,
                false,
                { cu::BatchArray::dtau, cu::BatchArray::y_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_q_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matvec_vjp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_vjp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> z_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvecVjp, false, false,
                { cu::BatchArray::dtau, cu::BatchArray::y_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_q_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::inverse_mass_matvec_vjp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, x.typed_data());
                    binder.bind_input(cu::BatchArray::y_bar, z_bar.typed_data());
                    binder.bind_output(
                        cu::BatchArray::inverse_mass_matvec_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(
                        cu::BatchArray::inverse_mass_matvec_vjp_x_bar, x_bar->typed_data());
                    cu::inverse_mass_matvec_vjp(dm, b, st);
                });
        }

        // ---- step ----------------------------------------------------------------------------
        template <class T>
        ffi::Error step_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t, double dt)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStep,
                ext.element_count() > 0, false, { },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * dm.host_model().nv());
                    cu::step(dm, b, static_cast<T>(dt), qn, vn, st);
                });
        }

        template <class T>
        ffi::Error step_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> q_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_next, std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStep, ext_p != nullptr, false, { },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * dm.host_model().nv());
                    cu::step(dm, b, static_cast<T>(dt), qn, vn, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    cu::step(
                        dm, b, static_cast<T>(dt), q_next->typed_data(), v_next->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error step_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t, double dt)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStepJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* dqn = b.scratch_device(2, n * nv);
                    T* dvn = b.scratch_device(3, n * nv);
                    cu::step_jvp(dm, b, static_cast<T>(dt), qn, vn, dqn, dvn, st);
                });
        }

        template <class T>
        ffi::Error step_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> dtau,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>> dq_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> dv_next, std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStepJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* dqn = b.scratch_device(2, n * nv);
                    T* dvn = b.scratch_device(3, n * nv);
                    cu::step_jvp(dm, b, static_cast<T>(dt), qn, vn, dqn, dvn, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * dm.host_model().nv());
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    cu::step_jvp(dm, b, static_cast<T>(dt), qn, vn, dq_next->typed_data(),
                        dv_next->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error step_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t, double dt)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStepVjp,
                ext.element_count() > 0, false, { },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qb = b.scratch_device(0, n * nv);
                    T* vb = b.scratch_device(1, n * nv);
                    T* tb = b.scratch_device(2, n * nv);
                    cu::step_vjp(dm, b, static_cast<T>(dt), b.v_data(), b.v_data(), b.v_data(), qb,
                        vb, tb, st);
                });
        }

        template <class T>
        ffi::Error step_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> v_next,
            ffi::Buffer<ffi_dtype_v<T>> q_next_bar, ffi::Buffer<ffi_dtype_v<T>> v_next_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStepVjp, ext_p != nullptr, false, { },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qb = b.scratch_device(0, n * nv);
                    T* vb = b.scratch_device(1, n * nv);
                    T* tb = b.scratch_device(2, n * nv);
                    cu::step_vjp(dm, b, static_cast<T>(dt), b.v_data(), b.v_data(), b.v_data(), qb,
                        vb, tb, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    cu::step_vjp(dm, b, static_cast<T>(dt), v_next.typed_data(),
                        q_next_bar.typed_data(), v_next_bar.typed_data(), q_bar->typed_data(),
                        v_bar->typed_data(), tau_bar->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error step_keep_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t, double dt)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStepKeep,
                ext.element_count() > 0, false, { },
                [dt, kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * dm.host_model().nv());
                    T* ktmp = b.scratch_device(2, kept_n);
                    cu::detail::step_keep_factors(dm, b, static_cast<T>(dt), qn, vn, ktmp, st);
                });
        }

        template <class T>
        ffi::Error step_keep_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> q_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_next, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStepKeep, ext_p != nullptr, false, { },
                [dt, kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * dm.host_model().nv());
                    T* ktmp = b.scratch_device(2, kept_n);
                    cu::detail::step_keep_factors(dm, b, static_cast<T>(dt), qn, vn, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    cu::detail::step_keep_factors(dm, b, static_cast<T>(dt), q_next->typed_data(),
                        v_next->typed_data(), kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error step_vjp_kept_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t, double dt)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStepVjpKept,
                ext.element_count() > 0, false, { },
                [dt, kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* ktmp = b.scratch_device(2, kept_n);
                    T* qb = b.scratch_device(3, n * nv);
                    T* vb = b.scratch_device(4, n * nv);
                    T* tb = b.scratch_device(5, n * nv);
                    cu::detail::step_keep_factors(dm, b, static_cast<T>(dt), qn, vn, ktmp, st);
                    cu::detail::step_vjp_from_factors(dm, b, static_cast<T>(dt), vn, b.v_data(),
                        b.v_data(), qb, vb, tb, ktmp, st);
                });
        }

        template <class T>
        ffi::Error step_vjp_kept_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> v_next, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>> q_next_bar, ffi::Buffer<ffi_dtype_v<T>> v_next_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStepVjpKept, ext_p != nullptr, false, { },
                [dt, kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* ktmp = b.scratch_device(2, kept_n);
                    T* qb = b.scratch_device(3, n * nv);
                    T* vb = b.scratch_device(4, n * nv);
                    T* tb = b.scratch_device(5, n * nv);
                    cu::detail::step_keep_factors(dm, b, static_cast<T>(dt), qn, vn, ktmp, st);
                    cu::detail::step_vjp_from_factors(dm, b, static_cast<T>(dt), vn, b.v_data(),
                        b.v_data(), qb, vb, tb, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    cu::detail::step_vjp_from_factors(dm, b, static_cast<T>(dt),
                        v_next.typed_data(), q_next_bar.typed_data(), v_next_bar.typed_data(),
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                        kept.typed_data(), st);
                });
        }

        // ---- nonlinear_effects ---------------------------------------------------------------
        template <class T>
        ffi::Error nl_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffects, false,
                false, { },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::nonlinear_effects(dm, b, st); });
        }

        template <class T>
        ffi::Error nl_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffects, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::nonlinear_effects(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::tau, h->typed_data());
                    cu::nonlinear_effects(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffectsJvp,
                false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dh, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffectsJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dh->typed_data());
                    cu::nonlinear_effects_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffectsVjp,
                false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_vjp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffectsVjp, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_vjp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, h_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::nonlinear_effects_vjp(dm, b, st);
                });
        }

        // ---- generalized_gravity -------------------------------------------------------------
        template <class T>
        ffi::Error gg_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravity, false, false,
                { }, [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> g, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravity, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::tau, g->typed_data());
                    cu::generalized_gravity(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravityJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> dg, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravityJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dg->typed_data());
                    cu::generalized_gravity_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravityVjp, false,
                false, { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_vjp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> g_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravityVjp, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_vjp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, g_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::generalized_gravity_vjp(dm, b, st);
                });
        }

        // ---- coriolis_matrix / coriolis_matvec / coriolis_transpose_matvec -------------------
        template <class T>
        ffi::Error cmat_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpCoriolisMatrix, false,
                false, { cu::BatchArray::dtau_dq },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::coriolis_matrix(dm, b, st); });
        }

        template <class T>
        ffi::Error cmat_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> C, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpCoriolisMatrix, false, false,
                { cu::BatchArray::dtau_dq },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::coriolis_matrix(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::dtau_dq, C->typed_data());
                    cu::coriolis_matrix(dm, b, st);
                });
        }

        template <class T>
        ffi::Error cmat_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpCoriolisMatrixJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::dv },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* tmp
                        = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()) * nv * nv);
                    cu::coriolis_matrix_jvp(dm, b, static_cast<T*>(nullptr), tmp, st);
                });
        }

        template <class T>
        ffi::Error cmat_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dC, std::int64_t mh,
            std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpCoriolisMatrixJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* tmp
                        = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()) * nv * nv);
                    cu::coriolis_matrix_jvp(dm, b, static_cast<T*>(nullptr), tmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::coriolis_matrix_jvp(dm, b, static_cast<T*>(nullptr), dC->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error cmat_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpCoriolisMatrixVjp, false,
                false, { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    const std::size_t count = static_cast<std::size_t>(b.batch_size()) * nv * nv;
                    T* tmp = b.scratch_device(0, count);
                    cu::detail::check(cudaMemsetAsync(tmp, 0, count * sizeof(T), st), "memset");
                    cu::coriolis_matrix_vjp(dm, b, tmp, st);
                });
        }

        template <class T>
        ffi::Error cmat_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> C_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpCoriolisMatrixVjp, false, false,
                { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    const std::size_t count = static_cast<std::size_t>(b.batch_size()) * nv * nv;
                    T* tmp = b.scratch_device(0, count);
                    cu::detail::check(cudaMemsetAsync(tmp, 0, count * sizeof(T), st), "memset");
                    cu::coriolis_matrix_vjp(dm, b, tmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::coriolis_matrix_vjp(dm, b, C_bar.typed_data(), st);
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvec : kOpCoriolisMatvec;
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, bit, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    if constexpr (Transpose) {
                        cu::coriolis_transpose_matvec(dm, b, st);
                    } else {
                        cu::coriolis_matvec(dm, b, st);
                    }
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> y, std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvec : kOpCoriolisMatvec;
            auto run = [](const auto& dm, auto& b, cudaStream_t st) {
                if constexpr (Transpose) {
                    cu::coriolis_transpose_matvec(dm, b, st);
                } else {
                    cu::coriolis_matvec(dm, b, st);
                }
            };
            return cuda_execute_op<T>(s, dev, leading_batch(q), mh, bit, false, false, { }, run,
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y->typed_data());
                    run(dm, b, st);
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecJvp : kOpCoriolisMatvecJvp;
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    if constexpr (Transpose) {
                        cu::coriolis_transpose_matvec_jvp(dm, b, st);
                    } else {
                        cu::coriolis_matvec_jvp(dm, b, st);
                    }
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t mh,
            std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecJvp : kOpCoriolisMatvecJvp;
            auto run = [](const auto& dm, auto& b, cudaStream_t st) {
                if constexpr (Transpose) {
                    cu::coriolis_transpose_matvec_jvp(dm, b, st);
                } else {
                    cu::coriolis_matvec_jvp(dm, b, st);
                }
            };
            return cuda_execute_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                run, [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy->typed_data());
                    run(dm, b, st);
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_vjp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecVjp : kOpCoriolisMatvecVjp;
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    if constexpr (Transpose) {
                        cu::coriolis_transpose_matvec_vjp(dm, b, st);
                    } else {
                        cu::coriolis_matvec_vjp(dm, b, st);
                    }
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_vjp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecVjp : kOpCoriolisMatvecVjp;
            auto run = [](const auto& dm, auto& b, cudaStream_t st) {
                if constexpr (Transpose) {
                    cu::coriolis_transpose_matvec_vjp(dm, b, st);
                } else {
                    cu::coriolis_matvec_vjp(dm, b, st);
                }
            };
            return cuda_execute_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                run, [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, y_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, x_bar->typed_data());
                    run(dm, b, st);
                });
        }

        // ---- potential_energy & kinetic_energy -----------------------------------------------
        template <class T>
        ffi::Error pe_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpPotentialEnergy, false,
                false, { }, [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::potential_energy(dm, b, tmp, false, st);
                });
        }

        template <class T>
        ffi::Error pe_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> energy, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpPotentialEnergy, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::potential_energy(dm, b, tmp, false, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    cu::potential_energy(dm, b, energy->typed_data(), false, st);
                });
        }

        template <class T>
        ffi::Error pe_grad_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpPotentialEnergyGrad,
                false, false, { cu::BatchArray::rnea_vjp_q_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::potential_energy(dm, b, tmp, true, st);
                });
        }

        template <class T>
        ffi::Error pe_grad_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> energy, ffi::ResultBuffer<ffi_dtype_v<T>> grad_q,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpPotentialEnergyGrad, false, false,
                { cu::BatchArray::rnea_vjp_q_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::potential_energy(dm, b, tmp, true, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, grad_q->typed_data());
                    cu::potential_energy(dm, b, energy->typed_data(), true, st);
                });
        }

        template <class T>
        ffi::Error ke_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpKineticEnergy, false,
                false, { }, [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::kinetic_energy(dm, b, tmp, false, st);
                });
        }

        template <class T>
        ffi::Error ke_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> energy,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpKineticEnergy, false, false, { },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::kinetic_energy(dm, b, tmp, false, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::kinetic_energy(dm, b, energy->typed_data(), false, st);
                });
        }

        template <class T>
        ffi::Error ke_grad_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpKineticEnergyGrad, false,
                false, { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::kinetic_energy(dm, b, tmp, true, st);
                });
        }

        template <class T>
        ffi::Error ke_grad_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> energy,
            ffi::ResultBuffer<ffi_dtype_v<T>> grad_q, ffi::ResultBuffer<ffi_dtype_v<T>> grad_v,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpKineticEnergyGrad, false, false,
                { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    T* tmp = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()));
                    cu::kinetic_energy(dm, b, tmp, true, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, grad_q->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, grad_v->typed_data());
                    cu::kinetic_energy(dm, b, energy->typed_data(), true, st);
                });
        }

        // ---- aba_derivatives & rnea_derivatives ----------------------------------------------
        template <class T>
        ffi::Error aba_deriv_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaDerivatives,
                ext.element_count() > 0, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::tau, cu::BatchArray::a,
                    cu::BatchArray::ddq_dq, cu::BatchArray::ddq_dv,
                    cu::BatchArray::inverse_mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_derivatives(dm, b, st); });
        }

        template <class T>
        ffi::Error aba_deriv_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> da_dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> da_dv, ffi::ResultBuffer<ffi_dtype_v<T>> da_dtau,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_out, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaDerivatives, ext_p != nullptr, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::tau, cu::BatchArray::a,
                    cu::BatchArray::ddq_dq, cu::BatchArray::ddq_dv,
                    cu::BatchArray::inverse_mass_matrix },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_derivatives(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::ddq_dq, da_dq->typed_data());
                    binder.bind_output(cu::BatchArray::ddq_dv, da_dv->typed_data());
                    binder.bind_output(cu::BatchArray::inverse_mass_matrix, da_dtau->typed_data());
                    binder.bind_output(cu::BatchArray::a, a_out->typed_data());
                    cu::aba_derivatives(dm, b, st);
                });
        }

        template <class T>
        ffi::Error rnea_deriv_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>> mass_out,
            std::int64_t mh, std::int64_t)
        {
            const bool want_mass = mass_out->element_count() > 0;
            if (want_mass) {
                return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaDerivativesMass,
                    ext.element_count() > 0, false,
                    { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a,
                        cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv,
                        cu::BatchArray::mass_matrix },
                    [](const auto& dm, auto& b, cudaStream_t st) {
                        cu::rnea_derivatives(dm, b, true, st);
                    });
            }
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaDerivatives,
                ext.element_count() > 0, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a, cu::BatchArray::dtau_dq,
                    cu::BatchArray::dtau_dv },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_derivatives(dm, b, st); });
        }

        template <class T>
        ffi::Error rnea_deriv_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> dtau_dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> dtau_dv, ffi::ResultBuffer<ffi_dtype_v<T>> mass_out,
            std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const bool want_mass = mass_out->element_count() > 0;
            if (want_mass) {
                return cuda_execute_op<T>(
                    s, dev, leading_batch(q), mh, kOpRneaDerivativesMass, ext_p != nullptr, false,
                    { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a,
                        cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv,
                        cu::BatchArray::mass_matrix },
                    [](const auto& dm, auto& b, cudaStream_t st) {
                        cu::rnea_derivatives(dm, b, true, st);
                    },
                    [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                        binder.bind_input(cu::BatchArray::q, q.typed_data());
                        binder.bind_input(cu::BatchArray::v, v.typed_data());
                        binder.bind_input(cu::BatchArray::a, a.typed_data());
                        binder.bind_input(cu::BatchArray::external_forces, ext_p);
                        binder.bind_output(cu::BatchArray::dtau_dq, dtau_dq->typed_data());
                        binder.bind_output(cu::BatchArray::dtau_dv, dtau_dv->typed_data());
                        binder.bind_output(cu::BatchArray::mass_matrix, mass_out->typed_data());
                        cu::rnea_derivatives(dm, b, true, st);
                    });
            }
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaDerivatives, ext_p != nullptr, false,
                { cu::BatchArray::q, cu::BatchArray::v, cu::BatchArray::a, cu::BatchArray::dtau_dq,
                    cu::BatchArray::dtau_dv },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_derivatives(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::dtau_dq, dtau_dq->typed_data());
                    binder.bind_output(cu::BatchArray::dtau_dv, dtau_dv->typed_data());
                    cu::rnea_derivatives(dm, b, st);
                });
        }

        // ---- rnea_keep & rnea_vjp_kept -------------------------------------------------------
        template <class T>
        ffi::Error rnea_keep_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaKeep,
                ext.element_count() > 0, false, { cu::BatchArray::tau },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::rnea_keep_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error rnea_keep_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> tau,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaKeep, ext_p != nullptr, false,
                { cu::BatchArray::tau },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::rnea_keep_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                    cu::detail::rnea_keep_state(dm, b, kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error rnea_vjp_kept_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaVjpKept,
                ext.element_count() > 0, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::rnea_keep_state(dm, b, ktmp, st);
                    cu::detail::rnea_vjp_from_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error rnea_vjp_kept_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> tau_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaVjpKept, ext_p != nullptr, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::rnea_keep_state(dm, b, ktmp, st);
                    cu::detail::rnea_vjp_from_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::tau_bar, tau_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    cu::detail::rnea_vjp_from_state(dm, b, kept.typed_data(), st);
                });
        }

        // ---- aba_keep & aba_vjp_kept ---------------------------------------------------------
        template <class T>
        ffi::Error aba_keep_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaKeep,
                ext.element_count() > 0, false, { cu::BatchArray::a },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::aba_keep_factors(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error aba_keep_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> a,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaKeep, ext_p != nullptr, false,
                { cu::BatchArray::a },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::aba_keep_factors(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_output(cu::BatchArray::a, a->typed_data());
                    cu::detail::aba_keep_factors(dm, b, kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error aba_vjp_kept_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaVjpKept,
                ext.element_count() > 0, false,
                { cu::BatchArray::a_bar, cu::BatchArray::aba_vjp_q_bar,
                    cu::BatchArray::aba_vjp_v_bar, cu::BatchArray::aba_vjp_tau_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::aba_keep_factors(dm, b, ktmp, st);
                    cu::detail::aba_vjp_from_factors(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error aba_vjp_kept_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> a_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaVjpKept, ext_p != nullptr, false,
                { cu::BatchArray::a_bar, cu::BatchArray::aba_vjp_q_bar,
                    cu::BatchArray::aba_vjp_v_bar, cu::BatchArray::aba_vjp_tau_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::aba_keep_factors(dm, b, ktmp, st);
                    cu::detail::aba_vjp_from_factors(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::a_bar, a_bar.typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_tau_bar, tau_bar->typed_data());
                    cu::detail::aba_vjp_from_factors(dm, b, kept.typed_data(), st);
                });
        }

        // ---- inverse_mass_matvec_keep & inverse_mass_matvec_vjp_kept -------------------------
        template <class T>
        ffi::Error inv_mass_matvec_keep_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvecKeep, false,
                false, { cu::BatchArray::dtau, cu::BatchArray::inverse_mass_matvec_z },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::inverse_mass_matvec_keep_factors(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_keep_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> z, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvecKeep, false, false,
                { cu::BatchArray::dtau, cu::BatchArray::inverse_mass_matvec_z },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::inverse_mass_matvec_keep_factors(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, x.typed_data());
                    binder.bind_output(cu::BatchArray::inverse_mass_matvec_z, z->typed_data());
                    cu::detail::inverse_mass_matvec_keep_factors(dm, b, kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_vjp_kept_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvecVjpKept,
                false, false,
                { cu::BatchArray::dtau, cu::BatchArray::y_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_q_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::inverse_mass_matvec_keep_factors(dm, b, ktmp, st);
                    cu::detail::inverse_mass_matvec_vjp_from_factors(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_vjp_kept_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> y_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvecVjpKept, false, false,
                { cu::BatchArray::dtau, cu::BatchArray::y_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_q_bar,
                    cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::inverse_mass_matvec_keep_factors(dm, b, ktmp, st);
                    cu::detail::inverse_mass_matvec_vjp_from_factors(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, x.typed_data());
                    binder.bind_input(cu::BatchArray::y_bar, y_bar.typed_data());
                    binder.bind_output(
                        cu::BatchArray::inverse_mass_matvec_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(
                        cu::BatchArray::inverse_mass_matvec_vjp_x_bar, x_bar->typed_data());
                    cu::detail::inverse_mass_matvec_vjp_from_factors(dm, b, kept.typed_data(), st);
                });
        }

        // ---- fused val+jvp (single-pass forward-mode JVP returning primal + tangent) ---------
        template <class T>
        ffi::Error rnea_val_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpRneaJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da, cu::BatchArray::tau,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_jvp(dm, b, st); });
        }

        template <class T>
        ffi::Error rnea_val_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau, ffi::ResultBuffer<ffi_dtype_v<T>> dtau,
            std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpRneaJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da, cu::BatchArray::tau,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::rnea_jvp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dtau->typed_data());
                    cu::rnea_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error aba_val_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpAbaJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau, cu::BatchArray::a,
                    cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_jvp(dm, b, st); });
        }

        template <class T>
        ffi::Error aba_val_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> tau,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> dtau,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>> a,
            ffi::ResultBuffer<ffi_dtype_v<T>> da, std::int64_t mh, std::int64_t)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpAbaJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau, cu::BatchArray::a,
                    cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) { cu::aba_jvp(dm, b, st); },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    binder.bind_output(cu::BatchArray::a, a->typed_data());
                    binder.bind_output(cu::BatchArray::aba_jvp_da, da->typed_data());
                    cu::aba_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error step_val_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t, double dt)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpStepJvp,
                ext.element_count() > 0, dext.element_count() > 0,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* dqn = b.scratch_device(2, n * nv);
                    T* dvn = b.scratch_device(3, n * nv);
                    cu::step_jvp(dm, b, static_cast<T>(dt), qn, vn, dqn, dvn, st);
                });
        }

        template <class T>
        ffi::Error step_val_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, ffi::ResultBuffer<ffi_dtype_v<T>> v_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, ffi::ResultBuffer<ffi_dtype_v<T>> dv_next,
            std::int64_t mh, std::int64_t, double dt)
        {
            const T* ext_p = opt_cuda_ptr<T>(ext);
            const T* dext_p = opt_cuda_ptr<T>(dext);
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpStepJvp, ext_p != nullptr, dext_p != nullptr,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::dtau },
                [dt](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t n = static_cast<std::size_t>(b.batch_size());
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* qn = b.scratch_device(0, n * dm.host_model().nq());
                    T* vn = b.scratch_device(1, n * nv);
                    T* dqn = b.scratch_device(2, n * nv);
                    T* dvn = b.scratch_device(3, n * nv);
                    cu::step_jvp(dm, b, static_cast<T>(dt), qn, vn, dqn, dvn, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, ext_p);
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    binder.bind_input(cu::BatchArray::external_force_tangents, dext_p);
                    cu::step_jvp(dm, b, static_cast<T>(dt), q_next->typed_data(),
                        v_next->typed_data(), dq_next->typed_data(), dv_next->typed_data(), st);
                });
        }

        // ---- FFI symbol definitions ----------------------------------------------------------
        // ---- Fused val+JVP & saved-state VJP for secondary dynamics ops ----------------------
        template <class T>
        ffi::Error mass_matvec_val_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpMassMatvecJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::da, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error mass_matvec_val_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> y, ffi::ResultBuffer<ffi_dtype_v<T>> dy,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpMassMatvecJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::da, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::mass_matvec_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy->typed_data());
                    cu::detail::mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_val_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpInvMassMatvecJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::dtau, cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error inv_mass_matvec_val_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> z, ffi::ResultBuffer<ffi_dtype_v<T>> dz,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpInvMassMatvecJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dtau, cu::BatchArray::aba_jvp_da },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dx.typed_data());
                    binder.bind_output(cu::BatchArray::a, z->typed_data());
                    binder.bind_output(cu::BatchArray::aba_jvp_da, dz->typed_data());
                    cu::detail::inverse_mass_matvec_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_keep_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffectsKeep,
                false, false, { cu::BatchArray::tau },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::nonlinear_effects_keep_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error nl_keep_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffectsKeep, false, false,
                { cu::BatchArray::tau },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::nonlinear_effects_keep_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::tau, h->typed_data());
                    cu::detail::nonlinear_effects_keep_state(dm, b, kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error nl_vjp_kept_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffectsVjpKept,
                false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::nonlinear_effects_keep_state(dm, b, ktmp, st);
                    cu::detail::nonlinear_effects_vjp_from_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error nl_vjp_kept_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffectsVjpKept, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar,
                    cu::BatchArray::rnea_vjp_v_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::nonlinear_effects_keep_state(dm, b, ktmp, st);
                    cu::detail::nonlinear_effects_vjp_from_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, h_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::detail::nonlinear_effects_vjp_from_state(dm, b, kept.typed_data(), st);
                });
        }

        template <class T>
        ffi::Error nl_val_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpNonlinearEffectsJvp,
                false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error nl_val_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> h,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpNonlinearEffectsJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::nonlinear_effects_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_output(cu::BatchArray::tau, h->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dh->typed_data());
                    cu::nonlinear_effects_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_keep_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravityKeep, false,
                false, { cu::BatchArray::tau }, [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::generalized_gravity_keep_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error gg_keep_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> g, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravityKeep, false, false,
                { cu::BatchArray::tau },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::generalized_gravity_keep_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::tau, g->typed_data());
                    cu::detail::generalized_gravity_keep_state(dm, b, kept->typed_data(), st);
                });
        }

        template <class T>
        ffi::Error gg_vjp_kept_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravityVjpKept, false,
                false, { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::generalized_gravity_keep_state(dm, b, ktmp, st);
                    cu::detail::generalized_gravity_vjp_from_state(dm, b, ktmp, st);
                });
        }

        template <class T>
        ffi::Error gg_vjp_kept_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> g_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, std::int64_t mh, std::int64_t)
        {
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravityVjpKept, false, false,
                { cu::BatchArray::tau_bar, cu::BatchArray::rnea_vjp_q_bar },
                [kept_n](const auto& dm, auto& b, cudaStream_t st) {
                    T* ktmp = b.scratch_device(0, kept_n);
                    cu::detail::generalized_gravity_keep_state(dm, b, ktmp, st);
                    cu::detail::generalized_gravity_vjp_from_state(dm, b, ktmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, g_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::detail::generalized_gravity_vjp_from_state(dm, b, kept.typed_data(), st);
                });
        }

        template <class T>
        ffi::Error gg_val_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpGenGravityJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error gg_val_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> g,
            ffi::ResultBuffer<ffi_dtype_v<T>> dg, std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpGenGravityJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    cu::generalized_gravity_jvp(dm, b, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_output(cu::BatchArray::tau, g->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dg->typed_data());
                    cu::generalized_gravity_jvp(dm, b, st);
                });
        }

        template <class T>
        ffi::Error cmat_val_jvp_init(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh, std::int64_t)
        {
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, kOpCoriolisMatrixJvp, false,
                false, { cu::BatchArray::dq, cu::BatchArray::dv },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* tmp
                        = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()) * nv * nv);
                    cu::coriolis_matrix_jvp(dm, b, static_cast<T*>(nullptr), tmp, st);
                });
        }

        template <class T>
        ffi::Error cmat_val_jvp_exec(cudaStream_t s, std::int32_t dev,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> C, ffi::ResultBuffer<ffi_dtype_v<T>> dC,
            std::int64_t mh, std::int64_t)
        {
            return cuda_execute_op<T>(
                s, dev, leading_batch(q), mh, kOpCoriolisMatrixJvp, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    const std::size_t nv = static_cast<std::size_t>(dm.host_model().nv());
                    T* tmp
                        = b.scratch_device(0, static_cast<std::size_t>(b.batch_size()) * nv * nv);
                    cu::coriolis_matrix_jvp(dm, b, static_cast<T*>(nullptr), tmp, st);
                },
                [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::coriolis_matrix_jvp(dm, b, C->typed_data(), dC->typed_data(), st);
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_val_jvp_init(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t mh,
            std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecJvp : kOpCoriolisMatvecJvp;
            return cuda_initialize_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                [](const auto& dm, auto& b, cudaStream_t st) {
                    if constexpr (Transpose) {
                        cu::coriolis_transpose_matvec_jvp(dm, b, st);
                    } else {
                        cu::coriolis_matvec_jvp(dm, b, st);
                    }
                });
        }

        template <class T, bool Transpose>
        ffi::Error cmv_val_jvp_exec(cudaStream_t s, std::int32_t dev, ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> y,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t mh, std::int64_t)
        {
            constexpr auto bit = Transpose ? kOpCoriolisTMatvecJvp : kOpCoriolisMatvecJvp;
            auto run = [](const auto& dm, auto& b, cudaStream_t st) {
                if constexpr (Transpose) {
                    cu::coriolis_transpose_matvec_jvp(dm, b, st);
                } else {
                    cu::coriolis_matvec_jvp(dm, b, st);
                }
            };
            return cuda_execute_op<T>(s, dev, leading_batch(q), mh, bit, false, false,
                { cu::BatchArray::dq, cu::BatchArray::dv, cu::BatchArray::da,
                    cu::BatchArray::rnea_jvp_dtau },
                run, [&](const auto& dm, auto& b, auto& binder, cudaStream_t st) {
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy->typed_data());
                    run(dm, b, st);
                });
        }

#define ARTICULUS_CUDA_DYN_ATTRS_false                                                             \
    .Attr<std::int64_t>("model_handle").Attr<std::int64_t>("threads")
#define ARTICULUS_CUDA_DYN_ATTRS_true                                                              \
    .Attr<std::int64_t>("model_handle").Attr<std::int64_t>("threads").Attr<double>("dt")

#define ARTICULUS_DEF_CUDA_DYN(SYM, INIT_FN, EXEC_FN, NARGS, NRETS, HAS_DT)                        \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_init_f32, INIT_FN<float>,                                  \
        ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()                                         \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F32)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F32) ARTICULUS_CUDA_DYN_ATTRS_##HAS_DT);            \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_exec_f32, EXEC_FN<float>,                                  \
        ffi::Ffi::Bind<ffi::ExecutionStage::kExecute>()                                            \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F32)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F32) ARTICULUS_CUDA_DYN_ATTRS_##HAS_DT,             \
        { ffi::Traits::kCmdBufferCompatible });                                                    \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_init_f64, INIT_FN<double>,                                 \
        ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()                                         \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F64)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F64) ARTICULUS_CUDA_DYN_ATTRS_##HAS_DT);            \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_exec_f64, EXEC_FN<double>,                                 \
        ffi::Ffi::Bind<ffi::ExecutionStage::kExecute>()                                            \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F64)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F64) ARTICULUS_CUDA_DYN_ATTRS_##HAS_DT,             \
        { ffi::Traits::kCmdBufferCompatible })

        ARTICULUS_DEF_CUDA_DYN(rnea_cu, rnea_init, rnea_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(rnea_keep_cu, rnea_keep_init, rnea_keep_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(rnea_jvp_cu, rnea_jvp_init, rnea_jvp_exec, 8, 1, false);
        ARTICULUS_DEF_CUDA_DYN(rnea_val_jvp_cu, rnea_val_jvp_init, rnea_val_jvp_exec, 8, 2, false);
        ARTICULUS_DEF_CUDA_DYN(rnea_vjp_cu, rnea_vjp_init, rnea_vjp_exec, 5, 3, false);
        ARTICULUS_DEF_CUDA_DYN(
            rnea_vjp_kept_cu, rnea_vjp_kept_init, rnea_vjp_kept_exec, 6, 3, false);

        ARTICULUS_DEF_CUDA_DYN(aba_cu, aba_init, aba_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(aba_keep_cu, aba_keep_init, aba_keep_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(aba_jvp_cu, aba_jvp_init, aba_jvp_exec, 8, 1, false);
        ARTICULUS_DEF_CUDA_DYN(aba_val_jvp_cu, aba_val_jvp_init, aba_val_jvp_exec, 8, 2, false);
        ARTICULUS_DEF_CUDA_DYN(aba_vjp_cu, aba_vjp_init, aba_vjp_exec, 5, 3, false);
        ARTICULUS_DEF_CUDA_DYN(aba_vjp_kept_cu, aba_vjp_kept_init, aba_vjp_kept_exec, 6, 3, false);

        ARTICULUS_DEF_CUDA_DYN(fwd_vel_cu, forward_vel_init, forward_vel_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(crba_cu, crba_init, crba_exec, 1, 1, false);
        ARTICULUS_DEF_CUDA_DYN(
            minv_cu, inverse_mass_matrix_init, inverse_mass_matrix_exec, 1, 1, false);

        ARTICULUS_DEF_CUDA_DYN(mmv_cu, mass_matvec_init, mass_matvec_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(mmv_jvp_cu, mass_matvec_jvp_init, mass_matvec_jvp_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(
            mmv_val_jvp_cu, mass_matvec_val_jvp_init, mass_matvec_val_jvp_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(mmv_vjp_cu, mass_matvec_vjp_init, mass_matvec_vjp_exec, 3, 2, false);

        ARTICULUS_DEF_CUDA_DYN(immv_cu, inv_mass_matvec_init, inv_mass_matvec_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(
            immv_keep_cu, inv_mass_matvec_keep_init, inv_mass_matvec_keep_exec, 2, 2, false);
        ARTICULUS_DEF_CUDA_DYN(
            immv_jvp_cu, inv_mass_matvec_jvp_init, inv_mass_matvec_jvp_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(immv_val_jvp_cu, inv_mass_matvec_val_jvp_init,
            inv_mass_matvec_val_jvp_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(
            immv_vjp_cu, inv_mass_matvec_vjp_init, inv_mass_matvec_vjp_exec, 3, 2, false);
        ARTICULUS_DEF_CUDA_DYN(immv_vjp_kept_cu, inv_mass_matvec_vjp_kept_init,
            inv_mass_matvec_vjp_kept_exec, 4, 2, false);

        ARTICULUS_DEF_CUDA_DYN(step_cu, step_init, step_exec, 4, 2, true);
        ARTICULUS_DEF_CUDA_DYN(step_keep_cu, step_keep_init, step_keep_exec, 4, 3, true);
        ARTICULUS_DEF_CUDA_DYN(step_jvp_cu, step_jvp_init, step_jvp_exec, 8, 2, true);
        ARTICULUS_DEF_CUDA_DYN(step_val_jvp_cu, step_val_jvp_init, step_val_jvp_exec, 8, 4, true);
        ARTICULUS_DEF_CUDA_DYN(step_vjp_cu, step_vjp_init, step_vjp_exec, 7, 3, true);
        ARTICULUS_DEF_CUDA_DYN(
            step_vjp_kept_cu, step_vjp_kept_init, step_vjp_kept_exec, 8, 3, true);

        ARTICULUS_DEF_CUDA_DYN(nl_cu, nl_init, nl_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(nl_keep_cu, nl_keep_init, nl_keep_exec, 2, 2, false);
        ARTICULUS_DEF_CUDA_DYN(nl_jvp_cu, nl_jvp_init, nl_jvp_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(nl_val_jvp_cu, nl_val_jvp_init, nl_val_jvp_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(nl_vjp_cu, nl_vjp_init, nl_vjp_exec, 3, 2, false);
        ARTICULUS_DEF_CUDA_DYN(nl_vjp_kept_cu, nl_vjp_kept_init, nl_vjp_kept_exec, 4, 2, false);

        ARTICULUS_DEF_CUDA_DYN(gg_cu, gg_init, gg_exec, 1, 1, false);
        ARTICULUS_DEF_CUDA_DYN(gg_keep_cu, gg_keep_init, gg_keep_exec, 1, 2, false);
        ARTICULUS_DEF_CUDA_DYN(gg_jvp_cu, gg_jvp_init, gg_jvp_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(gg_val_jvp_cu, gg_val_jvp_init, gg_val_jvp_exec, 2, 2, false);
        ARTICULUS_DEF_CUDA_DYN(gg_vjp_cu, gg_vjp_init, gg_vjp_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(gg_vjp_kept_cu, gg_vjp_kept_init, gg_vjp_kept_exec, 3, 1, false);

        ARTICULUS_DEF_CUDA_DYN(cmat_cu, cmat_init, cmat_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(cmat_jvp_cu, cmat_jvp_init, cmat_jvp_exec, 4, 1, false);
        ARTICULUS_DEF_CUDA_DYN(cmat_val_jvp_cu, cmat_val_jvp_init, cmat_val_jvp_exec, 4, 2, false);
        ARTICULUS_DEF_CUDA_DYN(cmat_vjp_cu, cmat_vjp_init, cmat_vjp_exec, 3, 2, false);

        template <class T> auto cmv0_init = cmv_init<T, false>;
        template <class T> auto cmv0_exec = cmv_exec<T, false>;
        template <class T> auto cmv0_jvp_init = cmv_jvp_init<T, false>;
        template <class T> auto cmv0_jvp_exec = cmv_jvp_exec<T, false>;
        template <class T> auto cmv0_val_jvp_init = cmv_val_jvp_init<T, false>;
        template <class T> auto cmv0_val_jvp_exec = cmv_val_jvp_exec<T, false>;
        template <class T> auto cmv0_vjp_init = cmv_vjp_init<T, false>;
        template <class T> auto cmv0_vjp_exec = cmv_vjp_exec<T, false>;

        template <class T> auto cmv1_init = cmv_init<T, true>;
        template <class T> auto cmv1_exec = cmv_exec<T, true>;
        template <class T> auto cmv1_jvp_init = cmv_jvp_init<T, true>;
        template <class T> auto cmv1_jvp_exec = cmv_jvp_exec<T, true>;
        template <class T> auto cmv1_val_jvp_init = cmv_val_jvp_init<T, true>;
        template <class T> auto cmv1_val_jvp_exec = cmv_val_jvp_exec<T, true>;
        template <class T> auto cmv1_vjp_init = cmv_vjp_init<T, true>;
        template <class T> auto cmv1_vjp_exec = cmv_vjp_exec<T, true>;

        ARTICULUS_DEF_CUDA_DYN(cmv_cu, cmv0_init, cmv0_exec, 3, 1, false);
        ARTICULUS_DEF_CUDA_DYN(cmv_jvp_cu, cmv0_jvp_init, cmv0_jvp_exec, 6, 1, false);
        ARTICULUS_DEF_CUDA_DYN(cmv_val_jvp_cu, cmv0_val_jvp_init, cmv0_val_jvp_exec, 6, 2, false);
        ARTICULUS_DEF_CUDA_DYN(cmv_vjp_cu, cmv0_vjp_init, cmv0_vjp_exec, 4, 3, false);

        ARTICULUS_DEF_CUDA_DYN(ctmv_cu, cmv1_init, cmv1_exec, 3, 1, false);
        ARTICULUS_DEF_CUDA_DYN(ctmv_jvp_cu, cmv1_jvp_init, cmv1_jvp_exec, 6, 1, false);
        ARTICULUS_DEF_CUDA_DYN(ctmv_val_jvp_cu, cmv1_val_jvp_init, cmv1_val_jvp_exec, 6, 2, false);
        ARTICULUS_DEF_CUDA_DYN(ctmv_vjp_cu, cmv1_vjp_init, cmv1_vjp_exec, 4, 3, false);

        ARTICULUS_DEF_CUDA_DYN(pe_cu, pe_init, pe_exec, 1, 1, false);
        ARTICULUS_DEF_CUDA_DYN(pe_grad_cu, pe_grad_init, pe_grad_exec, 1, 2, false);
        ARTICULUS_DEF_CUDA_DYN(ke_cu, ke_init, ke_exec, 2, 1, false);
        ARTICULUS_DEF_CUDA_DYN(ke_grad_cu, ke_grad_init, ke_grad_exec, 2, 3, false);

        ARTICULUS_DEF_CUDA_DYN(aba_deriv_cu, aba_deriv_init, aba_deriv_exec, 4, 4, false);
        ARTICULUS_DEF_CUDA_DYN(rnea_deriv_cu, rnea_deriv_init, rnea_deriv_exec, 4, 3, false);

#undef ARTICULUS_DEF_CUDA_DYN

    } // namespace

    void register_jax_ffi_cuda_dynamics(nb::dict& targets)
    {
#define REG(NAME, SYM)                                                                             \
    targets["articulus." NAME ".f32"] = make_ffi_bundle(SYM##_init_f32, SYM##_exec_f32);           \
    targets["articulus." NAME ".f64"] = make_ffi_bundle(SYM##_init_f64, SYM##_exec_f64)

        REG("rnea", rnea_cu);
        REG("rnea_keep", rnea_keep_cu);
        REG("rnea_jvp", rnea_jvp_cu);
        REG("rnea_val_jvp", rnea_val_jvp_cu);
        REG("rnea_vjp", rnea_vjp_cu);
        REG("rnea_vjp_kept", rnea_vjp_kept_cu);
        REG("aba", aba_cu);
        REG("aba_keep", aba_keep_cu);
        REG("aba_jvp", aba_jvp_cu);
        REG("aba_val_jvp", aba_val_jvp_cu);
        REG("aba_vjp", aba_vjp_cu);
        REG("aba_vjp_kept", aba_vjp_kept_cu);
        REG("forward_velocities", fwd_vel_cu);
        REG("crba", crba_cu);
        REG("inverse_mass_matrix", minv_cu);
        REG("mass_matvec", mmv_cu);
        REG("mass_matvec_jvp", mmv_jvp_cu);
        REG("mass_matvec_val_jvp", mmv_val_jvp_cu);
        REG("mass_matvec_vjp", mmv_vjp_cu);
        REG("inverse_mass_matvec", immv_cu);
        REG("inverse_mass_matvec_keep", immv_keep_cu);
        REG("inverse_mass_matvec_jvp", immv_jvp_cu);
        REG("inverse_mass_matvec_val_jvp", immv_val_jvp_cu);
        REG("inverse_mass_matvec_vjp", immv_vjp_cu);
        REG("inverse_mass_matvec_vjp_kept", immv_vjp_kept_cu);
        REG("step", step_cu);
        REG("step_keep", step_keep_cu);
        REG("step_jvp", step_jvp_cu);
        REG("step_val_jvp", step_val_jvp_cu);
        REG("step_vjp", step_vjp_cu);
        REG("step_vjp_kept", step_vjp_kept_cu);
        REG("nonlinear_effects", nl_cu);
        REG("nonlinear_effects_keep", nl_keep_cu);
        REG("nonlinear_effects_jvp", nl_jvp_cu);
        REG("nonlinear_effects_val_jvp", nl_val_jvp_cu);
        REG("nonlinear_effects_vjp", nl_vjp_cu);
        REG("nonlinear_effects_vjp_kept", nl_vjp_kept_cu);
        REG("generalized_gravity", gg_cu);
        REG("generalized_gravity_keep", gg_keep_cu);
        REG("generalized_gravity_jvp", gg_jvp_cu);
        REG("generalized_gravity_val_jvp", gg_val_jvp_cu);
        REG("generalized_gravity_vjp", gg_vjp_cu);
        REG("generalized_gravity_vjp_kept", gg_vjp_kept_cu);
        REG("coriolis_matrix", cmat_cu);
        REG("coriolis_matrix_jvp", cmat_jvp_cu);
        REG("coriolis_matrix_val_jvp", cmat_val_jvp_cu);
        REG("coriolis_matrix_vjp", cmat_vjp_cu);
        REG("coriolis_matvec", cmv_cu);
        REG("coriolis_matvec_jvp", cmv_jvp_cu);
        REG("coriolis_matvec_val_jvp", cmv_val_jvp_cu);
        REG("coriolis_matvec_vjp", cmv_vjp_cu);
        REG("coriolis_transpose_matvec", ctmv_cu);
        REG("coriolis_transpose_matvec_jvp", ctmv_jvp_cu);
        REG("coriolis_transpose_matvec_val_jvp", ctmv_val_jvp_cu);
        REG("coriolis_transpose_matvec_vjp", ctmv_vjp_cu);
        REG("potential_energy", pe_cu);
        REG("potential_energy_grad", pe_grad_cu);
        REG("kinetic_energy", ke_cu);
        REG("kinetic_energy_grad", ke_grad_cu);
        REG("aba_derivatives", aba_deriv_cu);
        REG("rnea_derivatives", rnea_deriv_cu);

#undef REG
    }

} // namespace articulus_py::jax_ffi
