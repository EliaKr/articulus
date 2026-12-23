#include "jax_ffi_cuda_common.hpp"

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/cuda/contacts_jvp.hpp>
#include <articulus/algorithm/cuda/contacts_vjp.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/cuda/step.hpp>

#include <cstdint>
#include <string>

namespace articulus_py::jax_ffi
{
    namespace
    {
        template <class T> using InBuf = ffi::Buffer<ffi_dtype_v<T>>;
        template <class T> using OutBuf = ffi::ResultBuffer<ffi_dtype_v<T>>;

        template <class T>
        inline void copy_guess_cuda(const InBuf<T>& guess, T* lambda_buf, std::size_t count,
            articulus::ConstraintSettings<T>& s, cudaStream_t stream)
        {
            if (guess.element_count() > 0) {
                const cudaError_t err = cudaMemcpyAsync(lambda_buf, guess.typed_data(),
                    count * sizeof(T), cudaMemcpyDeviceToDevice, stream);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("cudaMemcpyAsync guess failed: ") + cudaGetErrorString(err));
                }
                s.warm_start = true;
            } else {
                s.warm_start = false;
            }
        }

        template <class T>
        inline void get_contact_slot_and_dm(std::int64_t model_h, std::int64_t contacts_h, int dev,
            int B, std::shared_ptr<PerDeviceModel<T>>& pdm, CudaBatchSlot<T>*& slot,
            std::shared_ptr<const articulus::ContactSet<T>>& contacts, bool create)
        {
            auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
            contacts = require_handle(cuda_contact_registry<T>(), contacts_h, "CUDA contacts");
            pdm = create ? entry->get_or_create_device(dev) : entry->find_device(dev);
            if (!pdm) {
                pdm = entry->get_or_create_device(dev);
            }
            slot = create ? &pdm->get_or_create_slot(B, contacts_h, 0)
                          : pdm->find_slot(B, contacts_h, 0);
            if (slot == nullptr) {
                slot = &pdm->get_or_create_slot(B, contacts_h, 0);
            }
        }

        template <class T>
        inline void ensure_contact_slot_warm(CudaBatchSlot<T>& slot,
            const articulus::ContactSet<T>& contacts, bool need_ext, bool need_dext)
        {
            slot.ensure_contacts_attached(contacts);
            slot.ensure_ext_storage(need_ext, need_dext);
        }

        // ---- contact_acceleration ----------------------------------------------------------
        template <class T>
        ffi::Error cuda_contact_acc_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = slot->ensure_scratch(0, bm);
                if (!(slot->warmed_ops_3 & kOp3ContactAcc)) {
                    cu::contact_acceleration(pdm->device_model, slot->batch, r_tmp, stream);
                    slot->warmed_ops_3 |= kOp3ContactAcc;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, OutBuf<T> r, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                cu::contact_acceleration(pdm->device_model, slot->batch, r->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* r_tmp = slot->ensure_scratch(0, bm);
                if (group_count <= 1) {
                    T* dr_tmp = slot->ensure_scratch(1, bm);
                    if (!(slot->warmed_ops_3 & kOp3ContactAccJvp)) {
                        cu::contact_acceleration_jvp(
                            pdm->device_model, slot->batch, r_tmp, dr_tmp, stream);
                        slot->warmed_ops_3 |= kOp3ContactAccJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* dr_tmp = slot->ensure_scratch(1, bm * g);
                    T* dq_tmp = slot->ensure_scratch(2, static_cast<std::size_t>(B) * g * nv);
                    if (!(slot->warmed_ops_3 & kOp3ContactAccJvpGroup)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_da(dq_tmp);
                        cu::contact_acceleration_jvp(
                            pdm->device_model, slot->batch, tg, r_tmp, dr_tmp, stream);
                        slot->warmed_ops_3 |= kOp3ContactAccJvpGroup;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> dq, InBuf<T> dv, InBuf<T> da, OutBuf<T> dr,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = slot->ensure_scratch(0, bm);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    cu::contact_acceleration_jvp(
                        pdm->device_model, slot->batch, r_tmp, dr->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data());
                    cu::contact_acceleration_jvp(
                        pdm->device_model, slot->batch, tg, r_tmp, dr->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = slot->ensure_scratch(0, bm);
                T* rbar_tmp = slot->ensure_scratch(1, bm);
                if (!(slot->warmed_ops_3 & kOp3ContactAccVjp)) {
                    cu::contact_acceleration_vjp(
                        pdm->device_model, slot->batch, rbar_tmp, r_tmp, stream);
                    slot->warmed_ops_3 |= kOp3ContactAccVjp;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> r_bar, OutBuf<T> q_bar, OutBuf<T> v_bar,
            OutBuf<T> a_bar, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = slot->ensure_scratch(0, bm);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                cu::contact_acceleration_vjp(
                    pdm->device_model, slot->batch, r_bar.typed_data(), r_tmp, stream);
                binder.flush_deferred_outputs();
            });
        }

        // ---- contact_jacobian_transpose_matvec ---------------------------------------------
        template <class T>
        ffi::Error cuda_contact_jt_mv_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                T* y_tmp = slot->ensure_scratch(0,
                    static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                if (!(slot->warmed_ops_3 & kOp3ContactJtMv)) {
                    cu::contact_jacobian_transpose_matvec(
                        pdm->device_model, slot->batch, y_tmp, stream);
                    slot->warmed_ops_3 |= kOp3ContactJtMv;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> forces, OutBuf<T> y, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                cu::contact_jacobian_transpose_matvec(
                    pdm->device_model, slot->batch, y->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                T* y_tmp = slot->ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                if (group_count <= 1) {
                    T* dy_tmp = slot->ensure_scratch(1, static_cast<std::size_t>(B) * nv);
                    if (!(slot->warmed_ops_3 & kOp3ContactJtMvJvp)) {
                        cu::contact_jacobian_transpose_matvec_jvp(
                            pdm->device_model, slot->batch, y_tmp, dy_tmp, stream);
                        slot->warmed_ops_3 |= kOp3ContactJtMvJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* dy_tmp = slot->ensure_scratch(1, static_cast<std::size_t>(B) * g * nv);
                    T* dq_tmp = slot->ensure_scratch(2, static_cast<std::size_t>(B) * g * nv);
                    T* df_tmp = slot->ensure_scratch(3, static_cast<std::size_t>(B) * g * m);
                    if (!(slot->warmed_ops_3 & kOp3ContactJtMvJvpGroup)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp);
                        cu::contact_jacobian_transpose_matvec_jvp(
                            pdm->device_model, slot->batch, tg, df_tmp, y_tmp, dy_tmp, stream);
                        slot->warmed_ops_3 |= kOp3ContactJtMvJvpGroup;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> forces, InBuf<T> dq, InBuf<T> df, OutBuf<T> dy, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                T* y_tmp = slot->ensure_scratch(0,
                    static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::contact_force_tangents, df.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(
                        pdm->device_model, slot->batch, y_tmp, dy->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(pdm->device_model, slot->batch, tg,
                        df.typed_data(), y_tmp, dy->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* y_tmp = slot->ensure_scratch(0, bnv);
                T* ybar_tmp = slot->ensure_scratch(1, bnv);
                if (!(slot->warmed_ops_3 & kOp3ContactJtMvVjp)) {
                    cu::contact_jacobian_transpose_matvec_vjp(
                        pdm->device_model, slot->batch, ybar_tmp, y_tmp, stream);
                    slot->warmed_ops_3 |= kOp3ContactJtMvVjp;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> forces, InBuf<T> y_bar, OutBuf<T> q_bar, OutBuf<T> f_bar, std::int64_t model_h,
            std::int64_t contacts_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* y_tmp = slot->ensure_scratch(0, bnv);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                binder.bind_output(cu::BatchArray::contact_force_bar, f_bar->typed_data());
                cu::contact_jacobian_transpose_matvec_vjp(
                    pdm->device_model, slot->batch, y_bar.typed_data(), y_tmp, stream);
                binder.flush_deferred_outputs();
            });
        }

        // ---- constrained_aba ---------------------------------------------------------------
        template <class T>
        ffi::Error cuda_constrained_aba_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedAbaDir : kOp3ConstrainedAbaRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* a_tmp = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    T* lam_tmp = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(contacts->force_dimension()));
                    cu::constrained_aba(pdm->device_model, slot->batch, s, a_tmp, lam_tmp,
                        static_cast<const T*>(nullptr), stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, OutBuf<T> a,
            OutBuf<T> lam, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::constrained_aba(pdm->device_model, slot->batch, s, a->typed_data(),
                    lam->typed_data(), opt_cuda_ptr<T>(refs), stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T> dext, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(
                    *slot, *contacts, ext.element_count() > 0, dext.element_count() > 0);
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                const std::size_t bnv = static_cast<std::size_t>(B) * nv;
                const std::size_t bm = static_cast<std::size_t>(B) * m;
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit
                        = solver == 1 ? kOp3ConstrainedAbaJvpDir : kOp3ConstrainedAbaJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* da_tmp = slot->ensure_scratch(2, bnv);
                        T* dlam_tmp = slot->ensure_scratch(3, bm);
                        cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, a_tmp, lam_tmp,
                            da_tmp, dlam_tmp, static_cast<const T*>(nullptr), stream);
                        slot->warmed_ops_3 |= bit;
                    }
                } else {
                    const std::uint64_t bit = solver == 1 ? kOp3ConstrainedAbaJvpGroupDir
                                                          : kOp3ConstrainedAbaJvpGroupRec;
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* da_tmp = slot->ensure_scratch(2, bnv * g);
                    T* dlam_tmp = slot->ensure_scratch(3, bm * g);
                    T* dq_tmp = slot->ensure_scratch(4, bnv * g);
                    if (!(slot->warmed_ops_3 & bit)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_dtau(dq_tmp);
                        cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, tg, a_tmp,
                            lam_tmp, da_tmp, dlam_tmp, static_cast<const T*>(nullptr), stream);
                        slot->warmed_ops_3 |= bit;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, OutBuf<T> da, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                T* lam_tmp = slot->ensure_scratch(1, static_cast<std::size_t>(B) * m);
                copy_guess_cuda<T>(guess, lam_tmp, static_cast<std::size_t>(B) * m, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, a_tmp, lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, tg, a_tmp, lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, OutBuf<T>, OutBuf<T>,
            OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            std::int64_t group_count)
        {
            return cuda_constrained_aba_jvp_init<T>(stream, dev, q, v, tau, ext, refs, guess, dq,
                dv, dtau, dext, da, dlam, model_h, contacts_h, solver, max_iter, settings_f64,
                group_count);
        }

        template <class T>
        ffi::Error cuda_constrained_aba_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, OutBuf<T> a, OutBuf<T> lam,
            OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(
                    guess, lam->typed_data(), static_cast<std::size_t>(B) * m, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, a->typed_data(),
                        lam->typed_data(), da->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, tg, a->typed_data(),
                        lam->typed_data(), da->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedAbaVjpDir : kOp3ConstrainedAbaVjpRec;
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                const std::size_t bnv = static_cast<std::size_t>(B) * nv;
                const std::size_t bm = static_cast<std::size_t>(B) * m;
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* abar = slot->ensure_scratch(2, bnv);
                    T* lbar = slot->ensure_scratch(3, bm);
                    T* qb = slot->ensure_scratch(4, bnv);
                    T* vb = slot->ensure_scratch(5, bnv);
                    T* tb = slot->ensure_scratch(6, bnv);
                    cu::constrained_aba_vjp(pdm->device_model, slot->batch, s, abar, lbar, a_tmp,
                        lam_tmp, qb, vb, tb, static_cast<const T*>(nullptr), stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> a_bar,
            InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t nv
                    = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                T* lam_tmp = slot->ensure_scratch(1, static_cast<std::size_t>(B) * m);
                copy_guess_cuda<T>(guess, lam_tmp, static_cast<std::size_t>(B) * m, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::constrained_aba_vjp(pdm->device_model, slot->batch, s, a_bar.typed_data(),
                    opt_cuda_ptr<T>(lam_bar), a_tmp, lam_tmp, q_bar->typed_data(),
                    v_bar->typed_data(), tau_bar->typed_data(), opt_cuda_ptr<T>(refs), stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_keep_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T> kept, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedAbaKeepDir : kOp3ConstrainedAbaKeepRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* a_tmp = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    T* lam_tmp = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(contacts->force_dimension()));
                    T* ktmp
                        = slot->ensure_scratch(2, static_cast<std::size_t>(kept->element_count()));
                    cu::detail::constrained_aba_keep_factors(pdm->device_model, slot->batch, s,
                        a_tmp, lam_tmp, static_cast<const T*>(nullptr), ktmp, stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_keep_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, OutBuf<T> a,
            OutBuf<T> lam, OutBuf<T> kept, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::detail::constrained_aba_keep_factors(pdm->device_model, slot->batch, s,
                    a->typed_data(), lam->typed_data(), opt_cuda_ptr<T>(refs), kept->typed_data(),
                    stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_vjp_kept_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T> kept, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedAbaVjpKeptDir : kOp3ConstrainedAbaVjpKeptRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t nv
                        = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                    const std::size_t bnv = static_cast<std::size_t>(B) * nv;
                    const std::size_t bm = static_cast<std::size_t>(B) * m;
                    T* a_tmp = slot->ensure_scratch(0, bnv);
                    T* lam_tmp = slot->ensure_scratch(1, bm);
                    T* ktmp
                        = slot->ensure_scratch(2, static_cast<std::size_t>(kept.element_count()));
                    T* abar = slot->ensure_scratch(3, bnv);
                    T* lbar = slot->ensure_scratch(4, bm);
                    T* qb = slot->ensure_scratch(5, bnv);
                    T* vb = slot->ensure_scratch(6, bnv);
                    T* tb = slot->ensure_scratch(7, bnv);
                    cu::detail::constrained_aba_keep_factors(pdm->device_model, slot->batch, s,
                        a_tmp, lam_tmp, static_cast<const T*>(nullptr), ktmp, stream);
                    cu::detail::constrained_aba_vjp_from_factors(pdm->device_model, slot->batch, s,
                        abar, lbar, lam_tmp, qb, vb, tb, static_cast<const T*>(nullptr), ktmp,
                        stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_aba_vjp_kept_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T>, InBuf<T>,
            InBuf<T> lam, InBuf<T> kept, InBuf<T> a_bar, InBuf<T> lam_bar, OutBuf<T> q_bar,
            OutBuf<T> v_bar, OutBuf<T> tau_bar, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::detail::constrained_aba_vjp_from_factors(pdm->device_model, slot->batch, s,
                    a_bar.typed_data(), opt_cuda_ptr<T>(lam_bar), lam.typed_data(),
                    q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                    opt_cuda_ptr<T>(refs), kept.typed_data(), stream);
            });
        }

        // ---- impulse_dynamics --------------------------------------------------------------
        template <class T>
        ffi::Error cuda_impulse_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T>,
            InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit = solver == 1 ? kOp3ImpulseDir : kOp3ImpulseRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* vp_tmp = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    T* imp_tmp = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(contacts->force_dimension()));
                    cu::impulse_dynamics(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vp_tmp, imp_tmp, stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T> v,
            InBuf<T> guess, OutBuf<T> vp, OutBuf<T> imp, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, imp->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                cu::impulse_dynamics(pdm->device_model, slot->batch, static_cast<T>(restitution), s,
                    vp->typed_data(), imp->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_impulse_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit = solver == 1 ? kOp3ImpulseJvpDir : kOp3ImpulseJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* dvp_tmp = slot->ensure_scratch(2, bnv);
                        T* dimp_tmp = slot->ensure_scratch(3, bm);
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, vp_tmp, imp_tmp, dvp_tmp, dimp_tmp,
                            stream);
                        slot->warmed_ops_3 |= bit;
                    }
                } else {
                    const std::uint64_t bit
                        = solver == 1 ? kOp3ImpulseJvpGroupDir : kOp3ImpulseJvpGroupRec;
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* dvp_tmp = slot->ensure_scratch(2, bnv * g);
                    T* dimp_tmp = slot->ensure_scratch(3, bm * g);
                    T* dq_tmp = slot->ensure_scratch(4, bnv * g);
                    if (!(slot->warmed_ops_3 & bit)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp);
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, tg, vp_tmp, imp_tmp, dvp_tmp, dimp_tmp,
                            stream);
                        slot->warmed_ops_3 |= bit;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, OutBuf<T> dvp, OutBuf<T> dimp,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, imp_tmp, bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vp_tmp, imp_tmp, dvp->typed_data(),
                        dimp->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, tg, vp_tmp, imp_tmp, dvp->typed_data(),
                        dimp->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit = solver == 1 ? kOp3ImpulseVjpDir : kOp3ImpulseVjpRec;
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* vpb = slot->ensure_scratch(2, bnv);
                    T* impb = slot->ensure_scratch(3, bm);
                    T* qb = slot->ensure_scratch(4, bnv);
                    T* vb = slot->ensure_scratch(5, bnv);
                    cu::impulse_dynamics_vjp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vpb, impb, vp_tmp, imp_tmp, qb, vb, stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> vp_bar, InBuf<T> imp_bar, OutBuf<T> q_bar,
            OutBuf<T> v_bar, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, imp_tmp, bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                cu::impulse_dynamics_vjp(pdm->device_model, slot->batch,
                    static_cast<T>(restitution), s, vp_bar.typed_data(), opt_cuda_ptr<T>(imp_bar),
                    vp_tmp, imp_tmp, q_bar->typed_data(), v_bar->typed_data(), stream);
            });
        }

        // ---- constrained_step --------------------------------------------------------------
        template <class T>
        ffi::Error cuda_constrained_step_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedStepDir : kOp3ConstrainedStepRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* qn_tmp = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nq()));
                    T* vn_tmp = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    T* lam_tmp = slot->ensure_scratch(2,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(contacts->force_dimension()));
                    cu::constrained_step(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        qn_tmp, vn_tmp, lam_tmp, static_cast<const T*>(nullptr), stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, OutBuf<T> qn,
            OutBuf<T> vn, OutBuf<T> lam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::constrained_step(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                    qn->typed_data(), vn->typed_data(), lam->typed_data(), opt_cuda_ptr<T>(refs),
                    stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T> dext, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(
                    *slot, *contacts, ext.element_count() > 0, dext.element_count() > 0);
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* qn_tmp = slot->ensure_scratch(0, bnq);
                T* vn_tmp = slot->ensure_scratch(1, bnv);
                T* lam_tmp = slot->ensure_scratch(2, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit
                        = solver == 1 ? kOp3ConstrainedStepJvpDir : kOp3ConstrainedStepJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* dqn = slot->ensure_scratch(3, bnv);
                        T* dvn = slot->ensure_scratch(4, bnv);
                        T* dlam = slot->ensure_scratch(5, bm);
                        cu::constrained_step_jvp(pdm->device_model, slot->batch, s,
                            static_cast<T>(dt), qn_tmp, vn_tmp, lam_tmp, dqn, dvn, dlam,
                            static_cast<const T*>(nullptr), stream);
                        slot->warmed_ops_3 |= bit;
                    }
                } else {
                    const std::uint64_t bit = solver == 1 ? kOp3ConstrainedStepJvpGroupDir
                                                          : kOp3ConstrainedStepJvpGroupRec;
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* da_tmp = slot->ensure_scratch(3, bnv * g);
                    T* dqn = slot->ensure_scratch(4, bnv * g);
                    T* dvn = slot->ensure_scratch(5, bnv * g);
                    T* dlam = slot->ensure_scratch(6, bm * g);
                    T* dq_tmp = slot->ensure_scratch(7, bnv * g);
                    if (!(slot->warmed_ops_3 & bit)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_dtau(dq_tmp);
                        cu::constrained_step_jvp(pdm->device_model, slot->batch, s,
                            static_cast<T>(dt), tg, qn_tmp, vn_tmp, lam_tmp, da_tmp, dqn, dvn, dlam,
                            static_cast<const T*>(nullptr), stream);
                        slot->warmed_ops_3 |= bit;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* qn_tmp = slot->ensure_scratch(0, bnq);
                T* vn_tmp = slot->ensure_scratch(1, bnv);
                T* lam_tmp = slot->ensure_scratch(2, bm);
                copy_guess_cuda<T>(guess, lam_tmp, bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        qn_tmp, vn_tmp, lam_tmp, dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                } else {
                    T* da_tmp
                        = slot->ensure_scratch(3, bnv * static_cast<std::size_t>(group_count));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        tg, qn_tmp, vn_tmp, lam_tmp, da_tmp, dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedStepVjpDir : kOp3ConstrainedStepVjpRec;
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = slot->ensure_scratch(0, bm);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* vn = slot->ensure_scratch(1, bnv);
                    T* qnb = slot->ensure_scratch(2, bnv);
                    T* vnb = slot->ensure_scratch(3, bnv);
                    T* lb = slot->ensure_scratch(4, bm);
                    T* qb = slot->ensure_scratch(5, bnv);
                    T* vb = slot->ensure_scratch(6, bnv);
                    T* tb = slot->ensure_scratch(7, bnv);
                    cu::constrained_step_vjp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        vn, qnb, vnb, lb, lam_tmp, qb, vb, tb, static_cast<const T*>(nullptr),
                        stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> vn,
            InBuf<T> qn_bar, InBuf<T> vn_bar, InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar,
            OutBuf<T> tau_bar, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = slot->ensure_scratch(0, bm);
                copy_guess_cuda<T>(guess, lam_tmp, bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::constrained_step_vjp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                    vn.typed_data(), opt_cuda_ptr<T>(qn_bar), opt_cuda_ptr<T>(vn_bar),
                    opt_cuda_ptr<T>(lam_bar), lam_tmp, q_bar->typed_data(), v_bar->typed_data(),
                    tau_bar->typed_data(), opt_cuda_ptr<T>(refs), stream);
            });
        }

        // ---- Fused val+JVP & kept-factor VJP for remaining CUDA contact ops ----------------
        template <class T>
        ffi::Error cuda_contact_acc_val_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit
                    = group_count > 1 ? kOp3ContactAccJvpGroup : kOp3ContactAccJvp;
                if (!(slot->warmed_ops_3 & bit)) {
                    const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                    const std::size_t nv
                        = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* r_tmp = slot->ensure_scratch(0, static_cast<std::size_t>(B) * m);
                    T* dr_tmp = slot->ensure_scratch(
                        1, static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count) * m);
                    if (group_count <= 1) {
                        cu::contact_acceleration_jvp(
                            pdm->device_model, slot->batch, r_tmp, dr_tmp, stream);
                    } else {
                        T* ztan = slot->ensure_scratch(2,
                            static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count)
                                * nv);
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(ztan)
                                      .with_dv(ztan)
                                      .with_da(ztan);
                        cu::contact_acceleration_jvp(
                            pdm->device_model, slot->batch, tg, r_tmp, dr_tmp, stream);
                    }
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_acc_val_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> dq, InBuf<T> dv, InBuf<T> da, OutBuf<T> r,
            OutBuf<T> dr, std::int64_t model_h, std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    cu::contact_acceleration_jvp(
                        pdm->device_model, slot->batch, r->typed_data(), dr->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data());
                    cu::contact_acceleration_jvp(pdm->device_model, slot->batch, tg,
                        r->typed_data(), dr->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit
                    = group_count > 1 ? kOp3ContactJtMvJvpGroup : kOp3ContactJtMvJvp;
                if (!(slot->warmed_ops_3 & bit)) {
                    const std::size_t nv
                        = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                    T* y_tmp = slot->ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                    T* dy_tmp = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count) * nv);
                    if (group_count <= 1) {
                        cu::contact_jacobian_transpose_matvec_jvp(
                            pdm->device_model, slot->batch, y_tmp, dy_tmp, stream);
                    } else {
                        T* zdq = slot->ensure_scratch(2,
                            static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count)
                                * nv);
                        T* zdf = slot->ensure_scratch(3,
                            static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count)
                                * m);
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(zdq);
                        cu::contact_jacobian_transpose_matvec_jvp(
                            pdm->device_model, slot->batch, tg, zdf, y_tmp, dy_tmp, stream);
                    }
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_contact_jt_mv_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> forces, InBuf<T> dq, InBuf<T> df, OutBuf<T> y, OutBuf<T> dy,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::contact_force_tangents, df.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(
                        pdm->device_model, slot->batch, y->typed_data(), dy->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(pdm->device_model, slot->batch, tg,
                        df.typed_data(), y->typed_data(), dy->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_val_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit = group_count > 1
                    ? (solver == 1 ? kOp3ImpulseJvpGroupDir : kOp3ImpulseJvpGroupRec)
                    : (solver == 1 ? kOp3ImpulseJvpDir : kOp3ImpulseJvpRec);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t nv
                        = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                    const std::size_t bnv = static_cast<std::size_t>(B) * nv;
                    const std::size_t bm = static_cast<std::size_t>(B) * m;
                    T* vp_tmp = slot->ensure_scratch(0, bnv);
                    T* imp_tmp = slot->ensure_scratch(1, bm);
                    T* dvp_tmp
                        = slot->ensure_scratch(2, bnv * static_cast<std::size_t>(group_count));
                    T* dimp_tmp
                        = slot->ensure_scratch(3, bm * static_cast<std::size_t>(group_count));
                    if (group_count <= 1) {
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, vp_tmp, imp_tmp, dvp_tmp, dimp_tmp,
                            stream);
                    } else {
                        T* ztan
                            = slot->ensure_scratch(4, bnv * static_cast<std::size_t>(group_count));
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(ztan)
                                      .with_dv(ztan);
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, tg, vp_tmp, imp_tmp, dvp_tmp, dimp_tmp,
                            stream);
                    }
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_val_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, OutBuf<T> vp, OutBuf<T> imp,
            OutBuf<T> dvp, OutBuf<T> dimp, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double restitution, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, imp->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vp->typed_data(), imp->typed_data(),
                        dvp->typed_data(), dimp->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, tg, vp->typed_data(), imp->typed_data(),
                        dvp->typed_data(), dimp->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_keep_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T> kept, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit = solver == 1 ? kOp4ImpulseKeepDir : kOp4ImpulseKeepRec;
                if (!(slot->warmed_ops_4 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* vp_tmp = slot->ensure_scratch(0, bnv);
                    T* imp_tmp = slot->ensure_scratch(1, bm);
                    T* ktmp
                        = slot->ensure_scratch(2, static_cast<std::size_t>(kept->element_count()));
                    cu::detail::impulse_dynamics_keep_factors(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vp_tmp, imp_tmp, ktmp, stream);
                    slot->warmed_ops_4 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_keep_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, OutBuf<T> vp, OutBuf<T> imp, OutBuf<T> kept,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, imp->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                cu::detail::impulse_dynamics_keep_factors(pdm->device_model, slot->batch,
                    static_cast<T>(restitution), s, vp->typed_data(), imp->typed_data(),
                    kept->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_impulse_vjp_kept_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T> kept, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, false, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp4ImpulseVjpKeptDir : kOp4ImpulseVjpKeptRec;
                if (!(slot->warmed_ops_4 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* vp_tmp = slot->ensure_scratch(0, bnv);
                    T* imp_tmp = slot->ensure_scratch(1, bm);
                    T* ktmp
                        = slot->ensure_scratch(2, static_cast<std::size_t>(kept.element_count()));
                    T* vpbar = slot->ensure_scratch(3, bnv);
                    T* ibar = slot->ensure_scratch(4, bm);
                    T* qb = slot->ensure_scratch(5, bnv);
                    T* vb = slot->ensure_scratch(6, bnv);
                    cu::detail::impulse_dynamics_keep_factors(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vp_tmp, imp_tmp, ktmp, stream);
                    cu::detail::impulse_dynamics_vjp_from_factors(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vpbar, ibar, imp_tmp, qb, vb, ktmp, stream);
                    slot->warmed_ops_4 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_impulse_vjp_kept_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T>, InBuf<T> imp, InBuf<T> kept, InBuf<T> vp_bar, InBuf<T> imp_bar,
            OutBuf<T> q_bar, OutBuf<T> v_bar, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double restitution)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                cu::detail::impulse_dynamics_vjp_from_factors(pdm->device_model, slot->batch,
                    static_cast<T>(restitution), s, vp_bar.typed_data(), opt_cuda_ptr<T>(imp_bar),
                    imp.typed_data(), q_bar->typed_data(), v_bar->typed_data(), kept.typed_data(),
                    stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T> dext, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(
                    *slot, *contacts, ext.element_count() > 0, dext.element_count() > 0);
                const std::uint64_t bit = group_count > 1
                    ? (solver == 1 ? kOp3ConstrainedStepJvpGroupDir
                                   : kOp3ConstrainedStepJvpGroupRec)
                    : (solver == 1 ? kOp3ConstrainedStepJvpDir : kOp3ConstrainedStepJvpRec);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t bnq = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* qn_tmp = slot->ensure_scratch(0, bnq);
                    T* vn_tmp = slot->ensure_scratch(1, bnv);
                    T* lam_tmp = slot->ensure_scratch(2, bm);
                    T* dqn_tmp
                        = slot->ensure_scratch(3, bnv * static_cast<std::size_t>(group_count));
                    T* dvn_tmp
                        = slot->ensure_scratch(4, bnv * static_cast<std::size_t>(group_count));
                    T* dlam_tmp
                        = slot->ensure_scratch(5, bm * static_cast<std::size_t>(group_count));
                    if (group_count <= 1) {
                        cu::constrained_step_jvp(pdm->device_model, slot->batch, s,
                            static_cast<T>(dt), qn_tmp, vn_tmp, lam_tmp, dqn_tmp, dvn_tmp, dlam_tmp,
                            static_cast<const T*>(nullptr), stream);
                    } else {
                        T* ztan
                            = slot->ensure_scratch(6, bnv * static_cast<std::size_t>(group_count));
                        T* da_tmp
                            = slot->ensure_scratch(7, bnv * static_cast<std::size_t>(group_count));
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(ztan)
                                      .with_dv(ztan)
                                      .with_dtau(ztan);
                        cu::constrained_step_jvp(pdm->device_model, slot->batch, s,
                            static_cast<T>(dt), tg, qn_tmp, vn_tmp, lam_tmp, da_tmp, dqn_tmp,
                            dvn_tmp, dlam_tmp, static_cast<const T*>(nullptr), stream);
                    }
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, OutBuf<T> qn, OutBuf<T> vn,
            OutBuf<T> lam, OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::dtau, dtau.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        qn->typed_data(), vn->typed_data(), lam->typed_data(), dqn->typed_data(),
                        dvn->typed_data(), dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                } else {
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* da_tmp
                        = slot->ensure_scratch(0, bnv * static_cast<std::size_t>(group_count));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        tg, qn->typed_data(), vn->typed_data(), lam->typed_data(), da_tmp,
                        dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_keep_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T> kept, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp4ConstrainedStepKeepDir : kOp4ConstrainedStepKeepRec;
                if (!(slot->warmed_ops_4 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t bnq = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* qn_tmp = slot->ensure_scratch(0, bnq);
                    T* vn_tmp = slot->ensure_scratch(1, bnv);
                    T* lam_tmp = slot->ensure_scratch(2, bm);
                    T* ktmp
                        = slot->ensure_scratch(3, static_cast<std::size_t>(kept->element_count()));
                    cu::detail::constrained_step_keep_factors(pdm->device_model, slot->batch, s,
                        static_cast<T>(dt), qn_tmp, vn_tmp, lam_tmp, static_cast<const T*>(nullptr),
                        ktmp, stream);
                    slot->warmed_ops_4 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_keep_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam, OutBuf<T> kept, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::detail::constrained_step_keep_factors(pdm->device_model, slot->batch, s,
                    static_cast<T>(dt), qn->typed_data(), vn->typed_data(), lam->typed_data(),
                    opt_cuda_ptr<T>(refs), kept->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_vjp_kept_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T> kept, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                ensure_contact_slot_warm(*slot, *contacts, ext.element_count() > 0, false);
                const std::uint64_t bit
                    = solver == 1 ? kOp4ConstrainedStepVjpKeptDir : kOp4ConstrainedStepVjpKeptRec;
                if (!(slot->warmed_ops_4 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    const std::size_t bnq = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* qn_tmp = slot->ensure_scratch(0, bnq);
                    T* vn_tmp = slot->ensure_scratch(1, bnv);
                    T* lam_tmp = slot->ensure_scratch(2, bm);
                    T* ktmp
                        = slot->ensure_scratch(3, static_cast<std::size_t>(kept.element_count()));
                    T* qnbar = slot->ensure_scratch(4, bnv);
                    T* vnbar = slot->ensure_scratch(5, bnv);
                    T* lbar = slot->ensure_scratch(6, bm);
                    T* qb = slot->ensure_scratch(7, bnv);
                    T* vb = slot->ensure_scratch(8, bnv);
                    T* tb = slot->ensure_scratch(9, bnv);
                    cu::detail::constrained_step_keep_factors(pdm->device_model, slot->batch, s,
                        static_cast<T>(dt), qn_tmp, vn_tmp, lam_tmp, static_cast<const T*>(nullptr),
                        ktmp, stream);
                    cu::detail::constrained_step_vjp_from_factors(pdm->device_model, slot->batch, s,
                        static_cast<T>(dt), vn_tmp, qnbar, vnbar, lbar, lam_tmp, qb, vb, tb,
                        static_cast<const T*>(nullptr), ktmp, stream);
                    slot->warmed_ops_4 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_constrained_step_vjp_kept_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T>,
            InBuf<T> vn, InBuf<T> lam, InBuf<T> kept, InBuf<T> qn_bar, InBuf<T> vn_bar,
            InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_contact_slot_and_dm<T>(model_h, contacts_h, dev, B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::detail::constrained_step_vjp_from_factors(pdm->device_model, slot->batch, s,
                    static_cast<T>(dt), vn.typed_data(), opt_cuda_ptr<T>(qn_bar),
                    opt_cuda_ptr<T>(vn_bar), opt_cuda_ptr<T>(lam_bar), lam.typed_data(),
                    q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                    opt_cuda_ptr<T>(refs), kept.typed_data(), stream);
            });
        }

        template <class T> void register_cuda_contacts_typed(nb::dict& targets)
        {
            const std::string sfx = std::string(".") + dtype_suffix_v<T>;
            auto put = [&](const char* base, XLA_FFI_Handler* init_fn, XLA_FFI_Handler* exec_fn) {
                targets[(std::string(base) + sfx).c_str()] = make_ffi_bundle(init_fn, exec_fn);
            };

            put("articulus.contact_acceleration",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_acc_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_acc_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_acceleration_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_acc_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_acc_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_acceleration_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_acc_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_acc_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_acceleration_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_acc_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_acc_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_jt_mv",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_jt_mv_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_jt_mv_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_jt_mv_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_jt_mv_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_jt_mv_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_jt_mv_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_jt_mv_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_contact_jt_mv_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.contact_jt_mv_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_jt_mv_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .To(cuda_contact_jt_mv_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_aba_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_aba_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_aba_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_aba_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_keep_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_keep_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_aba_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(11, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_vjp_kept_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(11, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_constrained_aba_vjp_kept_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_impulse_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_impulse_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_impulse_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_impulse_val_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_keep_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_keep_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_vjp_kept_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_vjp_kept_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.impulse_dynamics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_impulse_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_step_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_step_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_step_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_constrained_step_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_keep_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_keep_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_vjp_kept_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_vjp_kept_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.constrained_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(10, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_constrained_step_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));
        }

    } // namespace

    void register_jax_ffi_cuda_contacts(nb::dict& targets)
    {
        register_cuda_contacts_typed<float>(targets);
        register_cuda_contacts_typed<double>(targets);
    }

} // namespace articulus_py::jax_ffi
