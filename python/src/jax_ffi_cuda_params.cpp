#include "jax_ffi_cuda_common.hpp"

#include <articulus/algorithm/cuda/aba.hpp>
#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/aba_vjp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/cuda/contacts_jvp.hpp>
#include <articulus/algorithm/cuda/contacts_vjp.hpp>
#include <articulus/algorithm/cuda/kinematics.hpp>
#include <articulus/algorithm/cuda/parameter_regressor.hpp>
#include <articulus/algorithm/cuda/rnea.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_vjp.hpp>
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
        inline void get_param_slot(std::int64_t model_h, std::int64_t contacts_h,
            std::uint32_t param_mask, int dev, int B, std::shared_ptr<PerDeviceModel<T>>& pdm,
            CudaBatchSlot<T>*& slot, std::shared_ptr<const articulus::ContactSet<T>>& contacts,
            bool create)
        {
            auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
            if (contacts_h != 0) {
                contacts = require_handle(cuda_contact_registry<T>(), contacts_h, "CUDA contacts");
            }
            pdm = create ? entry->get_or_create_device(dev) : entry->find_device(dev);
            if (!pdm) {
                pdm = entry->get_or_create_device(dev);
            }
            slot = create ? &pdm->get_or_create_slot(B, contacts_h, param_mask)
                          : pdm->find_slot(B, contacts_h, param_mask);
            if (slot == nullptr) {
                slot = &pdm->get_or_create_slot(B, contacts_h, param_mask);
            }
        }

        template <class T>
        inline void maybe_ext_bar_cuda(const cu::DeviceModel<T>& dm, cu::Batch<T>& batch,
            const T* q, const T* tau_bar, OutBuf<T>& ext_bar, cudaStream_t stream)
        {
            if (ext_bar->element_count() == 0) {
                return;
            }
            FfiBatchBinder<T> binder(batch, stream);
            binder.bind_input(cu::BatchArray::q, q);
            binder.bind_input(cu::BatchArray::v, tau_bar);
            cu::forward_velocities(dm, batch, stream);
            cu::body_states(dm, batch, static_cast<T*>(nullptr), ext_bar->typed_data(),
                static_cast<T*>(nullptr), articulus::ReferenceFrame::Local, stream);
        }

        template <class T>
        inline void warm_ext_bar_cuda(
            const cu::DeviceModel<T>& dm, CudaBatchSlot<T>& slot, int B, cudaStream_t stream)
        {
            if (!(slot.warmed_ops & kOpForwardVel)) {
                T* tmp = slot.ensure_scratch(9,
                    static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(dm.host_model().num_bodies()) * 6);
                cu::forward_velocities(dm, slot.batch, stream);
                cu::body_states(dm, slot.batch, static_cast<T*>(nullptr), tmp,
                    static_cast<T*>(nullptr), articulus::ReferenceFrame::Local, stream);
                slot.warmed_ops |= kOpForwardVel;
            }
        }

        // ---- pack_model_params -------------------------------------------------------------
        template <class T>
        ffi::Error cuda_pack_model_params_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> p_mass, InBuf<T>, InBuf<T>, InBuf<T> p_pose7, InBuf<T> p_trans, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = p_mass.element_count() > 0
                    ? batch_rows(p_mass)
                    : (p_pose7.element_count() > 0 ? batch_rows(p_pose7) : batch_rows(p_trans));
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->get_or_create_device(dev);
                auto& slot = pdm->get_or_create_slot(B, 0, 0);
                const DeviceGuard guard(dev);
                std::lock_guard<std::mutex> lock(slot.mutex);
                slot.batch.ensure_tolerance_geometry();
                if (!(slot.warmed_ops_3 & kOp3PackModelParams)) {
                    const std::size_t nb
                        = static_cast<std::size_t>(pdm->device_model.host_model().num_bodies());
                    T* tol_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * nb);
                    slot.batch.pack_model_params_device(nullptr, nullptr, tol_tmp, nullptr, nullptr,
                        nullptr, nullptr, nullptr, B, stream);
                    slot.warmed_ops_3 |= kOp3PackModelParams;
                }
            });
        }

        template <class T>
        ffi::Error cuda_pack_model_params_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> p_mass, InBuf<T> p_com, InBuf<T> p_ic33, InBuf<T> p_pose7, InBuf<T> p_trans,
            OutBuf<T> out_ci, OutBuf<T> out_xt, OutBuf<T> out_tol, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = p_mass.element_count() > 0
                    ? batch_rows(p_mass)
                    : (p_pose7.element_count() > 0 ? batch_rows(p_pose7) : batch_rows(p_trans));
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->find_device(dev);
                if (!pdm) {
                    pdm = entry->get_or_create_device(dev);
                }
                auto* slot = pdm->find_slot(B, 0, 0);
                if (slot == nullptr) {
                    slot = &pdm->get_or_create_slot(B, 0, 0);
                }
                const CudaSlotLock<T> lock(*slot, stream);
                auto* dst_ci = out_ci->element_count() > 0
                    ? reinterpret_cast<articulus::CompactInertia<T>*>(out_ci->typed_data())
                    : nullptr;
                auto* dst_xt = out_xt->element_count() > 0
                    ? reinterpret_cast<articulus::SpatialTransform<T>*>(out_xt->typed_data())
                    : nullptr;
                T* dst_tol = opt_out_ptr<T>(out_tol);
                slot->batch.pack_model_params_device(dst_ci, dst_xt, dst_tol,
                    opt_cuda_ptr<T>(p_mass), opt_cuda_ptr<T>(p_com), opt_cuda_ptr<T>(p_ic33),
                    opt_cuda_ptr<T>(p_pose7), opt_cuda_ptr<T>(p_trans), B, stream);
            });
        }

        // ---- Regressors --------------------------------------------------------------------
        template <class T>
        ffi::Error cuda_regressor_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T>,
            InBuf<T>, InBuf<T> ext, OutBuf<T> Y, OutBuf<T> P, OutBuf<T> G, OutBuf<T> A, OutBuf<T> D,
            OutBuf<T> F, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->get_or_create_device(dev);
                auto& slot = pdm->get_or_create_slot(B, 0, 0);
                const DeviceGuard guard(dev);
                std::lock_guard<std::mutex> lock(slot.mutex);
                slot.ensure_ext_storage(ext.element_count() > 0, false);
                const bool want_p = P->element_count() > 0;
                const std::uint64_t bit = want_p ? kOp3RegressorAll : kOp3Regressor;
                if (!(slot.warmed_ops_3 & bit)) {
                    const std::size_t nb
                        = static_cast<std::size_t>(pdm->device_model.host_model().num_bodies());
                    const std::size_t nv
                        = static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    const std::size_t b = static_cast<std::size_t>(B);
                    articulus::ParameterRegressorOutputs<T> outs { };
                    if (Y->element_count() > 0) {
                        outs.inertial_params = slot.ensure_scratch(0, b * nv * nb * 10);
                    }
                    if (want_p) {
                        outs.placements = slot.ensure_scratch(1, b * nv * nb * 6);
                    }
                    if (G->element_count() > 0) {
                        outs.gravity = slot.ensure_scratch(2, b * nv * 3);
                    }
                    if (A->element_count() > 0) {
                        outs.armature = slot.ensure_scratch(3, b * nv);
                    }
                    if (D->element_count() > 0) {
                        outs.damping = slot.ensure_scratch(4, b * nv);
                    }
                    if (F->element_count() > 0) {
                        outs.friction = slot.ensure_scratch(5, b * nv);
                    }
                    cu::joint_torque_regressor(pdm->device_model, slot.batch, outs, stream);
                    slot.warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_regressor_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> ext, OutBuf<T> Y, OutBuf<T> P, OutBuf<T> G,
            OutBuf<T> A, OutBuf<T> D, OutBuf<T> F, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->find_device(dev);
                if (!pdm) {
                    pdm = entry->get_or_create_device(dev);
                }
                auto* slot = pdm->find_slot(B, 0, 0);
                if (slot == nullptr) {
                    slot = &pdm->get_or_create_slot(B, 0, 0);
                }
                const CudaSlotLock<T> lock(*slot, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                articulus::ParameterRegressorOutputs<T> outs { };
                outs.inertial_params = opt_out_ptr<T>(Y);
                outs.placements = opt_out_ptr<T>(P);
                outs.gravity = opt_out_ptr<T>(G);
                outs.armature = opt_out_ptr<T>(A);
                outs.damping = opt_out_ptr<T>(D);
                outs.friction = opt_out_ptr<T>(F);
                cu::joint_torque_regressor(pdm->device_model, slot->batch, outs, stream);
            });
        }

        template <class T>
        ffi::Error cuda_gravity_jac_init(
            cudaStream_t stream, std::int32_t dev, InBuf<T> q, OutBuf<T>, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->get_or_create_device(dev);
                auto& slot = pdm->get_or_create_slot(B, 0, 0);
                const DeviceGuard guard(dev);
                std::lock_guard<std::mutex> lock(slot.mutex);
                if (!(slot.warmed_ops_3 & kOp3GravityJac)) {
                    T* g_tmp = slot.ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()) * 3);
                    cu::rnea_gravity_jacobian(pdm->device_model, slot.batch, g_tmp, stream);
                    slot.warmed_ops_3 |= kOp3GravityJac;
                }
            });
        }

        template <class T>
        ffi::Error cuda_gravity_jac_exec(
            cudaStream_t stream, std::int32_t dev, InBuf<T> q, OutBuf<T> G, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->find_device(dev);
                if (!pdm) {
                    pdm = entry->get_or_create_device(dev);
                }
                auto* slot = pdm->find_slot(B, 0, 0);
                if (slot == nullptr) {
                    slot = &pdm->get_or_create_slot(B, 0, 0);
                }
                const CudaSlotLock<T> lock(*slot, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                cu::rnea_gravity_jacobian(pdm->device_model, slot->batch, G->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_joint_dyn_jac_init(cudaStream_t stream, std::int32_t dev, InBuf<T> v,
            InBuf<T>, OutBuf<T> A, OutBuf<T> D, OutBuf<T> F, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(v);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->get_or_create_device(dev);
                auto& slot = pdm->get_or_create_slot(B, 0, 0);
                const DeviceGuard guard(dev);
                std::lock_guard<std::mutex> lock(slot.mutex);
                if (!(slot.warmed_ops_3 & kOp3JointDynJac)) {
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* ta = A->element_count() > 0 ? slot.ensure_scratch(0, bnv) : nullptr;
                    T* td = D->element_count() > 0 ? slot.ensure_scratch(1, bnv) : nullptr;
                    T* tf = F->element_count() > 0 ? slot.ensure_scratch(2, bnv) : nullptr;
                    cu::rnea_joint_dynamics_jacobian(
                        pdm->device_model, slot.batch, ta, td, tf, stream);
                    slot.warmed_ops_3 |= kOp3JointDynJac;
                }
            });
        }

        template <class T>
        ffi::Error cuda_joint_dyn_jac_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> v,
            InBuf<T> a, OutBuf<T> A, OutBuf<T> D, OutBuf<T> F, std::int64_t model_h)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(v);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_h, "CUDA model");
                auto pdm = entry->find_device(dev);
                if (!pdm) {
                    pdm = entry->get_or_create_device(dev);
                }
                auto* slot = pdm->find_slot(B, 0, 0);
                if (slot == nullptr) {
                    slot = &pdm->get_or_create_slot(B, 0, 0);
                }
                const CudaSlotLock<T> lock(*slot, stream);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                cu::rnea_joint_dynamics_jacobian(pdm->device_model, slot->batch, opt_out_ptr<T>(A),
                    opt_out_ptr<T>(D), opt_out_ptr<T>(F), stream);
            });
        }

        // ---- param_contact_jt_mv -----------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_contact_jt_mv_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops_3 & kOp3ContactJtMv)) {
                    T* y_tmp = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    cu::contact_jacobian_transpose_matvec(
                        pdm->device_model, slot->batch, y_tmp, stream);
                    slot->warmed_ops_3 |= kOp3ContactJtMv;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> forces, InBuf<T> p_xtree, OutBuf<T> y, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                if (p_xtree.element_count() > 0) {
                    slot->batch.bind_placements_device(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                cu::contact_jacobian_transpose_matvec(
                    pdm->device_model, slot->batch, y->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* y_tmp = slot->ensure_scratch(0, bnv);
                if (group_count <= 1) {
                    if (!(slot->warmed_ops_3 & kOp3ParamContactJtMvJvp)) {
                        T* dy_tmp = slot->ensure_scratch(1, bnv);
                        articulus::ParameterTangents<T> pt;
                        cu::contact_jacobian_transpose_matvec_jvp(
                            pdm->device_model, slot->batch, pt, y_tmp, dy_tmp, stream);
                        slot->warmed_ops_3 |= kOp3ParamContactJtMvJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* dy_tmp = slot->ensure_scratch(1, bnv * g);
                    T* dq_tmp = slot->ensure_scratch(2, bnv * g);
                    T* df_tmp = slot->ensure_scratch(3, bm * g);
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
        ffi::Error cuda_param_contact_jt_mv_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> forces, InBuf<T> dq, InBuf<T> df, InBuf<T> p_xtree,
            InBuf<T> d_place, InBuf<T> d_trans, OutBuf<T> dy, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                if (p_xtree.element_count() > 0) {
                    slot->batch.bind_placements_device(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                T* y_tmp = slot->ensure_scratch(0,
                    static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                articulus::ParameterTangents<T> pt;
                pt.placements = opt_cuda_ptr<T>(d_place);
                pt.translations = opt_cuda_ptr<T>(d_trans);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::contact_force_tangents, df.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(
                        pdm->device_model, slot->batch, pt, y_tmp, dy->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_parameters(pt);
                    cu::contact_jacobian_transpose_matvec_jvp(pdm->device_model, slot->batch, tg,
                        df.typed_data(), y_tmp, dy->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> a1, InBuf<T> a2, InBuf<T> a3, InBuf<T> a4, InBuf<T> a5,
            InBuf<T> a6, OutBuf<T>, OutBuf<T> dy, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t group_count)
        {
            return cuda_param_contact_jt_mv_jvp_init<T>(stream, dev, q, a1, a2, a3, a4, a5, a6, dy,
                model_h, contacts_h, param_mask, group_count);
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> forces, InBuf<T> dq, InBuf<T> df, InBuf<T> p_xtree,
            InBuf<T> d_place, InBuf<T> d_trans, OutBuf<T> y, OutBuf<T> dy, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                if (p_xtree.element_count() > 0) {
                    slot->batch.bind_placements_device(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                articulus::ParameterTangents<T> pt;
                pt.placements = opt_cuda_ptr<T>(d_place);
                pt.translations = opt_cuda_ptr<T>(d_trans);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::contact_force_tangents, df.typed_data());
                    cu::contact_jacobian_transpose_matvec_jvp(pdm->device_model, slot->batch, pt,
                        y->typed_data(), dy->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_parameters(pt);
                    cu::contact_jacobian_transpose_matvec_jvp(pdm->device_model, slot->batch, tg,
                        df.typed_data(), y->typed_data(), dy->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_vjp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* y_tmp = slot->ensure_scratch(0, bnv);
                T* ybar = slot->ensure_scratch(1, bnv);
                if (!(slot->warmed_ops_3 & kOp3ParamContactJtMvVjp)) {
                    articulus::ParameterCotangents<T> pc;
                    cu::contact_jacobian_transpose_matvec_vjp(
                        pdm->device_model, slot->batch, ybar, y_tmp, pc, stream);
                    slot->warmed_ops_3 |= kOp3ParamContactJtMvVjp;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_contact_jt_mv_vjp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> forces, InBuf<T> y_bar, InBuf<T> p_xtree, OutBuf<T> q_bar,
            OutBuf<T> f_bar, OutBuf<T> g_place, OutBuf<T> g_trans, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                if (p_xtree.element_count() > 0) {
                    slot->batch.bind_placements_device(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                T* y_tmp = slot->ensure_scratch(0,
                    static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                articulus::ParameterCotangents<T> pc;
                pc.placements = opt_out_ptr<T>(g_place);
                pc.translations = opt_out_ptr<T>(g_trans);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::contact_forces, forces.typed_data());
                binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                binder.bind_output(cu::BatchArray::contact_force_bar, f_bar->typed_data());
                cu::contact_jacobian_transpose_matvec_vjp(
                    pdm->device_model, slot->batch, y_bar.typed_data(), y_tmp, pc, stream);
                binder.flush_deferred_outputs();
            });
        }

        // ---- param_rnea --------------------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_rnea_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T>,
            InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops & kOpRnea)) {
                    cu::rnea(pdm->device_model, slot->batch, stream);
                    slot->warmed_ops |= kOpRnea;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> tau, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                cu::rnea(pdm->device_model, slot->batch, stream);
                binder.flush_deferred_outputs();
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T> dext, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, dext.element_count() > 0);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (group_count <= 1) {
                    if (!(slot->warmed_ops_3 & kOp3ParamRneaJvp)) {
                        articulus::ParameterTangents<T> pt;
                        cu::rnea_jvp(pdm->device_model, slot->batch, pt, stream);
                        slot->warmed_ops_3 |= kOp3ParamRneaJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* dq_tmp = slot->ensure_scratch(0, bnv * g);
                    T* dtau_tmp = slot->ensure_scratch(1, bnv * g);
                    if (!(slot->warmed_ops_hi & kOp2RneaJvpGroup)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_da(dq_tmp);
                        cu::rnea_jvp(pdm->device_model, slot->batch, tg, dtau_tmp, stream);
                        slot->warmed_ops_hi |= kOp2RneaJvpGroup;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> da,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> dtau,
            std::int64_t model_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dtau->typed_data());
                    cu::rnea_jvp(pdm->device_model, slot->batch, pt, stream);
                    binder.flush_deferred_outputs();
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::rnea_jvp(pdm->device_model, slot->batch, tg, dtau->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_val_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> a1, InBuf<T> a2, InBuf<T> ext, InBuf<T> a4, InBuf<T> a5, InBuf<T> a6,
            InBuf<T> dext, InBuf<T> a8, InBuf<T> a9, InBuf<T> a10, InBuf<T> a11, InBuf<T> a12,
            InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17, InBuf<T> a18,
            InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, InBuf<T> a23, InBuf<T> a24,
            InBuf<T> a25, OutBuf<T>, OutBuf<T> dtau, std::int64_t model_h, std::int64_t param_mask,
            std::int64_t group_count)
        {
            return cuda_param_rnea_jvp_init<T>(stream, dev, q, a1, a2, ext, a4, a5, a6, dext, a8,
                a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25,
                dtau, model_h, param_mask, group_count);
        }

        template <class T>
        ffi::Error cuda_param_rnea_val_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> da,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> tau,
            OutBuf<T> dtau, std::int64_t model_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::a, a.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    if (dext.element_count() > 0) {
                        binder.bind_input(
                            cu::BatchArray::external_force_tangents, dext.typed_data());
                    } else {
                        slot->batch.clear_external_force_tangent();
                    }
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dtau->typed_data());
                    cu::rnea_jvp(pdm->device_model, slot->batch, pt, stream);
                    binder.flush_deferred_outputs();
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::rnea_jvp(pdm->device_model, slot->batch, tg, dtau->typed_data(), stream);
                    binder.flush_deferred_outputs();
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T> ext_bar, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops_3 & kOp3ParamRneaVjp)) {
                    articulus::ParameterCotangents<T> pc;
                    cu::rnea_vjp(pdm->device_model, slot->batch, pc, stream);
                    slot->warmed_ops_3 |= kOp3ParamRneaVjp;
                }
                if (ext_bar->element_count() > 0) {
                    warm_ext_bar_cuda(pdm->device_model, *slot, B, stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_rnea_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> tau_bar, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> a_bar, OutBuf<T> ext_bar,
            OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place,
            OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp,
            OutBuf<T> g_fric, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                {
                    FfiBatchBinder<T> binder(slot->batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, tau_bar.typed_data());
                    if (ext.element_count() > 0) {
                        binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                    } else {
                        slot->batch.clear_external_forces();
                    }
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    cu::rnea_vjp(pdm->device_model, slot->batch, pc, stream);
                    binder.flush_deferred_outputs();
                }
                // Note: Python negates ext_bar for RNEA (tau = Ma + h - J^T f_ext).
                maybe_ext_bar_cuda<T>(pdm->device_model, slot->batch, q.typed_data(),
                    tau_bar.typed_data(), ext_bar, stream);
            });
        }

        // ---- param_aba ---------------------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_aba_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T>,
            InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops & kOpAba)) {
                    cu::aba(pdm->device_model, slot->batch, stream);
                    slot->warmed_ops |= kOpAba;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> a, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                binder.bind_output(cu::BatchArray::a, a->typed_data());
                cu::aba(pdm->device_model, slot->batch, stream);
                binder.flush_deferred_outputs();
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T> dext, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, dext.element_count() > 0);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (group_count <= 1) {
                    if (!(slot->warmed_ops_3 & kOp3ParamAbaJvp)) {
                        articulus::ParameterTangents<T> pt;
                        cu::aba_jvp(pdm->device_model, slot->batch, pt, stream);
                        slot->warmed_ops_3 |= kOp3ParamAbaJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* dq_tmp = slot->ensure_scratch(0, bnv * g);
                    T* da_tmp = slot->ensure_scratch(1, bnv * g);
                    if (!(slot->warmed_ops_hi & kOp2AbaJvpGroup)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_dtau(dq_tmp);
                        cu::aba_jvp(pdm->device_model, slot->batch, tg, da_tmp, stream);
                        slot->warmed_ops_hi |= kOp2AbaJvpGroup;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> da,
            std::int64_t model_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                    binder.bind_output(cu::BatchArray::aba_jvp_da, da->typed_data());
                    cu::aba_jvp(pdm->device_model, slot->batch, pt, stream);
                    binder.flush_deferred_outputs();
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::aba_jvp(pdm->device_model, slot->batch, tg, da->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_val_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> a1, InBuf<T> a2, InBuf<T> ext, InBuf<T> a4, InBuf<T> a5, InBuf<T> a6,
            InBuf<T> dext, InBuf<T> a8, InBuf<T> a9, InBuf<T> a10, InBuf<T> a11, InBuf<T> a12,
            InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17, InBuf<T> a18,
            InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, InBuf<T> a23, InBuf<T> a24,
            InBuf<T> a25, OutBuf<T>, OutBuf<T> da, std::int64_t model_h, std::int64_t param_mask,
            std::int64_t group_count)
        {
            return cuda_param_aba_jvp_init<T>(stream, dev, q, a1, a2, ext, a4, a5, a6, dext, a8, a9,
                a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, da,
                model_h, param_mask, group_count);
        }

        template <class T>
        ffi::Error cuda_param_aba_val_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> a,
            OutBuf<T> da, std::int64_t model_h, std::int64_t param_mask, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                binder.bind_output(cu::BatchArray::a, a->typed_data());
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
                    binder.bind_output(cu::BatchArray::aba_jvp_da, da->typed_data());
                    cu::aba_jvp(pdm->device_model, slot->batch, pt, stream);
                    binder.flush_deferred_outputs();
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::aba_jvp(pdm->device_model, slot->batch, tg, da->typed_data(), stream);
                    binder.flush_deferred_outputs();
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T> ext_bar, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops_3 & kOp3ParamAbaVjp)) {
                    articulus::ParameterCotangents<T> pc;
                    cu::aba_vjp(pdm->device_model, slot->batch, pc, stream);
                    slot->warmed_ops_3 |= kOp3ParamAbaVjp;
                }
                if (ext_bar->element_count() > 0) {
                    warm_ext_bar_cuda(pdm->device_model, *slot, B, stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_aba_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> a_bar, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar, OutBuf<T> ext_bar,
            OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place,
            OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp,
            OutBuf<T> g_fric, std::int64_t model_h, std::int64_t param_mask)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                {
                    FfiBatchBinder<T> binder(slot->batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::a_bar, a_bar.typed_data());
                    if (ext.element_count() > 0) {
                        binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                    } else {
                        slot->batch.clear_external_forces();
                    }
                    binder.bind_output(cu::BatchArray::aba_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::aba_vjp_tau_bar, tau_bar->typed_data());
                    cu::aba_vjp(pdm->device_model, slot->batch, pc, stream);
                    binder.flush_deferred_outputs();
                }
                maybe_ext_bar_cuda<T>(pdm->device_model, slot->batch, q.typed_data(),
                    tau_bar->typed_data(), ext_bar, stream);
            });
        }

        // ---- param_step --------------------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_step_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q, InBuf<T>,
            InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops & kOpStep)) {
                    T* qn = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nq()));
                    T* vn = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    cu::step(pdm->device_model, slot->batch, static_cast<T>(dt), qn, vn, stream);
                    slot->warmed_ops |= kOpStep;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_step_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> qn, OutBuf<T> vn, std::int64_t model_h, std::int64_t param_mask, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                if (ext.element_count() > 0) {
                    binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                } else {
                    slot->batch.clear_external_forces();
                }
                cu::step(pdm->device_model, slot->batch, static_cast<T>(dt), qn->typed_data(),
                    vn->typed_data(), stream);
            });
        }

        template <class T>
        ffi::Error cuda_param_step_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T> dext, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t param_mask,
            double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, dext.element_count() > 0);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* qn = slot->ensure_scratch(0, bnq);
                T* vn = slot->ensure_scratch(1, bnv);
                if (group_count <= 1) {
                    if (!(slot->warmed_ops_3 & kOp3ParamStepJvp)) {
                        T* dqn = slot->ensure_scratch(2, bnv);
                        T* dvn = slot->ensure_scratch(3, bnv);
                        articulus::ParameterTangents<T> pt;
                        cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), pt, qn, vn,
                            dqn, dvn, stream);
                        slot->warmed_ops_3 |= kOp3ParamStepJvp;
                    }
                } else {
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* dqn = slot->ensure_scratch(2, bnv * g);
                    T* dvn = slot->ensure_scratch(3, bnv * g);
                    T* dq_tmp = slot->ensure_scratch(4, bnv * g);
                    if (!(slot->warmed_ops_hi & kOp2StepJvpGroup)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp)
                                      .with_dtau(dq_tmp);
                        cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), tg, qn, vn,
                            dqn, dvn, stream);
                        slot->warmed_ops_hi |= kOp2StepJvpGroup;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_step_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> dqn,
            OutBuf<T> dvn, std::int64_t model_h, std::int64_t param_mask, double dt,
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
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                T* qn = slot->ensure_scratch(0, bnq);
                T* vn = slot->ensure_scratch(1, bnv);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                    cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), pt, qn, vn,
                        dqn->typed_data(), dvn->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), tg, qn, vn,
                        dqn->typed_data(), dvn->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_step_val_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> a1, InBuf<T> a2, InBuf<T> ext, InBuf<T> a4, InBuf<T> a5, InBuf<T> a6,
            InBuf<T> dext, InBuf<T> a8, InBuf<T> a9, InBuf<T> a10, InBuf<T> a11, InBuf<T> a12,
            InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17, InBuf<T> a18,
            InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, InBuf<T> a23, InBuf<T> a24,
            InBuf<T> a25, OutBuf<T>, OutBuf<T>, OutBuf<T> dqn, OutBuf<T> dvn, std::int64_t model_h,
            std::int64_t param_mask, double dt, std::int64_t group_count)
        {
            return cuda_param_step_jvp_init<T>(stream, dev, q, a1, a2, ext, a4, a5, a6, dext, a8,
                a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25,
                dqn, dvn, model_h, param_mask, dt, group_count);
        }

        template <class T>
        ffi::Error cuda_param_step_val_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> qn,
            OutBuf<T> vn, OutBuf<T> dqn, OutBuf<T> dvn, std::int64_t model_h,
            std::int64_t param_mask, double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                    cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), pt,
                        qn->typed_data(), vn->typed_data(), dqn->typed_data(), dvn->typed_data(),
                        stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::step_jvp(pdm->device_model, slot->batch, static_cast<T>(dt), tg,
                        qn->typed_data(), vn->typed_data(), dqn->typed_data(), dvn->typed_data(),
                        stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_step_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T> ext_bar, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t param_mask, double dt)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                if (!(slot->warmed_ops_3 & kOp3ParamStepVjp)) {
                    const std::size_t bnv = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                    T* vn = slot->ensure_scratch(0, bnv);
                    T* qnb = slot->ensure_scratch(1, bnv);
                    T* vnb = slot->ensure_scratch(2, bnv);
                    T* qb = slot->ensure_scratch(3, bnv);
                    T* vb = slot->ensure_scratch(4, bnv);
                    T* tb = slot->ensure_scratch(5, bnv);
                    articulus::ParameterCotangents<T> pc;
                    cu::step_vjp(pdm->device_model, slot->batch, static_cast<T>(dt), vn, qnb, vnb,
                        qb, vb, tb, pc, stream);
                    slot->warmed_ops_3 |= kOp3ParamStepVjp;
                }
                if (ext_bar->element_count() > 0) {
                    warm_ext_bar_cuda(pdm->device_model, *slot, B, stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_step_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> vn, InBuf<T> qn_bar, InBuf<T> vn_bar,
            InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm,
            InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar,
            OutBuf<T> tau_bar, OutBuf<T> ext_bar, OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic,
            OutBuf<T> g_pi, OutBuf<T> g_place, OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm,
            OutBuf<T> g_damp, OutBuf<T> g_fric, std::int64_t model_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, 0, static_cast<std::uint32_t>(param_mask), dev, B, pdm,
                    slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                {
                    FfiBatchBinder<T> binder(slot->batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    if (ext.element_count() > 0) {
                        binder.bind_input(cu::BatchArray::external_forces, ext.typed_data());
                    } else {
                        slot->batch.clear_external_forces();
                    }
                    cu::step_vjp(pdm->device_model, slot->batch, static_cast<T>(dt),
                        vn.typed_data(), opt_cuda_ptr<T>(qn_bar), opt_cuda_ptr<T>(vn_bar),
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(), pc,
                        stream);
                }
                maybe_ext_bar_cuda<T>(pdm->device_model, slot->batch, q.typed_data(),
                    tau_bar->typed_data(), ext_bar, stream);
            });
        }

        // ---- param_constrained_aba ---------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_constrained_aba_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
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
        ffi::Error cuda_param_constrained_aba_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm,
            InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> a, OutBuf<T> lam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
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
        ffi::Error cuda_param_constrained_aba_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T> dext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, dext.element_count() > 0);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit = solver == 1 ? kOp3ParamConstrainedAbaJvpDir
                                                          : kOp3ParamConstrainedAbaJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* da_tmp = slot->ensure_scratch(2, bnv);
                        T* dlam_tmp = slot->ensure_scratch(3, bm);
                        articulus::ParameterTangents<T> pt;
                        cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, pt, a_tmp,
                            lam_tmp, da_tmp, dlam_tmp, static_cast<const T*>(nullptr), stream);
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
        ffi::Error cuda_param_constrained_aba_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, lam_tmp, bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, pt, a_tmp, lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, tg, a_tmp, lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_aba_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> a1, InBuf<T> a2, InBuf<T> ext, InBuf<T> a4, InBuf<T> a5,
            InBuf<T> a6, InBuf<T> a7, InBuf<T> a8, InBuf<T> dext, InBuf<T> a10, InBuf<T> a11,
            InBuf<T> a12, InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17,
            InBuf<T> a18, InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, InBuf<T> a23,
            InBuf<T> a24, InBuf<T> a25, InBuf<T> a26, InBuf<T> a27, OutBuf<T>, OutBuf<T>,
            OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, std::int64_t group_count)
        {
            return cuda_param_constrained_aba_jvp_init<T>(stream, dev, q, a1, a2, ext, a4, a5, a6,
                a7, a8, dext, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23,
                a24, a25, a26, a27, da, dlam, model_h, contacts_h, param_mask, solver, max_iter,
                settings_f64, group_count);
        }

        template <class T>
        ffi::Error cuda_param_constrained_aba_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> a, OutBuf<T> lam, OutBuf<T> da, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, pt, a->typed_data(),
                        lam->typed_data(), da->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::constrained_aba_jvp(pdm->device_model, slot->batch, s, tg, a->typed_data(),
                        lam->typed_data(), da->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_aba_vjp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T> ext_bar, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::uint64_t bit
                    = solver == 1 ? kOp3ParamConstrainedAbaVjpDir : kOp3ParamConstrainedAbaVjpRec;
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* abar = slot->ensure_scratch(2, bnv);
                    T* lbar = slot->ensure_scratch(3, bm);
                    T* qb = slot->ensure_scratch(4, bnv);
                    T* vb = slot->ensure_scratch(5, bnv);
                    T* tb = slot->ensure_scratch(6, bnv);
                    articulus::ParameterCotangents<T> pc;
                    cu::constrained_aba_vjp(pdm->device_model, slot->batch, s, abar, lbar, a_tmp,
                        lam_tmp, qb, vb, tb, pc, static_cast<const T*>(nullptr), stream);
                    slot->warmed_ops_3 |= bit;
                }
                if (ext_bar->element_count() > 0) {
                    warm_ext_bar_cuda(pdm->device_model, *slot, B, stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_aba_vjp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> a_bar, InBuf<T> lam_bar, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar, OutBuf<T> ext_bar,
            OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place,
            OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp,
            OutBuf<T> g_fric, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* a_tmp = slot->ensure_scratch(0, bnv);
                T* lam_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, lam_tmp, bm, s, stream);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                {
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
                        v_bar->typed_data(), tau_bar->typed_data(), pc, opt_cuda_ptr<T>(refs),
                        stream);
                }
                maybe_ext_bar_cuda<T>(pdm->device_model, slot->batch, q.typed_data(),
                    tau_bar->typed_data(), ext_bar, stream);
            });
        }

        // ---- param_impulse_dynamics --------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_impulse_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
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
        ffi::Error cuda_param_impulse_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> vp, OutBuf<T> imp, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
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
        ffi::Error cuda_param_impulse_jvp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit
                        = solver == 1 ? kOp3ParamImpulseJvpDir : kOp3ParamImpulseJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* dvp = slot->ensure_scratch(2, bnv);
                        T* dimp = slot->ensure_scratch(3, bm);
                        articulus::ParameterTangents<T> pt;
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, pt, vp_tmp, imp_tmp, dvp, dimp, stream);
                        slot->warmed_ops_3 |= bit;
                    }
                } else {
                    const std::uint64_t bit
                        = solver == 1 ? kOp3ImpulseJvpGroupDir : kOp3ImpulseJvpGroupRec;
                    const std::size_t g = static_cast<std::size_t>(group_count);
                    T* dvp = slot->ensure_scratch(2, bnv * g);
                    T* dimp = slot->ensure_scratch(3, bm * g);
                    T* dq_tmp = slot->ensure_scratch(4, bnv * g);
                    if (!(slot->warmed_ops_3 & bit)) {
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(dq_tmp)
                                      .with_dv(dq_tmp);
                        cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                            static_cast<T>(restitution), s, tg, vp_tmp, imp_tmp, dvp, dimp, stream);
                        slot->warmed_ops_3 |= bit;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_impulse_jvp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> dvp, OutBuf<T> dimp, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, imp_tmp, bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, pt, vp_tmp, imp_tmp, dvp->typed_data(),
                        dimp->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_parameters(pt);
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, tg, vp_tmp, imp_tmp, dvp->typed_data(),
                        dimp->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_impulse_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> a1, InBuf<T> a2, InBuf<T> a3, InBuf<T> a4, InBuf<T> a5,
            InBuf<T> a6, InBuf<T> a7, InBuf<T> a8, InBuf<T> a9, InBuf<T> a10, InBuf<T> a11,
            InBuf<T> a12, InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17,
            InBuf<T> a18, InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, OutBuf<T>,
            OutBuf<T>, OutBuf<T> dvp, OutBuf<T> dimp, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution, std::int64_t group_count)
        {
            return cuda_param_impulse_jvp_init<T>(stream, dev, q, a1, a2, a3, a4, a5, a6, a7, a8,
                a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, dvp, dimp,
                model_h, contacts_h, param_mask, solver, max_iter, settings_f64, restitution,
                group_count);
        }

        template <class T>
        ffi::Error cuda_param_impulse_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic,
            InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm,
            InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> vp, OutBuf<T> imp, OutBuf<T> dvp,
            OutBuf<T> dimp, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, imp->typed_data(), bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                if (group_count <= 1) {
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, pt, vp->typed_data(), imp->typed_data(),
                        dvp->typed_data(), dimp->typed_data(), stream);
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_parameters(pt);
                    cu::impulse_dynamics_jvp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, tg, vp->typed_data(), imp->typed_data(),
                        dvp->typed_data(), dimp->typed_data(), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_impulse_vjp_init(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::uint64_t bit
                    = solver == 1 ? kOp3ParamImpulseVjpDir : kOp3ParamImpulseVjpRec;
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
                    articulus::ParameterCotangents<T> pc;
                    cu::impulse_dynamics_vjp(pdm->device_model, slot->batch,
                        static_cast<T>(restitution), s, vpb, impb, vp_tmp, imp_tmp, qb, vb, pc,
                        stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_impulse_vjp_exec(cudaStream_t stream, std::int32_t dev, InBuf<T> q,
            InBuf<T> v, InBuf<T> guess, InBuf<T> vp_bar, InBuf<T> imp_bar, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> g_mass,
            OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place, OutBuf<T> g_trans,
            OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp, OutBuf<T> g_fric,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* vp_tmp = slot->ensure_scratch(0, bnv);
                T* imp_tmp = slot->ensure_scratch(1, bm);
                copy_guess_cuda<T>(guess, imp_tmp, bm, s, stream);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                FfiBatchBinder<T> binder(slot->batch, stream);
                binder.bind_input(cu::BatchArray::q, q.typed_data());
                binder.bind_input(cu::BatchArray::v, v.typed_data());
                cu::impulse_dynamics_vjp(pdm->device_model, slot->batch,
                    static_cast<T>(restitution), s, vp_bar.typed_data(), opt_cuda_ptr<T>(imp_bar),
                    vp_tmp, imp_tmp, q_bar->typed_data(), v_bar->typed_data(), pc, stream);
            });
        }

        // ---- param_constrained_step --------------------------------------------------------
        template <class T>
        ffi::Error cuda_param_constrained_step_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::uint64_t bit
                    = solver == 1 ? kOp3ConstrainedStepDir : kOp3ConstrainedStepRec;
                if (!(slot->warmed_ops_3 & bit)) {
                    auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                    T* qn = slot->ensure_scratch(0,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nq()));
                    T* vn = slot->ensure_scratch(1,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(pdm->device_model.host_model().nv()));
                    T* lam = slot->ensure_scratch(2,
                        static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(contacts->force_dimension()));
                    cu::constrained_step(pdm->device_model, slot->batch, s, static_cast<T>(dt), qn,
                        vn, lam, static_cast<const T*>(nullptr), stream);
                    slot->warmed_ops_3 |= bit;
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm,
            InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> qn, OutBuf<T> vn,
            OutBuf<T> lam, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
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
        ffi::Error cuda_param_constrained_step_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T> dext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                std::shared_ptr<PerDeviceModel<T>> pdm;
                CudaBatchSlot<T>* slot = nullptr;
                std::shared_ptr<const articulus::ContactSet<T>> contacts;
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, dext.element_count() > 0);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* qn = slot->ensure_scratch(0, bnq);
                T* vn = slot->ensure_scratch(1, bnv);
                T* lam = slot->ensure_scratch(2, bm);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                if (group_count <= 1) {
                    const std::uint64_t bit = solver == 1 ? kOp3ParamConstrainedStepJvpDir
                                                          : kOp3ParamConstrainedStepJvpRec;
                    if (!(slot->warmed_ops_3 & bit)) {
                        T* dqn = slot->ensure_scratch(3, bnv);
                        T* dvn = slot->ensure_scratch(4, bnv);
                        T* dlam = slot->ensure_scratch(5, bm);
                        articulus::ParameterTangents<T> pt;
                        cu::constrained_step_jvp(pdm->device_model, slot->batch, s,
                            static_cast<T>(dt), pt, qn, vn, lam, dqn, dvn, dlam,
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
                            static_cast<T>(dt), tg, qn, vn, lam, da_tmp, dqn, dvn, dlam,
                            static_cast<const T*>(nullptr), stream);
                        slot->warmed_ops_3 |= bit;
                    }
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnq = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nq());
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* qn = slot->ensure_scratch(0, bnq);
                T* vn = slot->ensure_scratch(1, bnv);
                T* lam = slot->ensure_scratch(2, bm);
                copy_guess_cuda<T>(guess, lam, bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                        pt, qn, vn, lam, dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                } else {
                    T* da_tmp
                        = slot->ensure_scratch(3, bnv * static_cast<std::size_t>(group_count));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        tg, qn, vn, lam, da_tmp, dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_val_jvp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> a1, InBuf<T> a2, InBuf<T> ext, InBuf<T> a4, InBuf<T> a5,
            InBuf<T> a6, InBuf<T> a7, InBuf<T> a8, InBuf<T> dext, InBuf<T> a10, InBuf<T> a11,
            InBuf<T> a12, InBuf<T> a13, InBuf<T> a14, InBuf<T> a15, InBuf<T> a16, InBuf<T> a17,
            InBuf<T> a18, InBuf<T> a19, InBuf<T> a20, InBuf<T> a21, InBuf<T> a22, InBuf<T> a23,
            InBuf<T> a24, InBuf<T> a25, InBuf<T> a26, InBuf<T> a27, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t group_count)
        {
            return cuda_param_constrained_step_jvp_init<T>(stream, dev, q, a1, a2, ext, a4, a5, a6,
                a7, a8, dext, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23,
                a24, a25, a26, a27, dqn, dvn, dlam, model_h, contacts_h, param_mask, solver,
                max_iter, settings_f64, dt, group_count);
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_val_jvp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam, OutBuf<T> dqn,
            OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bnv = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(pdm->device_model.host_model().nv());
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                copy_guess_cuda<T>(guess, lam->typed_data(), bm, s, stream);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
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
                        pt, qn->typed_data(), vn->typed_data(), lam->typed_data(),
                        dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                } else {
                    T* da_tmp
                        = slot->ensure_scratch(3, bnv * static_cast<std::size_t>(group_count));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext))
                                  .with_parameters(pt);
                    cu::constrained_step_jvp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        tg, qn->typed_data(), vn->typed_data(), lam->typed_data(), da_tmp,
                        dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_cuda_ptr<T>(refs), stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_vjp_init(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T>, InBuf<T>, InBuf<T> ext, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>, InBuf<T>,
            InBuf<T>, InBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T> ext_bar, OutBuf<T>,
            OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>, OutBuf<T>,
            OutBuf<T>, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, true);
                const DeviceGuard guard(dev);
                const CudaSlotLock<T> lock(*slot, stream);
                slot->ensure_contacts_attached(*contacts);
                slot->ensure_ext_storage(ext.element_count() > 0, false);
                slot->ensure_params_warmed(
                    pdm->device_model.host_model(), static_cast<std::uint32_t>(param_mask));
                const std::uint64_t bit
                    = solver == 1 ? kOp3ParamConstrainedStepVjpDir : kOp3ParamConstrainedStepVjpRec;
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
                    articulus::ParameterCotangents<T> pc;
                    cu::constrained_step_vjp(pdm->device_model, slot->batch, s, static_cast<T>(dt),
                        vn, qnb, vnb, lb, lam_tmp, qb, vb, tb, pc, static_cast<const T*>(nullptr),
                        stream);
                    slot->warmed_ops_3 |= bit;
                }
                if (ext_bar->element_count() > 0) {
                    warm_ext_bar_cuda(pdm->device_model, *slot, B, stream);
                }
            });
        }

        template <class T>
        ffi::Error cuda_param_constrained_step_vjp_exec(cudaStream_t stream, std::int32_t dev,
            InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> refs, InBuf<T> guess,
            InBuf<T> vn, InBuf<T> qn_bar, InBuf<T> vn_bar, InBuf<T> lam_bar, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            OutBuf<T> ext_bar, OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi,
            OutBuf<T> g_place, OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm,
            OutBuf<T> g_damp, OutBuf<T> g_fric, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                get_param_slot<T>(model_h, contacts_h, static_cast<std::uint32_t>(param_mask), dev,
                    B, pdm, slot, contacts, false);
                const CudaSlotLock<T> lock(*slot, stream);
                if (!slot->contacts_attached) {
                    slot->ensure_contacts_attached(*contacts);
                }
                FfiParamBinder<T> param_guard(slot->batch);
                bind_cuda_params<T>(
                    slot->batch, p_ci, p_xtree, p_tol, p_grav, p_arm, p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = slot->ensure_scratch(0, bm);
                copy_guess_cuda<T>(guess, lam_tmp, bm, s, stream);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                {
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
                        tau_bar->typed_data(), pc, opt_cuda_ptr<T>(refs), stream);
                }
                maybe_ext_bar_cuda<T>(pdm->device_model, slot->batch, q.typed_data(),
                    tau_bar->typed_data(), ext_bar, stream);
            });
        }

        template <class T> void register_cuda_params_typed(nb::dict& targets)
        {
            const std::string sfx = std::string(".") + dtype_suffix_v<T>;
            auto put = [&](const char* base, XLA_FFI_Handler* init_fn, XLA_FFI_Handler* exec_fn) {
                targets[(std::string(base) + sfx).c_str()] = make_ffi_bundle(init_fn, exec_fn);
            };

            put("articulus.pack_model_params",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_pack_model_params_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(5, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_pack_model_params_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.joint_torque_regressor",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_regressor_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_regressor_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.rnea_gravity_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_gravity_jac_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_gravity_jac_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.rnea_joint_dynamics_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_joint_dyn_jac_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .To(cuda_joint_dyn_jac_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_contact_jt_mv",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_contact_jt_mv_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_contact_jt_mv_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_contact_jt_mv_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_contact_jt_mv_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_contact_jt_mv_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_contact_jt_mv_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_contact_jt_mv_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(7, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_contact_jt_mv_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_contact_jt_mv_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_contact_jt_mv_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_contact_jt_mv_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_rnea",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_rnea_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_rnea_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_rnea_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_rnea_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_rnea_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_rnea_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_rnea_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_rnea_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_rnea_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_rnea_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_rnea_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_aba_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_aba_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_aba_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_aba_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_aba_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_aba_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_aba_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .To(cuda_param_aba_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .To(cuda_param_step_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(12, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .To(cuda_param_step_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_step_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_step_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_step_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(26, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_step_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(15, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .To(cuda_param_step_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(15, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<double>("dt")
                        .To(cuda_param_step_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(14, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_param_constrained_aba_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(14, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_param_constrained_aba_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_aba_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_aba_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_aba_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_aba_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(16, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_param_constrained_aba_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(16, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .To(cuda_param_constrained_aba_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_impulse_dynamics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(11, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_param_impulse_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(11, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_param_impulse_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_impulse_dynamics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(23, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_impulse_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(23, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_impulse_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_impulse_dynamics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(23, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_impulse_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(23, T)
                            ARTICULUS_FFI_TRETS(4, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_impulse_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_impulse_dynamics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(12, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_param_impulse_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(13, T)
                            ARTICULUS_FFI_TRETS(12, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("restitution")
                        .To(cuda_param_impulse_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(14, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_param_constrained_step_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(14, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_param_constrained_step_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_step_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_step_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_step_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(28, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(cuda_param_constrained_step_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));

            put("articulus.param_constrained_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(18, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_param_constrained_step_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(18, T)
                            ARTICULUS_FFI_TRETS(14, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("contacts_handle")
                        .template Attr<std::int64_t>("param_mask")
                        .template Attr<std::int64_t>("solver")
                        .template Attr<std::int64_t>("max_iterations")
                        .template Attr<ffi::Span<const double>>("settings_f64")
                        .template Attr<double>("dt")
                        .To(cuda_param_constrained_step_vjp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));
        }

    } // namespace

    void register_jax_ffi_cuda_params(nb::dict& targets)
    {
        register_cuda_params_typed<float>(targets);
        register_cuda_params_typed<double>(targets);
    }

} // namespace articulus_py::jax_ffi
