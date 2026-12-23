// CUDA XLA FFI handlers for Articulus Phase 2:
// - Frame kinematics (pose, velocity, acceleration) + JVP + VJP + multi-tangent JVP group
// - Frame & body Jacobians + JVP + VJP + multi-tangent JVP group
// - Center of mass (pos/vel/acc) & COM Jacobian + JVP + VJP + multi-tangent JVP group
// - Configuration integrate & difference + JVP + VJP
// - Centroidal dynamics (all 8 ops + JVP + VJP)
// - Multi-tangent dynamics JVP groups (rnea, aba, step)
//
// All targets implement initialize + execute stages and kCmdBufferCompatible for XLA GPU
// command buffers (CUDA graphs).

#include "jax_ffi_cuda_common.hpp"

#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
#include <articulus/algorithm/cuda/centroidal.hpp>
#include <articulus/algorithm/cuda/centroidal_jvp.hpp>
#include <articulus/algorithm/cuda/centroidal_vjp.hpp>
#include <articulus/algorithm/cuda/configuration.hpp>
#include <articulus/algorithm/cuda/configuration_jvp.hpp>
#include <articulus/algorithm/cuda/configuration_vjp.hpp>
#include <articulus/algorithm/cuda/detail/centroidal_center.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/cuda/jacobian.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/step_jvp.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus_py::jax_ffi
{
    namespace
    {
        template <class T> inline T* opt_out_cuda(ffi::ResultBuffer<ffi_dtype_v<T>>& buf)
        {
            return buf->element_count() > 0 ? buf->typed_data() : nullptr;
        }

        template <class T> inline void zero_async(T* ptr, std::size_t elems, cudaStream_t stream)
        {
            if (ptr != nullptr && elems > 0) {
                const cudaError_t err = cudaMemsetAsync(ptr, 0, elems * sizeof(T), stream);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err));
                }
            }
        }

        inline std::vector<int> to_int_vec(ffi::Span<const std::int32_t> span)
        {
            return std::vector<int>(span.begin(), span.end());
        }

        template <class T, class Fn>
        ffi::Error cuda_init_op2(int device_id, std::int64_t model_handle, int batch_size,
            std::uint64_t op_bit2, bool need_ext, bool need_dext, Fn&& warmup_fn)
        {
            return catch_to_ffi_error([&] {
                if (batch_size == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_handle, "model");
                auto per_dev = entry->get_or_create_device(device_id);
                auto& slot = per_dev->get_or_create_slot(batch_size);
                std::lock_guard<std::mutex> lock(slot.mutex);
                const DeviceGuard guard(device_id);
                slot.ensure_ext_storage(need_ext, need_dext);
                const bool need_warm = (slot.warmed_ops_hi & op_bit2) == 0;
                warmup_fn(per_dev->device_model, slot, need_warm);
                if (need_warm) {
                    slot.warmed_ops_hi |= op_bit2;
                }
            });
        }

        template <class T, class Fn>
        ffi::Error cuda_exec_slot2(cudaStream_t stream, int device_id, std::int64_t model_handle,
            int batch_size, Fn&& run_fn)
        {
            return catch_to_ffi_error([&] {
                if (batch_size == 0) {
                    return;
                }
                auto entry = require_handle(cuda_model_registry<T>(), model_handle, "model");
                auto per_dev = entry->find_device(device_id);
                if (!per_dev) {
                    if (is_stream_capturing(stream)) {
                        throw std::runtime_error(
                            "CUDA FFI execute called during stream capture without initialize");
                    }
                    per_dev = entry->get_or_create_device(device_id);
                }
                auto* slot = per_dev->find_slot(batch_size);
                if (!slot) {
                    if (is_stream_capturing(stream)) {
                        throw std::runtime_error(
                            "CUDA FFI execute called during stream capture without batch slot");
                    }
                    slot = &per_dev->get_or_create_slot(batch_size);
                }
                const CudaSlotLock<T> lock(*slot, stream);
                const DeviceGuard guard(device_id);
                run_fn(per_dev->device_model, *slot);
            });
        }

        // ========================================================================================
        // 1. Frame Kinematics
        // ========================================================================================

        template <class T>
        ffi::Error frame_kinematics_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> frames,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const bool has_v = v.element_count() > 0;
            const bool has_a = a.element_count() > 0;
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2FrameKinematics, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    (void)slot.batch.frame_list_device(fvec, stream);
                    if (need_warm) {
                        const std::size_t nf = fvec.size();
                        T* p = slot.ensure_scratch(0, static_cast<std::size_t>(B) * nf * 12u);
                        T* vo = has_v
                            ? slot.ensure_scratch(1, static_cast<std::size_t>(B) * nf * 6u)
                            : nullptr;
                        T* ao = has_a
                            ? slot.ensure_scratch(2, static_cast<std::size_t>(B) * nf * 6u)
                            : nullptr;
                        cu::frame_kinematics(dev, slot.batch, fvec, p, vo, ao, ref, stream);
                    }
                });
        }

        template <class T>
        ffi::Error frame_kinematics_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> pose_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> vel_out, ffi::ResultBuffer<ffi_dtype_v<T>> acc_out,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> frames,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, opt_cuda_ptr<T>(v));
                    binder.bind_input(cu::BatchArray::a, opt_cuda_ptr<T>(a));
                    cu::frame_kinematics(dev, slot.batch, fvec, pose_out->typed_data(),
                        opt_out_cuda<T>(vel_out), opt_out_cuda<T>(acc_out), ref, stream);
                });
        }

        template <class T>
        ffi::Error frame_kinematics_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> frames,
            std::int64_t reference, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const bool has_v = v.element_count() > 0;
            const bool has_a = a.element_count() > 0;
            const std::uint64_t bit
                = group_count > 1 ? kOp2FrameKinematicsJvpGroup : kOp2FrameKinematicsJvp;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    (void)slot.batch.frame_list_device(fvec, stream);
                    if (need_warm) {
                        const std::size_t nf = fvec.size();
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        T* dp = slot.ensure_scratch(0, rows * nf * 6u);
                        T* dvo = has_v ? slot.ensure_scratch(1, rows * nf * 6u) : nullptr;
                        T* dao = has_a ? slot.ensure_scratch(2, rows * nf * 6u) : nullptr;
                        T* zdq = slot.ensure_scratch(3, rows * nv);
                        articulus::TangentGroup<T> tg;
                        tg.count = static_cast<int>(group_count);
                        tg.dq = zdq;
                        tg.dv = has_v ? zdq : nullptr;
                        tg.da = has_a ? zdq : nullptr;
                        cu::frame_kinematics_jvp(dev, slot.batch, fvec, tg, dp, dvo, dao,
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), ref, stream);
                    }
                });
        }

        template <class T>
        ffi::Error frame_kinematics_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> dpose_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> frames, std::int64_t reference, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, opt_cuda_ptr<T>(v));
                    binder.bind_input(cu::BatchArray::a, opt_cuda_ptr<T>(a));
                    articulus::TangentGroup<T> tg;
                    tg.count = static_cast<int>(group_count);
                    tg.dq = dq.typed_data();
                    tg.dv = opt_cuda_ptr<T>(dv);
                    tg.da = opt_cuda_ptr<T>(da);
                    cu::frame_kinematics_jvp(dev, slot.batch, fvec, tg, dpose_out->typed_data(),
                        opt_out_cuda<T>(dvel_out), opt_out_cuda<T>(dacc_out),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                        static_cast<T*>(nullptr), ref, stream);
                });
        }

        template <class T>
        ffi::Error frame_kinematics_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> frames, std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2FrameKinematicsVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    (void)slot.batch.frame_list_device(fvec, stream);
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* zbar = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * fvec.size() * 6u);
                        cu::frame_kinematics_vjp(
                            dev, slot.batch, fvec, zbar, zbar, zbar, ref, stream);
                    }
                });
        }

        template <class T>
        ffi::Error frame_kinematics_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> pose_bar,
            ffi::Buffer<ffi_dtype_v<T>> vel_bar, ffi::Buffer<ffi_dtype_v<T>> acc_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> frames, std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0) {
                return ffi::Error::Success();
            }
            if (fvec.empty()) {
                zero_async(q_bar->typed_data(), q_bar->element_count(), stream);
                zero_async(opt_out_cuda<T>(v_bar), v_bar->element_count(), stream);
                zero_async(opt_out_cuda<T>(a_bar), a_bar->element_count(), stream);
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, opt_cuda_ptr<T>(v));
                    binder.bind_input(cu::BatchArray::a, opt_cuda_ptr<T>(a));
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    if (v_bar->element_count() > 0) {
                        binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    }
                    if (a_bar->element_count() > 0) {
                        binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    }
                    cu::frame_kinematics_vjp(dev, slot.batch, fvec, opt_cuda_ptr<T>(pose_bar),
                        opt_cuda_ptr<T>(vel_bar), opt_cuda_ptr<T>(acc_bar), ref, stream);
                    binder.flush_deferred_outputs();
                });
        }

        // ========================================================================================
        // 2. Frame & Body Jacobians (columns-contiguous: (B, F, nv, 6))
        // ========================================================================================

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> targets,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const std::uint64_t bit = IsFrame ? kOp2FrameJacobian : kOp2BodyJacobian;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if constexpr (IsFrame) {
                        (void)slot.batch.frame_list_device(tvec, stream);
                    } else {
                        (void)slot.batch.body_list_device(tvec, stream);
                    }
                    if (need_warm) {
                        const std::size_t elems = static_cast<std::size_t>(B) * tvec.size()
                            * static_cast<std::size_t>(dev.host_model().nv()) * 6u;
                        T* J = slot.ensure_scratch(0, elems);
                        if constexpr (IsFrame) {
                            cu::frame_jacobian_jvp(
                                dev, slot.batch, tvec, J, static_cast<T*>(nullptr), ref, stream);
                        } else {
                            cu::body_jacobian_jvp(
                                dev, slot.batch, tvec, J, static_cast<T*>(nullptr), ref, stream);
                        }
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>> J_out,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> targets,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    if constexpr (IsFrame) {
                        cu::frame_jacobian_jvp(dev, slot.batch, tvec, J_out->typed_data(),
                            static_cast<T*>(nullptr), ref, stream);
                    } else {
                        cu::body_jacobian_jvp(dev, slot.batch, tvec, J_out->typed_data(),
                            static_cast<T*>(nullptr), ref, stream);
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> targets, std::int64_t reference, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const std::uint64_t bit = IsFrame
                ? (group_count > 1 ? kOp2FrameJacobianJvpGroup : kOp2FrameJacobianJvp)
                : (group_count > 1 ? kOp2BodyJacobianJvpGroup : kOp2BodyJacobianJvp);
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if constexpr (IsFrame) {
                        (void)slot.batch.frame_list_device(tvec, stream);
                    } else {
                        (void)slot.batch.body_list_device(tvec, stream);
                    }
                    const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                    const std::size_t j_elems = static_cast<std::size_t>(B) * tvec.size() * nv * 6u;
                    T* J_tmp = slot.ensure_scratch(0, j_elems);
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        T* dJ_tmp = slot.ensure_scratch(1, rows * tvec.size() * nv * 6u);
                        T* zdq = slot.ensure_scratch(2, rows * nv);
                        articulus::TangentGroup<T> tg;
                        tg.count = static_cast<int>(group_count);
                        tg.dq = zdq;
                        if constexpr (IsFrame) {
                            cu::frame_jacobian_jvp(
                                dev, slot.batch, tvec, tg, J_tmp, dJ_tmp, ref, stream);
                        } else {
                            cu::body_jacobian_jvp(
                                dev, slot.batch, tvec, tg, J_tmp, dJ_tmp, ref, stream);
                        }
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> targets, std::int64_t reference, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                    const std::size_t j_elems = static_cast<std::size_t>(B) * tvec.size() * nv * 6u;
                    T* J_tmp = slot.ensure_scratch(0, j_elems);
                    articulus::TangentGroup<T> tg;
                    tg.count = static_cast<int>(group_count);
                    tg.dq = dq.typed_data();
                    if constexpr (IsFrame) {
                        cu::frame_jacobian_jvp(
                            dev, slot.batch, tvec, tg, J_tmp, dJ_out->typed_data(), ref, stream);
                    } else {
                        cu::body_jacobian_jvp(
                            dev, slot.batch, tvec, tg, J_tmp, dJ_out->typed_data(), ref, stream);
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> targets, std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const std::uint64_t bit = IsFrame ? kOp2FrameJacobianVjp : kOp2BodyJacobianVjp;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if constexpr (IsFrame) {
                        (void)slot.batch.frame_list_device(tvec, stream);
                    } else {
                        (void)slot.batch.body_list_device(tvec, stream);
                    }
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        const std::size_t elems = static_cast<std::size_t>(B) * tvec.size()
                            * static_cast<std::size_t>(dev.host_model().nv()) * 6u;
                        T* zbar = slot.ensure_scratch(0, elems);
                        if constexpr (IsFrame) {
                            cu::frame_jacobian_vjp(dev, slot.batch, tvec, zbar, ref, stream);
                        } else {
                            cu::body_jacobian_vjp(dev, slot.batch, tvec, zbar, ref, stream);
                        }
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> J_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, std::int64_t model_handle, std::int64_t,
            ffi::Span<const std::int32_t> targets, std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0) {
                return ffi::Error::Success();
            }
            if (tvec.empty()) {
                zero_async(q_bar->typed_data(), q_bar->element_count(), stream);
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    if constexpr (IsFrame) {
                        cu::frame_jacobian_vjp(
                            dev, slot.batch, tvec, J_bar.typed_data(), ref, stream);
                    } else {
                        cu::body_jacobian_vjp(
                            dev, slot.batch, tvec, J_bar.typed_data(), ref, stream);
                    }
                    binder.flush_deferred_outputs();
                });
        }

        // ========================================================================================
        // 3. Center of Mass & COM Jacobian
        // ========================================================================================

        template <class T>
        ffi::Error center_of_mass_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2Com, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.array_data(cu::BatchArray::center_of_mass);
                        (void)slot.batch.array_data(cu::BatchArray::center_of_mass_velocity);
                        (void)slot.batch.array_data(cu::BatchArray::center_of_mass_acceleration);
                        cu::center_of_mass(dev, slot.batch, 2, stream);
                    }
                    (void)level;
                });
        }

        template <class T>
        ffi::Error center_of_mass_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> com_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> vel_out, ffi::ResultBuffer<ffi_dtype_v<T>> acc_out,
            std::int64_t model_handle, std::int64_t, std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    if (level >= 1) {
                        binder.bind_input(cu::BatchArray::v, v.typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_input(cu::BatchArray::a, a.typed_data());
                    }
                    binder.bind_output(cu::BatchArray::center_of_mass, com_out->typed_data());
                    if (level >= 1) {
                        binder.bind_output(
                            cu::BatchArray::center_of_mass_velocity, vel_out->typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_output(
                            cu::BatchArray::center_of_mass_acceleration, acc_out->typed_data());
                    }
                    cu::center_of_mass(dev, slot.batch, static_cast<int>(level), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error center_of_mass_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            std::int64_t level, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const std::uint64_t bit = group_count > 1 ? kOp2ComJvpGroup : kOp2ComJvp;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t n3 = static_cast<std::size_t>(B) * 3u;
                    T* c_tmp = slot.ensure_scratch(0, n3);
                    T* v_tmp = slot.ensure_scratch(1, n3);
                    T* a_tmp = slot.ensure_scratch(2, n3);
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        T* zdq = slot.ensure_scratch(3, rows * nv);
                        T* d_tmp = slot.ensure_scratch(4, rows * 3u);
                        articulus::TangentGroup<T> tg;
                        tg.count = static_cast<int>(group_count);
                        tg.dq = zdq;
                        tg.dv = zdq;
                        tg.da = zdq;
                        cu::center_of_mass_jvp(
                            dev, slot.batch, tg, c_tmp, d_tmp, v_tmp, d_tmp, a_tmp, d_tmp, stream);
                    }
                    (void)level;
                });
        }

        template <class T>
        ffi::Error center_of_mass_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> dcom_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out, std::int64_t model_handle, std::int64_t,
            std::int64_t level, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    if (level >= 1) {
                        binder.bind_input(cu::BatchArray::v, v.typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_input(cu::BatchArray::a, a.typed_data());
                    }
                    const std::size_t n3 = static_cast<std::size_t>(B) * 3u;
                    T* c_tmp = slot.ensure_scratch(0, n3);
                    T* v_tmp = level >= 1 ? slot.ensure_scratch(1, n3) : nullptr;
                    T* a_tmp = level >= 2 ? slot.ensure_scratch(2, n3) : nullptr;
                    articulus::TangentGroup<T> tg;
                    tg.count = static_cast<int>(group_count);
                    tg.dq = dq.typed_data();
                    tg.dv = level >= 1 ? opt_cuda_ptr<T>(dv) : nullptr;
                    tg.da = level >= 2 ? opt_cuda_ptr<T>(da) : nullptr;
                    cu::center_of_mass_jvp(dev, slot.batch, tg, c_tmp, dcom_out->typed_data(),
                        v_tmp, level >= 1 ? dvel_out->typed_data() : nullptr, a_tmp,
                        level >= 2 ? dacc_out->typed_data() : nullptr, stream);
                });
        }

        template <class T>
        ffi::Error center_of_mass_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2ComVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* z3 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 3u);
                        cu::center_of_mass_vjp(dev, slot.batch, z3, stream);
                        cu::center_of_mass_velocity_vjp(dev, slot.batch, z3, z3, stream);
                        cu::center_of_mass_acceleration_vjp(dev, slot.batch, z3, z3, z3, stream);
                    }
                    (void)level;
                });
        }

        template <class T>
        ffi::Error center_of_mass_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> com_bar,
            ffi::Buffer<ffi_dtype_v<T>> vel_bar, ffi::Buffer<ffi_dtype_v<T>> acc_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t model_handle, std::int64_t,
            std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    if (level >= 1) {
                        binder.bind_input(cu::BatchArray::v, v.typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_input(cu::BatchArray::a, a.typed_data());
                    }
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    if (level >= 1) {
                        binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    }
                    if (level == 0) {
                        cu::center_of_mass_vjp(dev, slot.batch, com_bar.typed_data(), stream);
                    } else if (level == 1) {
                        cu::center_of_mass_velocity_vjp(dev, slot.batch, opt_cuda_ptr<T>(com_bar),
                            opt_cuda_ptr<T>(vel_bar), stream);
                    } else {
                        cu::center_of_mass_acceleration_vjp(dev, slot.batch,
                            opt_cuda_ptr<T>(com_bar), opt_cuda_ptr<T>(vel_bar),
                            opt_cuda_ptr<T>(acc_bar), stream);
                    }
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2ComJacobian, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t elems = static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(dev.host_model().nv()) * 3u;
                        T* J = slot.ensure_scratch(0, elems);
                        cu::center_of_mass_jacobian_jvp(
                            dev, slot.batch, J, static_cast<T*>(nullptr), stream);
                    }
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>> J_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    zero_async(J_out->typed_data(), J_out->element_count(), stream);
                    cu::center_of_mass_jacobian_jvp(
                        dev, slot.batch, J_out->typed_data(), static_cast<T*>(nullptr), stream);
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t,
            std::int64_t group_count)
        {
            const int B = batch_rows(q);
            const std::uint64_t bit
                = group_count > 1 ? kOp2ComJacobianJvpGroup : kOp2ComJacobianJvp;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                    const std::size_t j_elems = static_cast<std::size_t>(B) * nv * 3u;
                    T* J_tmp = slot.ensure_scratch(0, j_elems);
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        T* dJ_tmp = slot.ensure_scratch(1, rows * nv * 3u);
                        T* zdq = slot.ensure_scratch(2, rows * nv);
                        articulus::TangentGroup<T> tg;
                        tg.count = static_cast<int>(group_count);
                        tg.dq = zdq;
                        cu::center_of_mass_jacobian_jvp(dev, slot.batch, tg, J_tmp, dJ_tmp, stream);
                    }
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out, std::int64_t model_handle, std::int64_t,
            std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                    const std::size_t j_elems = static_cast<std::size_t>(B) * nv * 3u;
                    T* J_tmp = slot.ensure_scratch(0, j_elems);
                    zero_async(J_tmp, j_elems, stream);
                    zero_async(dJ_out->typed_data(), dJ_out->element_count(), stream);
                    articulus::TangentGroup<T> tg;
                    tg.count = static_cast<int>(group_count);
                    tg.dq = dq.typed_data();
                    cu::center_of_mass_jacobian_jvp(
                        dev, slot.batch, tg, J_tmp, dJ_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2ComJacobianVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        const std::size_t elems = static_cast<std::size_t>(B)
                            * static_cast<std::size_t>(dev.host_model().nv()) * 3u;
                        T* zbar = slot.ensure_scratch(0, elems);
                        cu::center_of_mass_jacobian_vjp(dev, slot.batch, zbar, stream);
                    }
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> J_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::center_of_mass_jacobian_vjp(dev, slot.batch, J_bar.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        // ========================================================================================
        // 4. Configuration: integrate & difference
        // ========================================================================================

        template <class T>
        ffi::Error integrate_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t, double dt)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2Integrate, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* qn = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nq());
                        cu::integrate(dev, slot.batch, slot.batch.q_data(), slot.batch.v_data(),
                            static_cast<T>(dt), qn, stream);
                    }
                });
        }

        template <class T>
        ffi::Error integrate_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, std::int64_t model_handle, std::int64_t,
            double dt)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::integrate(dev, slot.batch, q.typed_data(), v.typed_data(),
                        static_cast<T>(dt), q_next->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error integrate_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, double dt)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2IntegrateJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* qn = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nq());
                    if (need_warm) {
                        T* dqn = slot.ensure_scratch(
                            1, static_cast<std::size_t>(B) * dev.host_model().nv());
                        cu::integrate_jvp(dev, slot.batch, slot.batch.q_data(), slot.batch.v_data(),
                            static_cast<T>(dt), slot.batch.v_data(), slot.batch.v_data(), qn, dqn,
                            stream);
                    }
                });
        }

        template <class T>
        ffi::Error integrate_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, std::int64_t model_handle, std::int64_t,
            double dt)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    T* qn_tmp = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nq());
                    cu::integrate_jvp(dev, slot.batch, q.typed_data(), v.typed_data(),
                        static_cast<T>(dt), dq.typed_data(), dv.typed_data(), qn_tmp,
                        dq_next->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error integrate_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, double dt)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2IntegrateVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t n = static_cast<std::size_t>(B) * dev.host_model().nv();
                        T* qb = slot.ensure_scratch(0, n);
                        T* vb = slot.ensure_scratch(1, n);
                        cu::integrate_vjp(dev, slot.batch, slot.batch.q_data(), slot.batch.v_data(),
                            static_cast<T>(dt), slot.batch.v_data(), qb, vb, stream);
                    }
                });
        }

        template <class T>
        ffi::Error integrate_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> qn_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle, std::int64_t,
            double dt)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::integrate_vjp(dev, slot.batch, q.typed_data(), v.typed_data(),
                        static_cast<T>(dt), qn_bar.typed_data(), q_bar->typed_data(),
                        v_bar->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error difference_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2Difference, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* v = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv());
                        cu::difference(
                            dev, slot.batch, slot.batch.q_data(), slot.batch.q_data(), v, stream);
                    }
                });
        }

        template <class T>
        ffi::Error difference_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>> q1,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::difference(dev, slot.batch, q0.typed_data(), q1.typed_data(),
                        v_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error difference_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2DifferenceJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t n = static_cast<std::size_t>(B) * dev.host_model().nv();
                    T* v = slot.ensure_scratch(0, n);
                    if (need_warm) {
                        T* dv = slot.ensure_scratch(1, n);
                        cu::difference_jvp(dev, slot.batch, slot.batch.q_data(),
                            slot.batch.q_data(), slot.batch.v_data(), slot.batch.v_data(), v, dv,
                            stream);
                    }
                });
        }

        template <class T>
        ffi::Error difference_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>> q1,
            ffi::Buffer<ffi_dtype_v<T>> dq0, ffi::Buffer<ffi_dtype_v<T>> dq1,
            ffi::ResultBuffer<ffi_dtype_v<T>> dv_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    T* v_tmp = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nv());
                    cu::difference_jvp(dev, slot.batch, q0.typed_data(), q1.typed_data(),
                        dq0.typed_data(), dq1.typed_data(), v_tmp, dv_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error difference_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2DifferenceVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t n = static_cast<std::size_t>(B) * dev.host_model().nv();
                        T* q0b = slot.ensure_scratch(0, n);
                        T* q1b = slot.ensure_scratch(1, n);
                        cu::difference_vjp(dev, slot.batch, slot.batch.q_data(),
                            slot.batch.q_data(), slot.batch.v_data(), q0b, q1b, stream);
                    }
                });
        }

        template <class T>
        ffi::Error difference_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>> q1,
            ffi::Buffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q0_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q1_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::difference_vjp(dev, slot.batch, q0.typed_data(), q1.typed_data(),
                        v_bar.typed_data(), q0_bar->typed_data(), q1_bar->typed_data(), stream);
                });
        }

        // ========================================================================================
        // 5. Centroidal Dynamics
        // ========================================================================================

        template <class T>
        ffi::Error centroidal_momentum_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMom, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum(dev, slot.batch, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::centroidal_momentum(dev, slot.batch, h_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        T* dh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_jvp(dev, slot.batch, h, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_momentum_jvp(
                        dev, slot.batch, h_tmp, dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* dh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_jvp(dev, slot.batch, h, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::centroidal_momentum_jvp(
                        dev, slot.batch, h_out->typed_data(), dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        T* zbar = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_vjp(dev, slot.batch, zbar, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_momentum_vjp(dev, slot.batch, h_bar.typed_data(), h_tmp, stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_keep_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomKeep, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* c = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::detail::centroidal_momentum_keep_center(dev, slot.batch, h, c, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_keep_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, ffi::ResultBuffer<ffi_dtype_v<T>> center_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::detail::centroidal_momentum_keep_center(
                        dev, slot.batch, h_out->typed_data(), center_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_kept_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomVjpKept, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* c = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::detail::centroidal_momentum_keep_center(dev, slot.batch, h, c, stream);
                        cu::detail::centroidal_momentum_vjp_from_center(
                            dev, slot.batch, c, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_kept_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> center, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::detail::centroidal_momentum_vjp_from_center(
                        dev, slot.batch, center.typed_data(), h_bar.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRate, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        T* dh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_time_variation(dev, slot.batch, h, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_momentum_time_variation(
                        dev, slot.batch, h_tmp, dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* dh = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.da_data();
                        T* ddh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_time_variation_jvp(
                            dev, slot.batch, dh, ddh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> ddh_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    T* dh_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_momentum_time_variation_jvp(
                        dev, slot.batch, dh_tmp, ddh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRateVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* dh = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* zbar = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_time_variation_vjp(
                            dev, slot.batch, zbar, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dh_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    T* dh_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_momentum_time_variation_vjp(
                        dev, slot.batch, dh_bar.typed_data(), dh_tmp, stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMap, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* A = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                        cu::centroidal_map_columns(dev, slot.batch, A, static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>> A_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    cu::centroidal_map_columns(dev, slot.batch, A_out->typed_data(),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t a_elems
                        = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                    T* A_tmp = slot.ensure_scratch(0, a_elems);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        T* dA_tmp = slot.ensure_scratch(1, a_elems);
                        cu::centroidal_map_jvp(dev, slot.batch, A_tmp, dA_tmp,
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    T* A_tmp = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                    cu::centroidal_map_jvp(dev, slot.batch, A_tmp, dA_out->typed_data(),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapVjp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        T* zmap = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                        T* zI = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 36u);
                        cu::centroidal_map_vjp(dev, slot.batch, zmap, zI, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> map_bar,
            ffi::Buffer<ffi_dtype_v<T>> inertia_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::centroidal_map_vjp(dev, slot.batch, opt_cuda_ptr<T>(map_bar),
                        opt_cuda_ptr<T>(inertia_bar), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapState, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* A = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                        T* I = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 36u);
                        T* h = slot.ensure_scratch(2, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_columns(
                            dev, slot.batch, A, static_cast<T*>(nullptr), I, stream);
                        cu::centroidal_momentum(dev, slot.batch, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> A_out, ffi::ResultBuffer<ffi_dtype_v<T>> I_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::centroidal_map_columns(dev, slot.batch, A_out->typed_data(),
                        static_cast<T*>(nullptr), I_out->typed_data(), stream);
                    cu::centroidal_momentum(dev, slot.batch, h_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapStateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t a_elems
                        = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                    T* A_tmp = slot.ensure_scratch(0, a_elems);
                    T* I_tmp = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 36u);
                    T* h_tmp = slot.ensure_scratch(2, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        T* dA = slot.ensure_scratch(3, a_elems);
                        T* dI = slot.ensure_scratch(4, static_cast<std::size_t>(B) * 36u);
                        T* dh = slot.ensure_scratch(5, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_jvp(dev, slot.batch, A_tmp, dA, I_tmp, dI, stream);
                        cu::centroidal_momentum_jvp(dev, slot.batch, h_tmp, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, ffi::ResultBuffer<ffi_dtype_v<T>> dI_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    const std::size_t a_elems
                        = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                    T* A_tmp = slot.ensure_scratch(0, a_elems);
                    T* I_tmp = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 36u);
                    T* h_tmp = slot.ensure_scratch(2, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_map_jvp(dev, slot.batch, A_tmp, dA_out->typed_data(), I_tmp,
                        dI_out->typed_data(), stream);
                    cu::centroidal_momentum_jvp(
                        dev, slot.batch, h_tmp, dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapMv, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_matvec(dev, slot.batch, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    cu::centroidal_map_matvec(dev, slot.batch, h_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.da_data();
                        T* dh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_matvec_jvp(dev, slot.batch, h, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_map_matvec_jvp(
                        dev, slot.batch, h_tmp, dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapMvVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* zbar = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_matvec_vjp(dev, slot.batch, zbar, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, x_bar->typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_map_matvec_vjp(
                        dev, slot.batch, h_bar.typed_data(), h_tmp, stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMv, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_transpose_matvec(dev, slot.batch, zf, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y_out->typed_data());
                    cu::centroidal_map_transpose_matvec(dev, slot.batch, f.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.rnea_jvp_dtau_device();
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_transpose_matvec_jvp(dev, slot.batch, zf, zf, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy_out->typed_data());
                    cu::centroidal_map_transpose_matvec_jvp(
                        dev, slot.batch, f.typed_data(), df.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMvVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.vjp_tau_bar_data();
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* zfb = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_transpose_matvec_vjp(dev, slot.batch, zf, zfb, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> f_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, y_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::centroidal_map_transpose_matvec_vjp(
                        dev, slot.batch, f.typed_data(), f_bar->typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRate, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* dA = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                        cu::centroidal_map_columns(dev, slot.batch, static_cast<T*>(nullptr), dA,
                            static_cast<T*>(nullptr), stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    cu::centroidal_map_columns(dev, slot.batch, static_cast<T*>(nullptr),
                        dA_out->typed_data(), static_cast<T*>(nullptr), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t a_elems
                        = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                    T* dA_tmp = slot.ensure_scratch(0, a_elems);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        T* ddA_tmp = slot.ensure_scratch(1, a_elems);
                        cu::centroidal_map_time_variation_jvp(
                            dev, slot.batch, dA_tmp, ddA_tmp, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> ddA_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    T* dA_tmp = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                    cu::centroidal_map_time_variation_jvp(
                        dev, slot.batch, dA_tmp, ddA_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_vjp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        T* zbar = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv() * 6u);
                        cu::centroidal_map_time_variation_vjp(dev, slot.batch, zbar, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_vjp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dA_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::centroidal_map_time_variation_vjp(
                        dev, slot.batch, dA_bar.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateMv, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_matvec(dev, slot.batch, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    cu::centroidal_map_time_variation_matvec(
                        dev, slot.batch, h_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.da_data();
                        T* dh = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_matvec_jvp(
                            dev, slot.batch, h, dh, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_map_time_variation_matvec_jvp(
                        dev, slot.batch, h_tmp, dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_vjp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateMvVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    T* h = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* zbar = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_matvec_vjp(
                            dev, slot.batch, zbar, h, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_vjp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, x_bar->typed_data());
                    T* h_tmp = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                    cu::centroidal_map_time_variation_matvec_vjp(
                        dev, slot.batch, h_bar.typed_data(), h_tmp, stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateTMv, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_transpose_matvec(
                            dev, slot.batch, zf, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::ResultBuffer<ffi_dtype_v<T>> y_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y_out->typed_data());
                    cu::centroidal_map_time_variation_transpose_matvec(
                        dev, slot.batch, f.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateTMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.rnea_jvp_dtau_device();
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_transpose_matvec_jvp(
                            dev, slot.batch, zf, zf, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy_out, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy_out->typed_data());
                    cu::centroidal_map_time_variation_transpose_matvec_jvp(
                        dev, slot.batch, f.typed_data(), df.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_vjp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateTMvVjp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.vjp_tau_bar_data();
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        T* zf = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* zfb = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_transpose_matvec_vjp(
                            dev, slot.batch, zf, zfb, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_vjp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> y_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> f_bar, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, y_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    cu::centroidal_map_time_variation_transpose_matvec_vjp(
                        dev, slot.batch, f.typed_data(), f_bar->typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        // ========================================================================================
        // 6. Multi-tangent Dynamics JVP Groups (rnea, aba, step)
        // ========================================================================================

        template <class T>
        ffi::Error rnea_jvp_group_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2RneaJvpGroup,
                ext.element_count() > 0, dext.element_count() > 0,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        T* z = slot.ensure_scratch(0, rows * nv);
                        T* out = slot.ensure_scratch(1, rows * nv);
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(z)
                                      .with_dv(z)
                                      .with_da(z);
                        cu::rnea_jvp(dev, slot.batch, tg, out, stream);
                    }
                });
        }

        template <class T>
        ffi::Error rnea_jvp_group_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dtau_out, std::int64_t model_handle, std::int64_t,
            std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, opt_cuda_ptr<T>(ext));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::rnea_jvp(dev, slot.batch, tg, dtau_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error aba_jvp_group_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2AbaJvpGroup,
                ext.element_count() > 0, dext.element_count() > 0,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        T* z = slot.ensure_scratch(0, rows * nv);
                        T* out = slot.ensure_scratch(1, rows * nv);
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(z)
                                      .with_dv(z)
                                      .with_dtau(z);
                        cu::aba_jvp(dev, slot.batch, tg, out, stream);
                    }
                });
        }

        template <class T>
        ffi::Error aba_jvp_group_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> da_out, std::int64_t model_handle, std::int64_t,
            std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, opt_cuda_ptr<T>(ext));
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::aba_jvp(dev, slot.batch, tg, da_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error step_jvp_group_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>> dext, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t, double dt,
            std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2StepJvpGroup,
                ext.element_count() > 0, dext.element_count() > 0,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    const std::size_t nq = static_cast<std::size_t>(dev.host_model().nq());
                    const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                    T* qn = slot.ensure_scratch(0, static_cast<std::size_t>(B) * nq);
                    T* vn = slot.ensure_scratch(1, static_cast<std::size_t>(B) * nv);
                    if (need_warm) {
                        const std::size_t rows
                            = static_cast<std::size_t>(B) * static_cast<std::size_t>(group_count);
                        T* z = slot.ensure_scratch(2, rows * nv);
                        T* dqn = slot.ensure_scratch(3, rows * nv);
                        T* dvn = slot.ensure_scratch(4, rows * nv);
                        auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                      .with_dq(z)
                                      .with_dv(z)
                                      .with_dtau(z);
                        cu::step_jvp(
                            dev, slot.batch, static_cast<T>(dt), tg, qn, vn, dqn, dvn, stream);
                    }
                });
        }

        template <class T>
        ffi::Error step_jvp_group_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dqn_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvn_out,
            std::int64_t model_handle, std::int64_t, double dt, std::int64_t group_count)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::tau, tau.typed_data());
                    binder.bind_input(cu::BatchArray::external_forces, opt_cuda_ptr<T>(ext));
                    T* qn_tmp = slot.ensure_scratch(
                        0, static_cast<std::size_t>(B) * dev.host_model().nq());
                    T* vn_tmp = slot.ensure_scratch(
                        1, static_cast<std::size_t>(B) * dev.host_model().nv());
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_cuda_ptr<T>(dext));
                    cu::step_jvp(dev, slot.batch, static_cast<T>(dt), tg, qn_tmp, vn_tmp,
                        dqn_out->typed_data(), dvn_out->typed_data(), stream);
                });
        }

        // ========================================================================================
        // Fused val+JVP & saved-state VJP handlers (CUDA kinematics & centroidal)
        // ========================================================================================

        template <class T>
        ffi::Error frame_kinematics_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> frames,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2FrameKinematicsJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    (void)slot.batch.frame_list_device(fvec, stream);
                    if (need_warm) {
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        T* ztan = slot.ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                        T* zout = slot.ensure_scratch(
                            1, static_cast<std::size_t>(B) * fvec.size() * 6u);
                        articulus::TangentGroup<T> tg;
                        tg.count = 1;
                        tg.dq = ztan;
                        tg.dv = ztan;
                        tg.da = ztan;
                        cu::frame_kinematics_jvp(dev, slot.batch, fvec, tg, zout, zout, zout,
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), ref, stream);
                    }
                });
        }

        template <class T>
        ffi::Error frame_kinematics_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> pose_out, ffi::ResultBuffer<ffi_dtype_v<T>> vel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> acc_out, ffi::ResultBuffer<ffi_dtype_v<T>> dpose_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out, ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> frames,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto fvec = to_int_vec(frames);
            if (B == 0 || fvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, opt_cuda_ptr<T>(v));
                    binder.bind_input(cu::BatchArray::a, opt_cuda_ptr<T>(a));
                    articulus::TangentGroup<T> tg;
                    tg.count = 1;
                    tg.dq = dq.typed_data();
                    tg.dv = opt_cuda_ptr<T>(dv);
                    tg.da = opt_cuda_ptr<T>(da);
                    cu::frame_kinematics_jvp(dev, slot.batch, fvec, tg, dpose_out->typed_data(),
                        opt_out_cuda<T>(dvel_out), opt_out_cuda<T>(dacc_out),
                        pose_out->typed_data(), opt_out_cuda<T>(vel_out), opt_out_cuda<T>(acc_out),
                        ref, stream);
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> targets,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            const std::uint64_t bit = IsFrame ? kOp2FrameJacobianJvp : kOp2BodyJacobianJvp;
            return cuda_init_op2<T>(device_id, model_handle, B, bit, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if constexpr (IsFrame) {
                        (void)slot.batch.frame_list_device(tvec, stream);
                    } else {
                        (void)slot.batch.body_list_device(tvec, stream);
                    }
                    if (need_warm) {
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        const std::size_t j_elems
                            = static_cast<std::size_t>(B) * tvec.size() * nv * 6u;
                        T* J_tmp = slot.ensure_scratch(0, j_elems);
                        T* dJ_tmp = slot.ensure_scratch(1, j_elems);
                        T* dq_tmp = slot.ensure_scratch(2, static_cast<std::size_t>(B) * nv);
                        articulus::TangentGroup<T> tg;
                        tg.count = 1;
                        tg.dq = dq_tmp;
                        if constexpr (IsFrame) {
                            cu::frame_jacobian_jvp(
                                dev, slot.batch, tvec, tg, J_tmp, dJ_tmp, ref, stream);
                        } else {
                            cu::body_jacobian_jvp(
                                dev, slot.batch, tvec, tg, J_tmp, dJ_tmp, ref, stream);
                        }
                    }
                });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> J_out, ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out,
            std::int64_t model_handle, std::int64_t, ffi::Span<const std::int32_t> targets,
            std::int64_t reference)
        {
            const int B = batch_rows(q);
            const auto tvec = to_int_vec(targets);
            if (B == 0 || tvec.empty()) {
                return ffi::Error::Success();
            }
            const auto ref = decode_reference(reference);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    articulus::TangentGroup<T> tg;
                    tg.count = 1;
                    tg.dq = dq.typed_data();
                    if constexpr (IsFrame) {
                        cu::frame_jacobian_jvp(dev, slot.batch, tvec, tg, J_out->typed_data(),
                            dJ_out->typed_data(), ref, stream);
                    } else {
                        cu::body_jacobian_jvp(dev, slot.batch, tvec, tg, J_out->typed_data(),
                            dJ_out->typed_data(), ref, stream);
                    }
                });
        }

        template <class T>
        ffi::Error center_of_mass_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t, std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2ComJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        T* ztan = slot.ensure_scratch(0, static_cast<std::size_t>(B) * nv);
                        T* z3 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 3u);
                        articulus::TangentGroup<T> tg;
                        tg.count = 1;
                        tg.dq = ztan;
                        tg.dv = ztan;
                        tg.da = ztan;
                        cu::center_of_mass_jvp(dev, slot.batch, tg, z3, z3, z3, z3, z3, z3, stream);
                    }
                    (void)level;
                });
        }

        template <class T>
        ffi::Error center_of_mass_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> com_out, ffi::ResultBuffer<ffi_dtype_v<T>> vel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> acc_out, ffi::ResultBuffer<ffi_dtype_v<T>> dcom_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out, ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out,
            std::int64_t model_handle, std::int64_t, std::int64_t level)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    if (level >= 1) {
                        binder.bind_input(cu::BatchArray::v, v.typed_data());
                    }
                    if (level >= 2) {
                        binder.bind_input(cu::BatchArray::a, a.typed_data());
                    }
                    articulus::TangentGroup<T> tg;
                    tg.count = 1;
                    tg.dq = dq.typed_data();
                    tg.dv = level >= 1 ? opt_cuda_ptr<T>(dv) : nullptr;
                    tg.da = level >= 2 ? opt_cuda_ptr<T>(da) : nullptr;
                    cu::center_of_mass_jvp(dev, slot.batch, tg, com_out->typed_data(),
                        dcom_out->typed_data(), level >= 1 ? vel_out->typed_data() : nullptr,
                        level >= 1 ? dvel_out->typed_data() : nullptr,
                        level >= 2 ? acc_out->typed_data() : nullptr,
                        level >= 2 ? dacc_out->typed_data() : nullptr, stream);
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2ComJacobianJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        const std::size_t nv = static_cast<std::size_t>(dev.host_model().nv());
                        const std::size_t j_elems = static_cast<std::size_t>(B) * nv * 3u;
                        T* J_tmp = slot.ensure_scratch(0, j_elems);
                        T* dJ_tmp = slot.ensure_scratch(1, j_elems);
                        T* dq_tmp = slot.ensure_scratch(2, static_cast<std::size_t>(B) * nv);
                        articulus::TangentGroup<T> tg;
                        tg.count = 1;
                        tg.dq = dq_tmp;
                        cu::center_of_mass_jacobian_jvp(dev, slot.batch, tg, J_tmp, dJ_tmp, stream);
                    }
                });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> J_out, ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    zero_async(J_out->typed_data(), J_out->element_count(), stream);
                    zero_async(dJ_out->typed_data(), dJ_out->element_count(), stream);
                    articulus::TangentGroup<T> tg;
                    tg.count = 1;
                    tg.dq = dq.typed_data();
                    cu::center_of_mass_jacobian_jvp(
                        dev, slot.batch, tg, J_out->typed_data(), dJ_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error integrate_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t, double dt)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2IntegrateJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* qn = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nq());
                        T* dqn = slot.ensure_scratch(
                            1, static_cast<std::size_t>(B) * dev.host_model().nv());
                        cu::integrate_jvp(dev, slot.batch, slot.batch.q_data(), slot.batch.v_data(),
                            static_cast<T>(dt), dqn, dqn, qn, dqn, stream);
                    }
                });
        }

        template <class T>
        ffi::Error integrate_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, ffi::ResultBuffer<ffi_dtype_v<T>> dq_next,
            std::int64_t model_handle, std::int64_t, double dt)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::integrate_jvp(dev, slot.batch, q.typed_data(), v.typed_data(),
                        static_cast<T>(dt), dq.typed_data(), dv.typed_data(), q_next->typed_data(),
                        dq_next->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error difference_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2DifferenceJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* z = slot.ensure_scratch(
                            0, static_cast<std::size_t>(B) * dev.host_model().nv());
                        T* dz = slot.ensure_scratch(
                            1, static_cast<std::size_t>(B) * dev.host_model().nv());
                        cu::difference_jvp(dev, slot.batch, slot.batch.q_data(),
                            slot.batch.q_data(), dz, dz, z, dz, stream);
                    }
                });
        }

        template <class T>
        ffi::Error difference_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>> q1,
            ffi::Buffer<ffi_dtype_v<T>> dq0, ffi::Buffer<ffi_dtype_v<T>> dq1,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_out, ffi::ResultBuffer<ffi_dtype_v<T>> dv_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q0);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    cu::difference_jvp(dev, slot.batch, q0.typed_data(), q1.typed_data(),
                        dq0.typed_data(), dq1.typed_data(), v_out->typed_data(),
                        dv_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_keep_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            const std::size_t kept_n = static_cast<std::size_t>(kept->element_count());
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRateKeep, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* dh = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* ktmp = slot.ensure_scratch(1, kept_n);
                        cu::detail::centroidal_momentum_time_variation_keep_state(
                            dev, slot.batch, dh, ktmp, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_keep_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    cu::detail::centroidal_momentum_time_variation_keep_state(
                        dev, slot.batch, dh_out->typed_data(), kept->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_kept_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            const std::size_t kept_n = static_cast<std::size_t>(kept.element_count());
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRateVjpKept, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        (void)slot.batch.rnea_vjp_v_bar_device();
                        (void)slot.batch.rnea_vjp_a_bar_device();
                        T* z6 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* ktmp = slot.ensure_scratch(1, kept_n);
                        cu::detail::centroidal_momentum_time_variation_keep_state(
                            dev, slot.batch, z6, ktmp, stream);
                        cu::detail::centroidal_momentum_time_variation_vjp_from_state(
                            dev, slot.batch, ktmp, z6, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_kept_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>> dh_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> a_bar,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_v_bar, v_bar->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_a_bar, a_bar->typed_data());
                    cu::detail::centroidal_momentum_time_variation_vjp_from_state(
                        dev, slot.batch, kept.typed_data(), dh_bar.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_val_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMomRateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.da_data();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* z1 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_momentum_time_variation_jvp(dev, slot.batch, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_val_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, ffi::ResultBuffer<ffi_dtype_v<T>> ddh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, da.typed_data());
                    cu::centroidal_momentum_time_variation_jvp(
                        dev, slot.batch, dh_out->typed_data(), ddh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapJvp, false, false,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        const std::size_t a_elems
                            = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                        T* z0 = slot.ensure_scratch(0, a_elems);
                        T* z1 = slot.ensure_scratch(1, a_elems);
                        cu::centroidal_map_jvp(dev, slot.batch, z0, z1, static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> A_out, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    cu::centroidal_map_jvp(dev, slot.batch, A_out->typed_data(),
                        dA_out->typed_data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                        stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapStateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        const std::size_t a_elems
                            = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                        T* z0 = slot.ensure_scratch(0, a_elems);
                        T* z1 = slot.ensure_scratch(1, a_elems);
                        T* z2 = slot.ensure_scratch(2, static_cast<std::size_t>(B) * 36u);
                        cu::centroidal_map_jvp(dev, slot.batch, z0, z1, z2, z2, stream);
                        cu::centroidal_momentum_jvp(dev, slot.batch, z2, z2, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_state_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> A_out, ffi::ResultBuffer<ffi_dtype_v<T>> I_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dI_out, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::centroidal_map_jvp(dev, slot.batch, A_out->typed_data(),
                        dA_out->typed_data(), I_out->typed_data(), dI_out->typed_data(), stream);
                    cu::centroidal_momentum_jvp(
                        dev, slot.batch, h_out->typed_data(), dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_val_jvp_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.da_data();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* z1 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_matvec_jvp(dev, slot.batch, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_val_jvp_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    cu::centroidal_map_matvec_jvp(
                        dev, slot.batch, h_out->typed_data(), dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_keep_init(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMvKeep, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* z1 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::detail::centroidal_map_transpose_matvec_keep_center(
                            dev, slot.batch, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_keep_exec(cudaStream_t stream, int32_t device_id,
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, ffi::ResultBuffer<ffi_dtype_v<T>> center_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y_out->typed_data());
                    cu::detail::centroidal_map_transpose_matvec_keep_center(
                        dev, slot.batch, f.typed_data(), center_out->typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_kept_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMvVjpKept, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.array_data(cu::BatchArray::tau_bar);
                        (void)slot.batch.rnea_vjp_q_bar_device();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* z1 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::detail::centroidal_map_transpose_matvec_vjp_from_center(
                            dev, slot.batch, z0, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_kept_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::Buffer<ffi_dtype_v<T>> center, ffi::Buffer<ffi_dtype_v<T>> y_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> f_bar,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::tau_bar, y_bar.typed_data());
                    binder.bind_output(cu::BatchArray::rnea_vjp_q_bar, q_bar->typed_data());
                    cu::detail::centroidal_map_transpose_matvec_vjp_from_center(dev, slot.batch,
                        center.typed_data(), f.typed_data(), f_bar->typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_val_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapTMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.rnea_jvp_dtau_device();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_transpose_matvec_jvp(dev, slot.batch, z0, z0, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_val_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, ffi::ResultBuffer<ffi_dtype_v<T>> dy_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y_out->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy_out->typed_data());
                    cu::centroidal_map_transpose_matvec_jvp(
                        dev, slot.batch, f.typed_data(), df.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_val_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        const std::size_t a_elems
                            = static_cast<std::size_t>(B) * dev.host_model().nv() * 6u;
                        T* z0 = slot.ensure_scratch(0, a_elems);
                        T* z1 = slot.ensure_scratch(1, a_elems);
                        cu::centroidal_map_time_variation_jvp(dev, slot.batch, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_val_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, ffi::ResultBuffer<ffi_dtype_v<T>> ddA_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    cu::centroidal_map_time_variation_jvp(
                        dev, slot.batch, dA_out->typed_data(), ddA_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_val_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.da_data();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        T* z1 = slot.ensure_scratch(1, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_matvec_jvp(
                            dev, slot.batch, z0, z1, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_val_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, x.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_input(cu::BatchArray::da, dx.typed_data());
                    cu::centroidal_map_time_variation_matvec_jvp(
                        dev, slot.batch, h_out->typed_data(), dh_out->typed_data(), stream);
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_val_jvp_init(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>>,
            ffi::Buffer<ffi_dtype_v<T>>, ffi::ResultBuffer<ffi_dtype_v<T>>,
            ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_init_op2<T>(device_id, model_handle, B, kOp2CentroidalMapRateTMvJvp, false,
                false, [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_warm) {
                    if (need_warm) {
                        (void)slot.batch.dq_data();
                        (void)slot.batch.dv_data();
                        (void)slot.batch.rnea_jvp_dtau_device();
                        T* z0 = slot.ensure_scratch(0, static_cast<std::size_t>(B) * 6u);
                        cu::centroidal_map_time_variation_transpose_matvec_jvp(
                            dev, slot.batch, z0, z0, stream);
                    }
                });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_val_jvp_exec(cudaStream_t stream,
            int32_t device_id, ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, ffi::ResultBuffer<ffi_dtype_v<T>> dy_out,
            std::int64_t model_handle, std::int64_t)
        {
            const int B = batch_rows(q);
            return cuda_exec_slot2<T>(stream, device_id, model_handle, B,
                [&](const cu::DeviceModel<T>& dev, CudaBatchSlot<T>& slot) {
                    FfiBatchBinder<T> binder(slot.batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::dq, dq.typed_data());
                    binder.bind_input(cu::BatchArray::dv, dv.typed_data());
                    binder.bind_output(cu::BatchArray::tau, y_out->typed_data());
                    binder.bind_output(cu::BatchArray::rnea_jvp_dtau, dy_out->typed_data());
                    cu::centroidal_map_time_variation_transpose_matvec_jvp(
                        dev, slot.batch, f.typed_data(), df.typed_data(), stream);
                    binder.flush_deferred_outputs();
                });
        }

        // ========================================================================================
        // Registration
        // ========================================================================================

        template <class T> void register_kinematics_precision(nb::dict& targets, const char* suffix)
        {
            const auto add
                = [&](const char* base, XLA_FFI_Handler* init_h, XLA_FFI_Handler* exec_h) {
                      targets[(std::string("articulus.") + base + "." + suffix).c_str()]
                          = make_ffi_bundle(init_h, exec_h);
                  };

#define REG_CU_MODEL(NAME, N_IN, N_OUT, INIT_FN, EXEC_FN)                                          \
    add(#NAME,                                                                                     \
        ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()                        \
                .template Ctx<ffi::PlatformStream<cudaStream_t>>()                                 \
                .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(N_IN, T)                   \
                    ARTICULUS_FFI_TRETS(N_OUT, T)                                                  \
                .template Attr<std::int64_t>("model_handle")                                       \
                .template Attr<std::int64_t>("threads")                                            \
                .To(INIT_FN<T>)),                                                                  \
        ARTICULUS_FFI_FN(ffi::Ffi::Bind()                                                          \
                .template Ctx<ffi::PlatformStream<cudaStream_t>>()                                 \
                .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(N_IN, T)                   \
                    ARTICULUS_FFI_TRETS(N_OUT, T)                                                  \
                .template Attr<std::int64_t>("model_handle")                                       \
                .template Attr<std::int64_t>("threads")                                            \
                .To(EXEC_FN<T>, { ffi::Traits::kCmdBufferCompatible })))

            // Frame kinematics
            add("frame_kinematics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("frame_kinematics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(frame_kinematics_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(frame_kinematics_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("frame_kinematics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("frame_kinematics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("frames")
                        .template Attr<std::int64_t>("reference")
                        .To(frame_kinematics_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

            // Frame & body Jacobians
            add("frame_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_init<T, true>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_exec<T, true>, { ffi::Traits::kCmdBufferCompatible })));
            add("frame_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(target_jacobian_jvp_init<T, true>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(target_jacobian_jvp_exec<T, true>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("frame_jacobian_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_val_jvp_init<T, true>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_val_jvp_exec<T, true>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("frame_jacobian_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_vjp_init<T, true>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_vjp_exec<T, true>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("body_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_init<T, false>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(1, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_exec<T, false>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("body_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(target_jacobian_jvp_init<T, false>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .template Attr<std::int64_t>("group_count")
                        .To(target_jacobian_jvp_exec<T, false>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("body_jacobian_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_val_jvp_init<T, false>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_val_jvp_exec<T, false>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("body_jacobian_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_vjp_init<T, false>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<ffi::Span<const std::int32_t>>("targets")
                        .template Attr<std::int64_t>("reference")
                        .To(target_jacobian_vjp_exec<T, false>,
                            { ffi::Traits::kCmdBufferCompatible })));

            // Center of mass & COM Jacobian
            add("center_of_mass",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("center_of_mass_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .template Attr<std::int64_t>("group_count")
                        .To(center_of_mass_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .template Attr<std::int64_t>("group_count")
                        .To(center_of_mass_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("center_of_mass_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(6, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_val_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));
            add("center_of_mass_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(6, T)
                            ARTICULUS_FFI_TRETS(3, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("level")
                        .To(center_of_mass_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            REG_CU_MODEL(center_of_mass_jacobian, 1, 1, center_of_mass_jacobian_init,
                center_of_mass_jacobian_exec);
            add("center_of_mass_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(center_of_mass_jacobian_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(center_of_mass_jacobian_jvp_exec<T>,
                            { ffi::Traits::kCmdBufferCompatible })));
            REG_CU_MODEL(center_of_mass_jacobian_val_jvp, 2, 2,
                center_of_mass_jacobian_val_jvp_init, center_of_mass_jacobian_val_jvp_exec);
            REG_CU_MODEL(center_of_mass_jacobian_vjp, 2, 1, center_of_mass_jacobian_vjp_init,
                center_of_mass_jacobian_vjp_exec);

            // Configuration: integrate & difference
            add("integrate",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(2, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("integrate_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("integrate_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_val_jvp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(4, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_val_jvp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("integrate_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_vjp_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(3, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .To(integrate_vjp_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            REG_CU_MODEL(difference, 2, 1, difference_init, difference_exec);
            REG_CU_MODEL(difference_jvp, 4, 1, difference_jvp_init, difference_jvp_exec);
            REG_CU_MODEL(
                difference_val_jvp, 4, 2, difference_val_jvp_init, difference_val_jvp_exec);
            REG_CU_MODEL(difference_vjp, 3, 2, difference_vjp_init, difference_vjp_exec);

            // Centroidal dynamics
            REG_CU_MODEL(
                centroidal_momentum, 2, 1, centroidal_momentum_init, centroidal_momentum_exec);
            REG_CU_MODEL(centroidal_momentum_keep, 2, 2, centroidal_momentum_keep_init,
                centroidal_momentum_keep_exec);
            REG_CU_MODEL(centroidal_momentum_jvp, 4, 1, centroidal_momentum_jvp_init,
                centroidal_momentum_jvp_exec);
            REG_CU_MODEL(centroidal_momentum_val_jvp, 4, 2, centroidal_momentum_val_jvp_init,
                centroidal_momentum_val_jvp_exec);
            REG_CU_MODEL(centroidal_momentum_vjp, 3, 2, centroidal_momentum_vjp_init,
                centroidal_momentum_vjp_exec);
            REG_CU_MODEL(centroidal_momentum_vjp_kept, 4, 2, centroidal_momentum_vjp_kept_init,
                centroidal_momentum_vjp_kept_exec);

            REG_CU_MODEL(centroidal_momentum_time_variation, 3, 1,
                centroidal_momentum_time_variation_init, centroidal_momentum_time_variation_exec);
            REG_CU_MODEL(centroidal_momentum_time_variation_keep, 3, 2,
                centroidal_momentum_time_variation_keep_init,
                centroidal_momentum_time_variation_keep_exec);
            REG_CU_MODEL(centroidal_momentum_time_variation_jvp, 6, 1,
                centroidal_momentum_time_variation_jvp_init,
                centroidal_momentum_time_variation_jvp_exec);
            REG_CU_MODEL(centroidal_momentum_time_variation_val_jvp, 6, 2,
                centroidal_momentum_time_variation_val_jvp_init,
                centroidal_momentum_time_variation_val_jvp_exec);
            REG_CU_MODEL(centroidal_momentum_time_variation_vjp, 4, 3,
                centroidal_momentum_time_variation_vjp_init,
                centroidal_momentum_time_variation_vjp_exec);
            REG_CU_MODEL(centroidal_momentum_time_variation_vjp_kept, 5, 3,
                centroidal_momentum_time_variation_vjp_kept_init,
                centroidal_momentum_time_variation_vjp_kept_exec);

            REG_CU_MODEL(centroidal_map, 1, 1, centroidal_map_init, centroidal_map_exec);
            REG_CU_MODEL(
                centroidal_map_jvp, 2, 1, centroidal_map_jvp_init, centroidal_map_jvp_exec);
            REG_CU_MODEL(centroidal_map_val_jvp, 2, 2, centroidal_map_val_jvp_init,
                centroidal_map_val_jvp_exec);
            REG_CU_MODEL(
                centroidal_map_vjp, 3, 1, centroidal_map_vjp_init, centroidal_map_vjp_exec);

            REG_CU_MODEL(
                centroidal_map_state, 2, 3, centroidal_map_state_init, centroidal_map_state_exec);
            REG_CU_MODEL(centroidal_map_state_jvp, 4, 3, centroidal_map_state_jvp_init,
                centroidal_map_state_jvp_exec);
            REG_CU_MODEL(centroidal_map_state_val_jvp, 4, 6, centroidal_map_state_val_jvp_init,
                centroidal_map_state_val_jvp_exec);

            REG_CU_MODEL(centroidal_map_matvec, 2, 1, centroidal_map_matvec_init,
                centroidal_map_matvec_exec);
            REG_CU_MODEL(centroidal_map_matvec_keep, 2, 2, centroidal_momentum_keep_init,
                centroidal_momentum_keep_exec);
            REG_CU_MODEL(centroidal_map_matvec_jvp, 4, 1, centroidal_map_matvec_jvp_init,
                centroidal_map_matvec_jvp_exec);
            REG_CU_MODEL(centroidal_map_matvec_val_jvp, 4, 2, centroidal_map_matvec_val_jvp_init,
                centroidal_map_matvec_val_jvp_exec);
            REG_CU_MODEL(centroidal_map_matvec_vjp, 3, 2, centroidal_map_matvec_vjp_init,
                centroidal_map_matvec_vjp_exec);
            REG_CU_MODEL(centroidal_map_matvec_vjp_kept, 4, 2, centroidal_momentum_vjp_kept_init,
                centroidal_momentum_vjp_kept_exec);

            REG_CU_MODEL(centroidal_map_transpose_matvec, 2, 1,
                centroidal_map_transpose_matvec_init, centroidal_map_transpose_matvec_exec);
            REG_CU_MODEL(centroidal_map_transpose_matvec_keep, 2, 2,
                centroidal_map_transpose_matvec_keep_init,
                centroidal_map_transpose_matvec_keep_exec);
            REG_CU_MODEL(centroidal_map_transpose_matvec_jvp, 4, 1,
                centroidal_map_transpose_matvec_jvp_init, centroidal_map_transpose_matvec_jvp_exec);
            REG_CU_MODEL(centroidal_map_transpose_matvec_val_jvp, 4, 2,
                centroidal_map_transpose_matvec_val_jvp_init,
                centroidal_map_transpose_matvec_val_jvp_exec);
            REG_CU_MODEL(centroidal_map_transpose_matvec_vjp, 3, 2,
                centroidal_map_transpose_matvec_vjp_init, centroidal_map_transpose_matvec_vjp_exec);
            REG_CU_MODEL(centroidal_map_transpose_matvec_vjp_kept, 4, 2,
                centroidal_map_transpose_matvec_vjp_kept_init,
                centroidal_map_transpose_matvec_vjp_kept_exec);

            REG_CU_MODEL(centroidal_map_time_variation, 2, 1, centroidal_map_time_variation_init,
                centroidal_map_time_variation_exec);
            REG_CU_MODEL(centroidal_map_time_variation_jvp, 4, 1,
                centroidal_map_time_variation_jvp_init, centroidal_map_time_variation_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_val_jvp, 4, 2,
                centroidal_map_time_variation_val_jvp_init,
                centroidal_map_time_variation_val_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_vjp, 3, 2,
                centroidal_map_time_variation_vjp_init, centroidal_map_time_variation_vjp_exec);

            REG_CU_MODEL(centroidal_map_time_variation_matvec, 3, 1,
                centroidal_map_time_variation_matvec_init,
                centroidal_map_time_variation_matvec_exec);
            REG_CU_MODEL(centroidal_map_time_variation_matvec_jvp, 6, 1,
                centroidal_map_time_variation_matvec_jvp_init,
                centroidal_map_time_variation_matvec_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_matvec_val_jvp, 6, 2,
                centroidal_map_time_variation_matvec_val_jvp_init,
                centroidal_map_time_variation_matvec_val_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_matvec_vjp, 4, 3,
                centroidal_map_time_variation_matvec_vjp_init,
                centroidal_map_time_variation_matvec_vjp_exec);

            REG_CU_MODEL(centroidal_map_time_variation_transpose_matvec, 3, 1,
                centroidal_map_time_variation_transpose_matvec_init,
                centroidal_map_time_variation_transpose_matvec_exec);
            REG_CU_MODEL(centroidal_map_time_variation_transpose_matvec_jvp, 6, 1,
                centroidal_map_time_variation_transpose_matvec_jvp_init,
                centroidal_map_time_variation_transpose_matvec_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_transpose_matvec_val_jvp, 6, 2,
                centroidal_map_time_variation_transpose_matvec_val_jvp_init,
                centroidal_map_time_variation_transpose_matvec_val_jvp_exec);
            REG_CU_MODEL(centroidal_map_time_variation_transpose_matvec_vjp, 4, 3,
                centroidal_map_time_variation_transpose_matvec_vjp_init,
                centroidal_map_time_variation_transpose_matvec_vjp_exec);

            // Multi-tangent dynamics JVP groups
            add("rnea_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(rnea_jvp_group_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(rnea_jvp_group_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("aba_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(aba_jvp_group_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(1, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<std::int64_t>("group_count")
                        .To(aba_jvp_group_exec<T>, { ffi::Traits::kCmdBufferCompatible })));
            add("step_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(step_jvp_group_init<T>)),
                ARTICULUS_FFI_FN(ffi::Ffi::Bind()
                        .template Ctx<ffi::PlatformStream<cudaStream_t>>()
                        .template Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_TARGS(8, T)
                            ARTICULUS_FFI_TRETS(2, T)
                        .template Attr<std::int64_t>("model_handle")
                        .template Attr<std::int64_t>("threads")
                        .template Attr<double>("dt")
                        .template Attr<std::int64_t>("group_count")
                        .To(step_jvp_group_exec<T>, { ffi::Traits::kCmdBufferCompatible })));

#undef REG_CU_MODEL
        }

    } // namespace

    void register_jax_ffi_cuda_kinematics(nb::dict& targets)
    {
        register_kinematics_precision<float>(targets, "f32");
        register_kinematics_precision<double>(targets, "f64");
    }

} // namespace articulus_py::jax_ffi
