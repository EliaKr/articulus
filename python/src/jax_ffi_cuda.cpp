#include "jax_ffi_common.hpp"
#include "jax_ffi_registry.hpp"
#include "cuda_common.hpp"

#include <articulus/algorithm/cuda/rnea.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace articulus_py
{
    namespace jax_ffi
    {
        namespace
        {
            namespace cu = articulus::cuda;

            constexpr std::uint64_t kOpRnea = 1ULL << 0;

            template <class T> struct CudaBatchSlot
            {
                std::mutex mutex;
                cu::Batch<T> batch;
                std::uint64_t warmed_ops { 0 };
                bool ext_forces_allocated { false };

                CudaBatchSlot(const cu::DeviceModel<T>& device_model, int batch_size) :
                    batch(device_model, batch_size, cu::LaunchConfig::automatic_config())
                {
                    const articulus::BatchState<T> initial(device_model.host_model(), batch_size);
                    batch.upload_state(initial);
                    batch.upload_tau(initial);
                }

                CudaBatchSlot(const CudaBatchSlot&) = delete;
                CudaBatchSlot& operator=(const CudaBatchSlot&) = delete;
            };

            template <class T> struct PerDeviceModel
            {
                int device_id;
                cu::DeviceModel<T> device_model;
                std::mutex slots_mutex;
                std::unordered_map<int, std::unique_ptr<CudaBatchSlot<T>>> slots;

                PerDeviceModel(int dev_id, const articulus::Model<T>& host_model) :
                    device_id(dev_id),
                    device_model(host_model)
                { }

                ~PerDeviceModel()
                {
                    const DeviceGuard guard(device_id);
                    slots.clear();
                }

                PerDeviceModel(const PerDeviceModel&) = delete;
                PerDeviceModel& operator=(const PerDeviceModel&) = delete;

                CudaBatchSlot<T>& get_or_create_slot(int batch_size)
                {
                    std::lock_guard<std::mutex> lock(slots_mutex);
                    auto& ptr = slots[batch_size];
                    if (!ptr) {
                        const DeviceGuard guard(device_id);
                        ptr = std::make_unique<CudaBatchSlot<T>>(device_model, batch_size);
                    }
                    return *ptr;
                }

                CudaBatchSlot<T>* find_slot(int batch_size)
                {
                    std::lock_guard<std::mutex> lock(slots_mutex);
                    auto it = slots.find(batch_size);
                    return it != slots.end() ? it->second.get() : nullptr;
                }
            };

            template <class T> struct CudaModelEntry
            {
                articulus::Model<T> host_model;
                std::mutex devices_mutex;
                std::unordered_map<int, std::shared_ptr<PerDeviceModel<T>>> devices;

                explicit CudaModelEntry(articulus::Model<T> snapshot) :
                    host_model(std::move(snapshot))
                { }

                std::shared_ptr<PerDeviceModel<T>> get_or_create_device(int device_id)
                {
                    std::lock_guard<std::mutex> lock(devices_mutex);
                    auto& ptr = devices[device_id];
                    if (!ptr) {
                        const DeviceGuard guard(device_id);
                        ptr = std::make_shared<PerDeviceModel<T>>(device_id, host_model);
                    }
                    return ptr;
                }

                std::shared_ptr<PerDeviceModel<T>> find_device(int device_id)
                {
                    std::lock_guard<std::mutex> lock(devices_mutex);
                    auto it = devices.find(device_id);
                    return it != devices.end() ? it->second : nullptr;
                }
            };

            template <class T> HandleRegistry<CudaModelEntry<T>>& cuda_model_registry()
            {
                static HandleRegistry<CudaModelEntry<T>> registry;
                return registry;
            }

            template <class T> HandleRegistry<const articulus::ContactSet<T>>& cuda_contact_registry()
            {
                static HandleRegistry<const articulus::ContactSet<T>> registry;
                return registry;
            }

            // Binds XLA input/output device buffers onto a pre-warmed cu::Batch<T> with zero
            // allocations. If two XLA buffers alias (e.g. shared zero tensor for v and a),
            // falls back to an async D2D copy into the batch's own pre-allocated array on `stream`,
            // which remains 100% CUDA command-buffer (graph) compatible.
            template <class T> class FfiBatchBinder
            {
            public:
                FfiBatchBinder(cu::Batch<T>& batch, cudaStream_t stream) :
                    batch_(batch),
                    stream_(stream)
                { }

                ~FfiBatchBinder() { batch_.unbind_all(); }

                FfiBatchBinder(const FfiBatchBinder&) = delete;
                FfiBatchBinder& operator=(const FfiBatchBinder&) = delete;

                void bind_input(cu::BatchArray array, const T* data)
                {
                    if (data == nullptr) {
                        return;
                    }
                    const std::size_t size = batch_.array_size(array);
                    T* ptr = const_cast<T*>(data);
                    if (overlaps(ptr, size)) {
                        T* own = batch_.array_data(array);
                        const std::size_t dims = batch_.array_dims(array);
                        copy_rows(own, ptr, static_cast<int>(dims), batch_.batch_size(), stream_);
                        if (array == cu::BatchArray::external_forces
                            || array == cu::BatchArray::external_force_tangents
                            || array == cu::BatchArray::contact_forces
                            || array == cu::BatchArray::contact_force_tangents) {
                            batch_.bind(array, own);
                        }
                        return;
                    }
                    batch_.bind(array, ptr);
                    ranges_.push_back({ ptr, size });
                }

                void bind_output(cu::BatchArray array, T* data)
                {
                    const std::size_t size = batch_.array_size(array);
                    if (overlaps(data, size)) {
                        deferred_outputs_.push_back({ array, data });
                        return;
                    }
                    batch_.bind(array, data);
                    ranges_.push_back({ data, size });
                }

                void flush_deferred_outputs()
                {
                    for (const auto& [array, dst] : deferred_outputs_) {
                        const std::size_t dims = batch_.array_dims(array);
                        copy_rows(dst, batch_.array_data(array), static_cast<int>(dims),
                            batch_.batch_size(), stream_);
                    }
                }

            private:
                struct Range
                {
                    const T* begin;
                    std::size_t size;
                };

                bool overlaps(const T* data, std::size_t size) const
                {
                    const std::less<const T*> lt { };
                    return std::any_of(ranges_.begin(), ranges_.end(), [&](const Range& r) {
                        return size != 0 && r.size != 0 && lt(data, r.begin + r.size)
                            && lt(r.begin, data + size);
                    });
                }

                cu::Batch<T>& batch_;
                cudaStream_t stream_;
                std::vector<Range> ranges_;
                std::vector<std::pair<cu::BatchArray, T*>> deferred_outputs_;
            };

            inline bool is_stream_capturing(cudaStream_t stream)
            {
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
                    return false;
                }
                return status != cudaStreamCaptureStatusNone;
            }

            template <class T>
            void warmup_rnea(
                PerDeviceModel<T>& dev, CudaBatchSlot<T>& slot, bool need_ext, cudaStream_t stream)
            {
                const DeviceGuard guard(dev.device_id);
                if (need_ext && !slot.ext_forces_allocated) {
                    (void)slot.batch.array_data(cu::BatchArray::external_forces);
                    slot.ext_forces_allocated = true;
                }
                if ((slot.warmed_ops & kOpRnea) == 0) {
                    cu::rnea(dev.device_model, slot.batch, stream);
                    slot.warmed_ops |= kOpRnea;
                }
            }

            template <class T>
            ffi::Error rnea_cuda_initialize(cudaStream_t stream, std::int32_t device_ordinal,
                ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>>,
                ffi::Buffer<ffi_dtype_v<T>>, ffi::Buffer<ffi_dtype_v<T>> external_forces,
                ffi::ResultBuffer<ffi_dtype_v<T>>, std::int64_t model_handle, std::int64_t)
            {
                return run_ffi([&]() -> ffi::Error {
                    const std::int64_t batch = leading_batch(q);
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
                    warmup_rnea(*dev, slot, external_forces.element_count() > 0, stream);
                    return ffi::Error::Success();
                });
            }

            template <class T>
            ffi::Error rnea_cuda_execute(cudaStream_t stream, std::int32_t device_ordinal,
                ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
                ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> external_forces,
                ffi::ResultBuffer<ffi_dtype_v<T>> tau, std::int64_t model_handle, std::int64_t)
            {
                return run_ffi([&]() -> ffi::Error {
                    const std::int64_t batch = leading_batch(q);
                    if (batch == 0) {
                        return ffi::Error::Success();
                    }
                    auto entry = cuda_model_registry<T>().get(model_handle);
                    if (!entry) {
                        return invalid_handle_error("CUDA model", model_handle);
                    }
                    const bool has_ext = external_forces.element_count() > 0;
                    auto dev = entry->find_device(device_ordinal);
                    CudaBatchSlot<T>* slot = dev ? dev->find_slot(static_cast<int>(batch)) : nullptr;
                    if (!dev || !slot || (slot->warmed_ops & kOpRnea) == 0
                        || (has_ext && !slot->ext_forces_allocated)) {
                        if (is_stream_capturing(stream)) {
                            return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                                "articulus CUDA FFI rnea called during stream capture without "
                                "initialization");
                        }
                        dev = entry->get_or_create_device(device_ordinal);
                        slot = &dev->get_or_create_slot(static_cast<int>(batch));
                        std::lock_guard<std::mutex> lock(slot->mutex);
                        warmup_rnea(*dev, *slot, has_ext, stream);
                    }

                    const DeviceGuard guard(dev->device_id);
                    std::lock_guard<std::mutex> lock(slot->mutex);
                    FfiBatchBinder<T> binder(slot->batch, stream);
                    binder.bind_input(cu::BatchArray::q, q.typed_data());
                    binder.bind_input(cu::BatchArray::v, v.typed_data());
                    binder.bind_input(cu::BatchArray::a, a.typed_data());
                    if (has_ext) {
                        binder.bind_input(
                            cu::BatchArray::external_forces, external_forces.typed_data());
                    }
                    binder.bind_output(cu::BatchArray::tau, tau->typed_data());
                    cu::rnea(dev->device_model, slot->batch, stream);
                    binder.flush_deferred_outputs();
                    return ffi::Error::Success();
                });
            }

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cuda_init_f32, rnea_cuda_initialize<float>,
                ffi::Ffi::BindInitialize()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Ctx<ffi::DeviceOrdinal>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Ret<ffi::Buffer<ffi::F32>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"));

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cuda_exec_f32, rnea_cuda_execute<float>,
                ffi::Ffi::BindExecute()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Ctx<ffi::DeviceOrdinal>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Ret<ffi::Buffer<ffi::F32>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"),
                { ffi::Traits::kCmdBufferCompatible });

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cuda_init_f64, rnea_cuda_initialize<double>,
                ffi::Ffi::BindInitialize()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Ctx<ffi::DeviceOrdinal>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Ret<ffi::Buffer<ffi::F64>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"));

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cuda_exec_f64, rnea_cuda_execute<double>,
                ffi::Ffi::BindExecute()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Ctx<ffi::DeviceOrdinal>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Ret<ffi::Buffer<ffi::F64>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"),
                { ffi::Traits::kCmdBufferCompatible });

        } // namespace

        void bind_jax_ffi_cuda(nb::module_& m)
        {
            m.def(
                "_jax_ffi_targets",
                []() {
                    nb::dict targets;
                    targets["articulus.rnea.f32"]
                        = make_ffi_bundle(rnea_cuda_init_f32, rnea_cuda_exec_f32);
                    targets["articulus.rnea.f64"]
                        = make_ffi_bundle(rnea_cuda_init_f64, rnea_cuda_exec_f64);
                    return targets;
                },
                "XLA FFI CUDA handler bundles keyed by custom call target name.");

            m.def(
                "_jax_ffi_register_model",
                [](const PyModel<double>& model) {
                    return cuda_model_registry<double>().insert(
                        std::make_shared<CudaModelEntry<double>>(model.model));
                },
                "model"_a);
            m.def(
                "_jax_ffi_register_model",
                [](const PyModel<float>& model) {
                    return cuda_model_registry<float>().insert(
                        std::make_shared<CudaModelEntry<float>>(model.model));
                },
                "model"_a);

            m.def(
                "_jax_ffi_unregister_model",
                [](std::int64_t handle, bool is_f32) {
                    if (is_f32) {
                        return cuda_model_registry<float>().erase(handle);
                    }
                    return cuda_model_registry<double>().erase(handle);
                },
                "handle"_a, "is_f32"_a);

            m.def(
                "_jax_ffi_clear_registry",
                []() {
                    cuda_model_registry<double>().clear();
                    cuda_model_registry<float>().clear();
                    cuda_contact_registry<double>().clear();
                    cuda_contact_registry<float>().clear();
                },
                "Release all registered CUDA JAX FFI device models, contacts, and pooled batches.");
        }

    } // namespace jax_ffi
} // namespace articulus_py
