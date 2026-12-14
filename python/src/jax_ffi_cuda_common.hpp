#pragma once

// Shared CUDA device model entry, batch pool, alias-safe binder, and registry declarations
// for Articulus XLA FFI.

#include "jax_ffi_common.hpp"
#include "jax_ffi_registry.hpp"
#include "cuda_common.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace articulus_py::jax_ffi
{
    namespace cu = articulus::cuda;

    // Bitmask of warmed-up CUDA ops per CudaBatchSlot (ensures zero lazy cudaMalloc or
    // occupancy queries during XLA GPU command buffer / CUDA graph capture).
    enum CudaOpBit : std::uint64_t
    {
        kOpRnea = 1ULL << 0,
        kOpRneaJvp = 1ULL << 1,
        kOpRneaVjp = 1ULL << 2,
        kOpAba = 1ULL << 3,
        kOpAbaJvp = 1ULL << 4,
        kOpAbaVjp = 1ULL << 5,
        kOpForwardVel = 1ULL << 6,
        kOpCrba = 1ULL << 7,
        kOpMassMatvec = 1ULL << 8,
        kOpMassMatvecJvp = 1ULL << 9,
        kOpMassMatvecVjp = 1ULL << 10,
        kOpInvMassMatvec = 1ULL << 11,
        kOpInvMassMatvecJvp = 1ULL << 12,
        kOpInvMassMatvecVjp = 1ULL << 13,
        kOpStep = 1ULL << 14,
        kOpStepJvp = 1ULL << 15,
        kOpStepVjp = 1ULL << 16,
        kOpNonlinearEffects = 1ULL << 17,
        kOpNonlinearEffectsJvp = 1ULL << 18,
        kOpNonlinearEffectsVjp = 1ULL << 19,
        kOpGenGravity = 1ULL << 20,
        kOpGenGravityJvp = 1ULL << 21,
        kOpGenGravityVjp = 1ULL << 22,
        kOpCoriolisMatrix = 1ULL << 23,
        kOpCoriolisMatrixJvp = 1ULL << 24,
        kOpCoriolisMatrixVjp = 1ULL << 25,
        kOpCoriolisMatvec = 1ULL << 26,
        kOpCoriolisMatvecJvp = 1ULL << 27,
        kOpCoriolisMatvecVjp = 1ULL << 28,
        kOpCoriolisTMatvec = 1ULL << 29,
        kOpCoriolisTMatvecJvp = 1ULL << 30,
        kOpCoriolisTMatvecVjp = 1ULL << 31,
        kOpPotentialEnergy = 1ULL << 32,
        kOpPotentialEnergyGrad = 1ULL << 33,
        kOpKineticEnergy = 1ULL << 34,
        kOpKineticEnergyGrad = 1ULL << 35,
    };

    // Extended op bitmask for Phase 2+ ops (warmed_ops_hi).
    enum CudaOpBit2 : std::uint64_t
    {
        kOp2FrameKinematics = 1ULL << 0,
        kOp2FrameKinematicsJvp = 1ULL << 1,
        kOp2FrameKinematicsVjp = 1ULL << 2,
        kOp2FrameKinematicsJvpGroup = 1ULL << 3,
        kOp2FrameJacobian = 1ULL << 4,
        kOp2FrameJacobianJvp = 1ULL << 5,
        kOp2FrameJacobianVjp = 1ULL << 6,
        kOp2FrameJacobianJvpGroup = 1ULL << 7,
        kOp2BodyJacobian = 1ULL << 8,
        kOp2BodyJacobianJvp = 1ULL << 9,
        kOp2BodyJacobianVjp = 1ULL << 10,
        kOp2BodyJacobianJvpGroup = 1ULL << 11,
        kOp2Com = 1ULL << 12,
        kOp2ComJvp = 1ULL << 13,
        kOp2ComVjp = 1ULL << 14,
        kOp2ComJvpGroup = 1ULL << 15,
        kOp2ComJacobian = 1ULL << 16,
        kOp2ComJacobianJvp = 1ULL << 17,
        kOp2ComJacobianVjp = 1ULL << 18,
        kOp2ComJacobianJvpGroup = 1ULL << 19,
        kOp2Integrate = 1ULL << 20,
        kOp2IntegrateJvp = 1ULL << 21,
        kOp2IntegrateVjp = 1ULL << 22,
        kOp2Difference = 1ULL << 23,
        kOp2DifferenceJvp = 1ULL << 24,
        kOp2DifferenceVjp = 1ULL << 25,
        kOp2CentroidalMom = 1ULL << 26,
        kOp2CentroidalMomJvp = 1ULL << 27,
        kOp2CentroidalMomVjp = 1ULL << 28,
        kOp2CentroidalMomRate = 1ULL << 29,
        kOp2CentroidalMomRateJvp = 1ULL << 30,
        kOp2CentroidalMomRateVjp = 1ULL << 31,
        kOp2CentroidalMap = 1ULL << 32,
        kOp2CentroidalMapJvp = 1ULL << 33,
        kOp2CentroidalMapVjp = 1ULL << 34,
        kOp2CentroidalMapState = 1ULL << 35,
        kOp2CentroidalMapStateJvp = 1ULL << 36,
        kOp2CentroidalMapMv = 1ULL << 37,
        kOp2CentroidalMapMvJvp = 1ULL << 38,
        kOp2CentroidalMapMvVjp = 1ULL << 39,
        kOp2CentroidalMapTMv = 1ULL << 40,
        kOp2CentroidalMapTMvJvp = 1ULL << 41,
        kOp2CentroidalMapTMvVjp = 1ULL << 42,
        kOp2CentroidalMapRate = 1ULL << 43,
        kOp2CentroidalMapRateJvp = 1ULL << 44,
        kOp2CentroidalMapRateVjp = 1ULL << 45,
        kOp2CentroidalMapRateMv = 1ULL << 46,
        kOp2CentroidalMapRateMvJvp = 1ULL << 47,
        kOp2CentroidalMapRateMvVjp = 1ULL << 48,
        kOp2CentroidalMapRateTMv = 1ULL << 49,
        kOp2CentroidalMapRateTMvJvp = 1ULL << 50,
        kOp2CentroidalMapRateTMvVjp = 1ULL << 51,
        kOp2RneaJvpGroup = 1ULL << 52,
        kOp2AbaJvpGroup = 1ULL << 53,
        kOp2StepJvpGroup = 1ULL << 54,
    };

    inline articulus::ReferenceFrame decode_reference(std::int64_t code)
    {
        switch (code) {
        case 0:
            return articulus::ReferenceFrame::Local;
        case 1:
            return articulus::ReferenceFrame::LocalWorldAligned;
        case 2:
            return articulus::ReferenceFrame::World;
        default:
            throw std::invalid_argument("invalid ReferenceFrame code");
        }
    }

    template <class T> struct CudaBatchSlot
    {
        std::mutex mutex;
        cu::Batch<T> batch;
        std::uint64_t warmed_ops { 0 };
        std::uint64_t warmed_ops_hi { 0 };
        bool ext_forces_allocated { false };
        bool ext_force_tangents_allocated { false };

        struct ScratchBuf
        {
            T* ptr { nullptr };
            std::size_t cap { 0 };
        };
        ScratchBuf scratch[6];

        CudaBatchSlot(const cu::DeviceModel<T>& device_model, int batch_size) :
            batch(device_model, batch_size, cu::LaunchConfig::automatic_config())
        {
            const articulus::BatchState<T> initial(device_model.host_model(), batch_size);
            batch.upload_state(initial);
            batch.upload_tau(initial);
        }

        ~CudaBatchSlot()
        {
            for (auto& s : scratch) {
                if (s.ptr != nullptr) {
                    cudaFree(s.ptr);
                    s.ptr = nullptr;
                    s.cap = 0;
                }
            }
        }

        CudaBatchSlot(const CudaBatchSlot&) = delete;
        CudaBatchSlot& operator=(const CudaBatchSlot&) = delete;

        T* ensure_scratch(int idx, std::size_t count)
        {
            auto& s = scratch[idx];
            if (count == 0) {
                return s.ptr;
            }
            if (s.cap < count) {
                if (s.ptr != nullptr) {
                    cudaFree(s.ptr);
                    s.ptr = nullptr;
                    s.cap = 0;
                }
                const cudaError_t err = cudaMalloc(&s.ptr, count * sizeof(T));
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("cudaMalloc scratch failed: ") + cudaGetErrorString(err));
                }
                const cudaError_t zerr = cudaMemset(s.ptr, 0, count * sizeof(T));
                if (zerr != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("cudaMemset scratch failed: ") + cudaGetErrorString(zerr));
                }
                s.cap = count;
            }
            return s.ptr;
        }

        void ensure_ext_storage(bool need_ext, bool need_dext)
        {
            if (need_ext && !ext_forces_allocated) {
                (void)batch.array_data(cu::BatchArray::external_forces);
                ext_forces_allocated = true;
            }
            if (need_dext && !ext_force_tangents_allocated) {
                (void)batch.array_data(cu::BatchArray::external_force_tangents);
                ext_force_tangents_allocated = true;
            }
        }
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

        explicit CudaModelEntry(articulus::Model<T> snapshot) : host_model(std::move(snapshot)) { }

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

    template <class T> class FfiBatchBinder
    {
    public:
        FfiBatchBinder(cu::Batch<T>& batch, cudaStream_t stream) : batch_(batch), stream_(stream) { }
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
                copy_rows(
                    dst, batch_.array_data(array), static_cast<int>(dims), batch_.batch_size(),
                    stream_);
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

    template <class T> inline const T* opt_cuda_ptr(const ffi::Buffer<ffi_dtype_v<T>>& buf)
    {
        return buf.element_count() > 0 ? buf.typed_data() : nullptr;
    }

    // Defined once in jax_ffi_cuda.cpp.
    template <class T> HandleRegistry<CudaModelEntry<T>>& cuda_model_registry();
    template <class T> HandleRegistry<const articulus::ContactSet<T>>& cuda_contact_registry();

    // Sub-registrars implemented in separate translation units.
    void register_jax_ffi_cuda_manifold(nb::dict& targets);
    void register_jax_ffi_cuda_dynamics(nb::dict& targets);
    void register_jax_ffi_cuda_kinematics(nb::dict& targets);

} // namespace articulus_py::jax_ffi
