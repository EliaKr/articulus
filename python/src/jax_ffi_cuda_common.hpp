#pragma once

// Shared CUDA device model entry, batch pool, alias-safe binder, and registry declarations
// for Articulus XLA FFI.

#include "cuda_common.hpp"
#include "jax_ffi_common.hpp"
#include "jax_ffi_registry.hpp"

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
        kOpAbaDerivatives = 1ULL << 36,
        kOpRneaDerivatives = 1ULL << 37,
        kOpRneaDerivativesMass = 1ULL << 38,
        kOpStepKeep = 1ULL << 39,
        kOpStepVjpKept = 1ULL << 40,
        kOpInverseMassMatrix = 1ULL << 41,
        kOpRneaKeep = 1ULL << 42,
        kOpRneaVjpKept = 1ULL << 43,
        kOpAbaKeep = 1ULL << 44,
        kOpAbaVjpKept = 1ULL << 45,
        kOpInvMassMatvecKeep = 1ULL << 46,
        kOpInvMassMatvecVjpKept = 1ULL << 47,
        kOpNonlinearEffectsKeep = 1ULL << 48,
        kOpNonlinearEffectsVjpKept = 1ULL << 49,
        kOpGenGravityKeep = 1ULL << 50,
        kOpGenGravityVjpKept = 1ULL << 51,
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
        kOp2CentroidalMomKeep = 1ULL << 55,
        kOp2CentroidalMomVjpKept = 1ULL << 56,
        kOp2CentroidalMapTMvKeep = 1ULL << 57,
        kOp2CentroidalMapTMvVjpKept = 1ULL << 58,
        kOp2CentroidalMomRateKeep = 1ULL << 59,
        kOp2CentroidalMomRateVjpKept = 1ULL << 60,
    };

    // Extended op bitmask for Phase 3 ops (warmed_ops_3).
    enum CudaOpBit3 : std::uint64_t
    {
        kOp3ContactAcc = 1ULL << 0,
        kOp3ContactAccJvp = 1ULL << 1,
        kOp3ContactAccJvpGroup = 1ULL << 2,
        kOp3ContactAccVjp = 1ULL << 3,
        kOp3ContactJtMv = 1ULL << 4,
        kOp3ContactJtMvJvp = 1ULL << 5,
        kOp3ContactJtMvJvpGroup = 1ULL << 6,
        kOp3ContactJtMvVjp = 1ULL << 7,
        kOp3ConstrainedAbaRec = 1ULL << 8,
        kOp3ConstrainedAbaDir = 1ULL << 9,
        kOp3ConstrainedAbaJvpRec = 1ULL << 10,
        kOp3ConstrainedAbaJvpDir = 1ULL << 11,
        kOp3ConstrainedAbaJvpGroupRec = 1ULL << 12,
        kOp3ConstrainedAbaJvpGroupDir = 1ULL << 13,
        kOp3ConstrainedAbaVjpRec = 1ULL << 14,
        kOp3ConstrainedAbaVjpDir = 1ULL << 15,
        kOp3ImpulseRec = 1ULL << 16,
        kOp3ImpulseDir = 1ULL << 17,
        kOp3ImpulseJvpRec = 1ULL << 18,
        kOp3ImpulseJvpDir = 1ULL << 19,
        kOp3ImpulseJvpGroupRec = 1ULL << 20,
        kOp3ImpulseJvpGroupDir = 1ULL << 21,
        kOp3ImpulseVjpRec = 1ULL << 22,
        kOp3ImpulseVjpDir = 1ULL << 23,
        kOp3ConstrainedStepRec = 1ULL << 24,
        kOp3ConstrainedStepDir = 1ULL << 25,
        kOp3ConstrainedStepJvpRec = 1ULL << 26,
        kOp3ConstrainedStepJvpDir = 1ULL << 27,
        kOp3ConstrainedStepJvpGroupRec = 1ULL << 28,
        kOp3ConstrainedStepJvpGroupDir = 1ULL << 29,
        kOp3ConstrainedStepVjpRec = 1ULL << 30,
        kOp3ConstrainedStepVjpDir = 1ULL << 31,
        kOp3Regressor = 1ULL << 32,
        kOp3RegressorAll = 1ULL << 33,
        kOp3GravityJac = 1ULL << 34,
        kOp3JointDynJac = 1ULL << 35,
        kOp3ParamRneaJvp = 1ULL << 36,
        kOp3ParamRneaVjp = 1ULL << 37,
        kOp3ParamAbaJvp = 1ULL << 38,
        kOp3ParamAbaVjp = 1ULL << 39,
        kOp3ParamStepJvp = 1ULL << 40,
        kOp3ParamStepVjp = 1ULL << 41,
        kOp3ParamContactJtMvJvp = 1ULL << 42,
        kOp3ParamContactJtMvVjp = 1ULL << 43,
        kOp3ParamConstrainedAbaJvpRec = 1ULL << 44,
        kOp3ParamConstrainedAbaJvpDir = 1ULL << 45,
        kOp3ParamConstrainedAbaVjpRec = 1ULL << 46,
        kOp3ParamConstrainedAbaVjpDir = 1ULL << 47,
        kOp3ParamImpulseJvpRec = 1ULL << 48,
        kOp3ParamImpulseJvpDir = 1ULL << 49,
        kOp3ParamImpulseVjpRec = 1ULL << 50,
        kOp3ParamImpulseVjpDir = 1ULL << 51,
        kOp3ParamConstrainedStepJvpRec = 1ULL << 52,
        kOp3ParamConstrainedStepJvpDir = 1ULL << 53,
        kOp3ParamConstrainedStepVjpRec = 1ULL << 54,
        kOp3ParamConstrainedStepVjpDir = 1ULL << 55,
        kOp3PackModelParams = 1ULL << 56,
        kOp3ConstrainedAbaKeepRec = 1ULL << 57,
        kOp3ConstrainedAbaKeepDir = 1ULL << 58,
        kOp3ConstrainedAbaVjpKeptRec = 1ULL << 59,
        kOp3ConstrainedAbaVjpKeptDir = 1ULL << 60,
    };

    // Extended op bitmask for kept-factor contact ops (warmed_ops_4).
    enum CudaOpBit4 : std::uint64_t
    {
        kOp4ImpulseKeepRec = 1ULL << 0,
        kOp4ImpulseKeepDir = 1ULL << 1,
        kOp4ImpulseVjpKeptRec = 1ULL << 2,
        kOp4ImpulseVjpKeptDir = 1ULL << 3,
        kOp4ConstrainedStepKeepRec = 1ULL << 4,
        kOp4ConstrainedStepKeepDir = 1ULL << 5,
        kOp4ConstrainedStepVjpKeptRec = 1ULL << 6,
        kOp4ConstrainedStepVjpKeptDir = 1ULL << 7,
    };

    struct CudaSlotKey
    {
        int batch_size { 0 };
        std::int64_t contacts_handle { 0 };
        std::uint32_t param_mask { 0 };

        bool operator==(const CudaSlotKey& other) const noexcept
        {
            return batch_size == other.batch_size && contacts_handle == other.contacts_handle
                && param_mask == other.param_mask;
        }
    };

    struct CudaSlotKeyHash
    {
        std::size_t operator()(const CudaSlotKey& k) const noexcept
        {
            std::size_t h = std::hash<int> { }(k.batch_size);
            auto mix = [&](std::size_t v) {
                h ^= v * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
            };
            mix(std::hash<std::int64_t> { }(k.contacts_handle));
            mix(std::hash<std::uint32_t> { }(k.param_mask));
            return h;
        }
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
        cudaEvent_t done_event { nullptr };
        cudaStream_t last_stream { nullptr };
        cu::Batch<T> batch;
        std::uint64_t warmed_ops { 0 };
        std::uint64_t warmed_ops_hi { 0 };
        std::uint64_t warmed_ops_3 { 0 };
        std::uint64_t warmed_ops_4 { 0 };
        std::uint32_t param_overrides_warmed { 0 };
        bool contacts_attached { false };
        bool ext_forces_allocated { false };
        bool ext_force_tangents_allocated { false };

        struct ScratchBuf
        {
            T* ptr { nullptr };
            std::size_t cap { 0 };
        };
        ScratchBuf scratch[10];

        CudaBatchSlot(const cu::DeviceModel<T>& device_model, int batch_size) :
            batch(device_model, batch_size, cu::LaunchConfig::automatic_config())
        {
            const cudaError_t ev_err
                = cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming);
            if (ev_err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(ev_err));
            }
            const articulus::BatchState<T> initial(device_model.host_model(), batch_size);
            batch.upload_state(initial);
            batch.upload_tau(initial);
        }

        ~CudaBatchSlot()
        {
            if (done_event != nullptr) {
                cudaEventDestroy(done_event);
                done_event = nullptr;
            }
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

        void ensure_contacts_attached(const articulus::ContactSet<T>& contacts)
        {
            if (!contacts_attached) {
                batch.upload_contacts(contacts);
                contacts_attached = true;
            }
        }

        void ensure_params_warmed(const articulus::Model<T>& host_model, std::uint32_t param_mask)
        {
            const std::uint32_t missing = param_mask & ~param_overrides_warmed;
            if (missing == 0) {
                return;
            }
            const int B = batch.batch_size();
            const int nb = host_model.num_bodies();
            const int nv = host_model.nv();
            if (missing & kParamInertia) {
                std::vector<articulus::SpatialInertia<T>> inertias(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nb));
                const auto& src = host_model.inertia();
                for (int r = 0; r < B; ++r) {
                    std::copy_n(
                        src.begin(), nb, inertias.begin() + static_cast<std::size_t>(r) * nb);
                }
                batch.upload_inertias(inertias);
                param_overrides_warmed |= kParamInertia;
            }
            if (missing & (kParamPlacements | kParamTranslations)) {
                std::vector<articulus::SE3<T>> poses(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nb));
                const auto& xtree = host_model.Xtree();
                for (int b = 0; b < nb; ++b) {
                    const articulus::SE3<T> p = xtree[static_cast<std::size_t>(b)].to_pose();
                    for (int r = 0; r < B; ++r) {
                        poses[static_cast<std::size_t>(r) * nb + static_cast<std::size_t>(b)] = p;
                    }
                }
                batch.upload_placements(poses);
                param_overrides_warmed |= (kParamPlacements | kParamTranslations);
            }
            if (missing & kParamGravity) {
                std::vector<articulus::Vec3<T>> grav(
                    static_cast<std::size_t>(B), host_model.gravity());
                batch.upload_gravity(grav);
                param_overrides_warmed |= kParamGravity;
            }
            if ((missing & kParamArmature) && nv > 0) {
                std::vector<T> arm(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nv), T(0));
                if (static_cast<int>(host_model.armature().size()) == nv) {
                    for (int r = 0; r < B; ++r) {
                        std::copy_n(host_model.armature().begin(), nv,
                            arm.begin() + static_cast<std::size_t>(r) * nv);
                    }
                }
                batch.upload_armature(arm);
                param_overrides_warmed |= kParamArmature;
            }
            if ((missing & kParamDamping) && nv > 0) {
                std::vector<T> damp(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nv), T(0));
                if (static_cast<int>(host_model.damping().size()) == nv) {
                    for (int r = 0; r < B; ++r) {
                        std::copy_n(host_model.damping().begin(), nv,
                            damp.begin() + static_cast<std::size_t>(r) * nv);
                    }
                }
                batch.upload_damping(damp);
                param_overrides_warmed |= kParamDamping;
            }
            if ((missing & kParamFriction) && nv > 0) {
                std::vector<T> fric(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nv), T(0));
                std::vector<T> fvel(
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(nv), T(1));
                if (static_cast<int>(host_model.friction().size()) == nv) {
                    for (int r = 0; r < B; ++r) {
                        std::copy_n(host_model.friction().begin(), nv,
                            fric.begin() + static_cast<std::size_t>(r) * nv);
                    }
                }
                if (static_cast<int>(host_model.friction_velocity().size()) == nv) {
                    bool all_pos = true;
                    for (int k = 0; k < nv; ++k) {
                        if (!(host_model.friction_velocity()[static_cast<std::size_t>(k)] > T(0))) {
                            all_pos = false;
                            break;
                        }
                    }
                    if (all_pos) {
                        for (int r = 0; r < B; ++r) {
                            std::copy_n(host_model.friction_velocity().begin(), nv,
                                fvel.begin() + static_cast<std::size_t>(r) * nv);
                        }
                    }
                }
                batch.upload_friction(fric, fvel);
                param_overrides_warmed |= kParamFriction;
            }
        }
    };

    template <class T> struct PerDeviceModel
    {
        int device_id;
        cu::DeviceModel<T> device_model;
        std::mutex slots_mutex;
        std::unordered_map<CudaSlotKey, std::unique_ptr<CudaBatchSlot<T>>, CudaSlotKeyHash> slots;

        PerDeviceModel(int dev_id, const articulus::Model<T>& host_model) :
            device_id(dev_id), device_model(host_model)
        { }

        ~PerDeviceModel()
        {
            const DeviceGuard guard(device_id);
            slots.clear();
        }

        PerDeviceModel(const PerDeviceModel&) = delete;
        PerDeviceModel& operator=(const PerDeviceModel&) = delete;

        CudaBatchSlot<T>& get_or_create_slot(
            int batch_size, std::int64_t contacts_handle = 0, std::uint32_t param_mask = 0)
        {
            std::lock_guard<std::mutex> lock(slots_mutex);
            const CudaSlotKey key { batch_size, contacts_handle, param_mask };
            auto& ptr = slots[key];
            if (!ptr) {
                const DeviceGuard guard(device_id);
                ptr = std::make_unique<CudaBatchSlot<T>>(device_model, batch_size);
            }
            return *ptr;
        }

        CudaBatchSlot<T>* find_slot(
            int batch_size, std::int64_t contacts_handle = 0, std::uint32_t param_mask = 0)
        {
            std::lock_guard<std::mutex> lock(slots_mutex);
            const CudaSlotKey key { batch_size, contacts_handle, param_mask };
            auto it = slots.find(key);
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
        static constexpr int kMaxBindings = 32;

        FfiBatchBinder(cu::Batch<T>& batch, cudaStream_t stream) :
            batch_(batch), stream_(stream) { }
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
            push_range({ ptr, size });
        }

        void bind_output(cu::BatchArray array, T* data)
        {
            const std::size_t size = batch_.array_size(array);
            if (overlaps(data, size)) {
                if (num_deferred_ >= kMaxBindings) {
                    throw std::runtime_error("FfiBatchBinder deferred output limit exceeded");
                }
                deferred_outputs_[num_deferred_++] = { array, data };
                return;
            }
            batch_.bind(array, data);
            push_range({ data, size });
        }

        void flush_deferred_outputs()
        {
            for (int i = 0; i < num_deferred_; ++i) {
                const auto [array, dst] = deferred_outputs_[i];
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

        void push_range(Range r)
        {
            if (num_ranges_ >= kMaxBindings) {
                throw std::runtime_error("FfiBatchBinder binding limit exceeded");
            }
            ranges_[num_ranges_++] = r;
        }

        bool overlaps(const T* data, std::size_t size) const
        {
            if (size == 0) {
                return false;
            }
            const std::less<const T*> lt { };
            for (int i = 0; i < num_ranges_; ++i) {
                const Range& r = ranges_[i];
                if (r.size != 0 && lt(data, r.begin + r.size) && lt(r.begin, data + size)) {
                    return true;
                }
            }
            return false;
        }

        cu::Batch<T>& batch_;
        cudaStream_t stream_;
        Range ranges_[kMaxBindings];
        int num_ranges_ { 0 };
        std::pair<cu::BatchArray, T*> deferred_outputs_[kMaxBindings];
        int num_deferred_ { 0 };
    };

    inline bool is_stream_capturing(cudaStream_t stream)
    {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
            return false;
        }
        return status != cudaStreamCaptureStatusNone;
    }

    // Serializes access to a shared CudaBatchSlot on the host AND orders its
    // internal device scratch across distinct CUDA streams via a non-timing event.
    // On single-stream XLA execution (the common case), last_stream == stream so
    // cudaStreamWaitEvent is skipped.
    template <class T> class CudaSlotLock
    {
    public:
        CudaSlotLock(CudaBatchSlot<T>& slot, cudaStream_t stream) :
            lock_(slot.mutex), slot_(slot), stream_(stream)
        {
            if (stream_ != nullptr && slot_.done_event != nullptr && slot_.last_stream != nullptr
                && slot_.last_stream != stream_ && !is_stream_capturing(stream_)) {
                cudaStreamWaitEvent(stream_, slot_.done_event, 0);
            }
        }

        ~CudaSlotLock()
        {
            if (stream_ != nullptr && slot_.done_event != nullptr
                && !is_stream_capturing(stream_)) {
                cudaEventRecord(slot_.done_event, stream_);
                slot_.last_stream = stream_;
            }
        }

        CudaSlotLock(const CudaSlotLock&) = delete;
        CudaSlotLock& operator=(const CudaSlotLock&) = delete;

    private:
        std::lock_guard<std::mutex> lock_;
        CudaBatchSlot<T>& slot_;
        cudaStream_t stream_;
    };

    template <class T> inline const T* opt_cuda_ptr(const ffi::Buffer<ffi_dtype_v<T>>& buf)
    {
        return buf.element_count() > 0 ? buf.typed_data() : nullptr;
    }

    template <class T> class FfiParamBinder
    {
    public:
        explicit FfiParamBinder(cu::Batch<T>& batch) : batch_(batch) { }
        ~FfiParamBinder() { batch_.unbind_parameters(); }
        FfiParamBinder(const FfiParamBinder&) = delete;
        FfiParamBinder& operator=(const FfiParamBinder&) = delete;

    private:
        cu::Batch<T>& batch_;
    };

    template <class T>
    inline void bind_cuda_params(cu::Batch<T>& batch, const ffi::Buffer<ffi_dtype_v<T>>& p_ci,
        const ffi::Buffer<ffi_dtype_v<T>>& p_xtree, const ffi::Buffer<ffi_dtype_v<T>>& p_tol,
        const ffi::Buffer<ffi_dtype_v<T>>& p_grav, const ffi::Buffer<ffi_dtype_v<T>>& p_arm,
        const ffi::Buffer<ffi_dtype_v<T>>& p_damp, const ffi::Buffer<ffi_dtype_v<T>>& p_fric,
        const ffi::Buffer<ffi_dtype_v<T>>& p_fvel)
    {
        static_assert(
            sizeof(articulus::CompactInertia<T>) == 10 * sizeof(T), "CompactInertia layout");
        static_assert(
            sizeof(articulus::SpatialTransform<T>) == 12 * sizeof(T), "SpatialTransform layout");
        static_assert(sizeof(articulus::Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
        const T* tol_ptr = p_tol.element_count() > 0 ? p_tol.typed_data() : nullptr;
        if (p_ci.element_count() > 0) {
            batch.bind_compact_inertias_device(
                reinterpret_cast<const articulus::CompactInertia<T>*>(p_ci.typed_data()), tol_ptr);
        }
        if (p_xtree.element_count() > 0) {
            batch.bind_placements_device(
                reinterpret_cast<const articulus::SpatialTransform<T>*>(p_xtree.typed_data()),
                tol_ptr);
        }
        if (p_grav.element_count() > 0) {
            batch.bind_gravity_device(
                reinterpret_cast<const articulus::Vec3<T>*>(p_grav.typed_data()));
        }
        if (p_arm.element_count() > 0) {
            batch.bind_armature_device(p_arm.typed_data());
        }
        if (p_damp.element_count() > 0) {
            batch.bind_damping_device(p_damp.typed_data());
        }
        if (p_fric.element_count() > 0) {
            batch.bind_friction_device(p_fric.typed_data(), p_fvel.typed_data());
        }
    }

    // Defined once in jax_ffi_cuda.cpp.
    template <class T> HandleRegistry<CudaModelEntry<T>>& cuda_model_registry();
    template <class T> HandleRegistry<const articulus::ContactSet<T>>& cuda_contact_registry();

    // Sub-registrars implemented in separate translation units.
    void register_jax_ffi_cuda_manifold(nb::dict& targets);
    void register_jax_ffi_cuda_dynamics(nb::dict& targets);
    void register_jax_ffi_cuda_kinematics(nb::dict& targets);
    void register_jax_ffi_cuda_contacts(nb::dict& targets);
    void register_jax_ffi_cuda_params(nb::dict& targets);

} // namespace articulus_py::jax_ffi
