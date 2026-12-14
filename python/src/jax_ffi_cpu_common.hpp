#pragma once

// Shared CPU model entry, workspace pools, and registry declarations for Articulus XLA FFI.

#include "jax_ffi_common.hpp"
#include "jax_ffi_registry.hpp"
#include "common.hpp"

#include <articulus/batch/simd/workspace.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace articulus_py::jax_ffi
{
    struct BatchPoolKey
    {
        int batch_size;
        int threads;
        std::uint32_t param_mask { 0 };

        bool operator==(const BatchPoolKey& other) const noexcept
        {
            return batch_size == other.batch_size && threads == other.threads
                && param_mask == other.param_mask;
        }
    };

    struct BatchPoolKeyHash
    {
        std::size_t operator()(const BatchPoolKey& key) const noexcept
        {
            const std::size_t h1 = std::hash<int> { }(key.batch_size);
            const std::size_t h2 = std::hash<int> { }(key.threads);
            const std::size_t h3 = std::hash<std::uint32_t> { }(key.param_mask);
            std::size_t h = h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
            return h ^ (h3 * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (h << 6) + (h >> 2));
        }
    };

    template <class T> struct ScalarBundle
    {
        articulus::Workspace<T> workspace;
        articulus::JvpWorkspace<T> jvp;
        articulus::VjpWorkspace<T> vjp;
        articulus::DerivativeWorkspace<T> derivatives;
        std::vector<T> tmp_nv;
        std::vector<T> tmp_nv2;
        std::vector<T> tmp_nq;

        explicit ScalarBundle(const articulus::Model<T>& model) :
            workspace(model),
            jvp(model),
            vjp(model),
            derivatives(model),
            tmp_nv(static_cast<std::size_t>(model.nv())),
            tmp_nv2(static_cast<std::size_t>(model.nv())),
            tmp_nq(static_cast<std::size_t>(model.nq()))
        { }
    };

    template <class T> struct BatchBundle
    {
        static constexpr int width = articulus::simd::native_width_v<T>;
        using SimdWorkspace = articulus::simd::Workspace<T, width>;

        SimdWorkspace workspace;
        std::vector<T> tmp_nv;
        std::vector<T> tmp_nv2;
        std::vector<T> tmp_nq;
        std::vector<T> scratch_a;
        std::vector<T> scratch_b;
        std::vector<T> scratch_c;

        BatchBundle(const articulus::Model<T>& model, int batch_size, int threads) :
            workspace(model, batch_size, threads),
            tmp_nv(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(model.nv())),
            tmp_nv2(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(model.nv())),
            tmp_nq(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(model.nq()))
        { }

        T* ensure_scratch(std::vector<T>& buf, std::size_t count)
        {
            if (buf.size() < count) {
                buf.resize(count);
            }
            return buf.data();
        }
    };

    template <class T> struct CpuModelEntry
    {
        static constexpr int width = articulus::simd::native_width_v<T>;
        using SimdWorkspace = articulus::simd::Workspace<T, width>;

        articulus::Model<T> model;

        std::mutex scalar_mutex;
        std::vector<std::unique_ptr<ScalarBundle<T>>> scalar_pool;

        std::mutex batch_mutex;
        std::unordered_map<BatchPoolKey, std::vector<std::unique_ptr<BatchBundle<T>>>,
            BatchPoolKeyHash>
            batch_pool;

        explicit CpuModelEntry(articulus::Model<T> snapshot) : model(std::move(snapshot)) { }
    };

    template <class T> class ScalarLease
    {
    public:
        explicit ScalarLease(std::shared_ptr<CpuModelEntry<T>> entry) : entry_(std::move(entry))
        {
            {
                std::lock_guard<std::mutex> lock(entry_->scalar_mutex);
                if (!entry_->scalar_pool.empty()) {
                    bundle_ = std::move(entry_->scalar_pool.back());
                    entry_->scalar_pool.pop_back();
                }
            }
            if (!bundle_) {
                bundle_ = std::make_unique<ScalarBundle<T>>(entry_->model);
            }
        }

        ~ScalarLease()
        {
            if (entry_ && bundle_) {
                std::lock_guard<std::mutex> lock(entry_->scalar_mutex);
                entry_->scalar_pool.push_back(std::move(bundle_));
            }
        }

        ScalarLease(const ScalarLease&) = delete;
        ScalarLease& operator=(const ScalarLease&) = delete;

        ScalarBundle<T>& operator*() noexcept { return *bundle_; }
        ScalarBundle<T>* operator->() noexcept { return bundle_.get(); }
        const articulus::Model<T>& model() const noexcept { return entry_->model; }

    private:
        std::shared_ptr<CpuModelEntry<T>> entry_;
        std::unique_ptr<ScalarBundle<T>> bundle_;
    };

    template <class T> class BatchLease
    {
    public:
        using SimdWorkspace = typename CpuModelEntry<T>::SimdWorkspace;

        BatchLease(std::shared_ptr<CpuModelEntry<T>> entry, int batch_size, int threads,
            std::uint32_t param_mask = 0) :
            entry_(std::move(entry)),
            key_ { batch_size, threads, param_mask }
        {
            {
                std::lock_guard<std::mutex> lock(entry_->batch_mutex);
                auto it = entry_->batch_pool.find(key_);
                if (it != entry_->batch_pool.end() && !it->second.empty()) {
                    bundle_ = std::move(it->second.back());
                    it->second.pop_back();
                }
            }
            if (!bundle_) {
                bundle_ = std::make_unique<BatchBundle<T>>(
                    entry_->model, key_.batch_size, key_.threads);
            }
        }

        ~BatchLease()
        {
            if (entry_ && bundle_) {
                std::lock_guard<std::mutex> lock(entry_->batch_mutex);
                entry_->batch_pool[key_].push_back(std::move(bundle_));
            }
        }

        BatchLease(const BatchLease&) = delete;
        BatchLease& operator=(const BatchLease&) = delete;

        SimdWorkspace& operator*() noexcept { return bundle_->workspace; }
        SimdWorkspace* operator->() noexcept { return &bundle_->workspace; }
        BatchBundle<T>& bundle() noexcept { return *bundle_; }
        const articulus::Model<T>& model() const noexcept { return entry_->model; }

    private:
        std::shared_ptr<CpuModelEntry<T>> entry_;
        BatchPoolKey key_;
        std::unique_ptr<BatchBundle<T>> bundle_;
    };

    // Defined once in jax_ffi_cpu.cpp so all CPU FFI translation units share the exact same
    // registries.
    template <class T> HandleRegistry<CpuModelEntry<T>>& cpu_model_registry();
    template <class T> HandleRegistry<const articulus::ContactSet<T>>& cpu_contact_registry();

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

    template <class T, int Width>
    inline void upload_cpu_params(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, int batch_size,
        const ffi::Buffer<ffi_dtype_v<T>>& p_mass, const ffi::Buffer<ffi_dtype_v<T>>& p_com,
        const ffi::Buffer<ffi_dtype_v<T>>& p_ic33, const ffi::Buffer<ffi_dtype_v<T>>& p_pose7,
        const ffi::Buffer<ffi_dtype_v<T>>& p_trans, const ffi::Buffer<ffi_dtype_v<T>>& p_grav,
        const ffi::Buffer<ffi_dtype_v<T>>& p_arm, const ffi::Buffer<ffi_dtype_v<T>>& p_damp,
        const ffi::Buffer<ffi_dtype_v<T>>& p_fric, const ffi::Buffer<ffi_dtype_v<T>>& p_fvel)
    {
        const std::size_t B = static_cast<std::size_t>(batch_size);
        const std::size_t nb = static_cast<std::size_t>(model.num_bodies());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        if (p_mass.element_count() > 0) {
            std::vector<articulus::SpatialInertia<T>> inertias(B * nb);
            const T* m = p_mass.typed_data();
            const T* c = p_com.typed_data();
            const T* ic = p_ic33.typed_data();
            for (std::size_t i = 0; i < B * nb; ++i) {
                inertias[i].mass = m[i];
                inertias[i].center = { c[i * 3 + 0], c[i * 3 + 1], c[i * 3 + 2] };
                std::copy_n(ic + i * 9, 9, inertias[i].inertia_com.v);
            }
            ws.upload_inertias(inertias);
        }
        if (p_pose7.element_count() > 0) {
            std::vector<articulus::SE3<T>> poses(B * nb);
            const T* p = p_pose7.typed_data();
            for (std::size_t i = 0; i < B * nb; ++i) {
                poses[i] = se3_from_quat_trans<T>(p + i * 7);
            }
            ws.upload_placements(poses);
        } else if (p_trans.element_count() > 0) {
            std::vector<articulus::Vec3<T>> trans(B * nb);
            const T* t = p_trans.typed_data();
            for (std::size_t i = 0; i < B * nb; ++i) {
                trans[i] = { t[i * 3 + 0], t[i * 3 + 1], t[i * 3 + 2] };
            }
            ws.upload_translations(trans);
        }
        if (p_grav.element_count() > 0) {
            std::vector<articulus::Vec3<T>> g(B);
            const T* gp = p_grav.typed_data();
            for (std::size_t i = 0; i < B; ++i) {
                g[i] = { gp[i * 3 + 0], gp[i * 3 + 1], gp[i * 3 + 2] };
            }
            ws.upload_gravity(g);
        }
        if (p_arm.element_count() > 0) {
            const T* ap = p_arm.typed_data();
            ws.upload_armature(std::vector<T>(ap, ap + B * nv));
        }
        if (p_damp.element_count() > 0) {
            const T* dp = p_damp.typed_data();
            ws.upload_damping(std::vector<T>(dp, dp + B * nv));
        }
        if (p_fric.element_count() > 0) {
            const T* fp = p_fric.typed_data();
            const T* vp = p_fvel.typed_data();
            ws.upload_friction(std::vector<T>(fp, fp + B * nv), std::vector<T>(vp, vp + B * nv));
        }
    }

    // Sub-registrars implemented in separate translation units.
    void register_jax_ffi_cpu_manifold(nb::dict& targets);
    void register_jax_ffi_cpu_dynamics(nb::dict& targets);
    void register_jax_ffi_cpu_kinematics(nb::dict& targets);
    void register_jax_ffi_cpu_contacts(nb::dict& targets);
    void register_jax_ffi_cpu_params(nb::dict& targets);

} // namespace articulus_py::jax_ffi
