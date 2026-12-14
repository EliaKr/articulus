#include "jax_ffi_common.hpp"
#include "jax_ffi_registry.hpp"
#include "common.hpp"

#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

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
            struct BatchPoolKey
            {
                int batch_size;
                int threads;

                bool operator==(const BatchPoolKey& other) const noexcept
                {
                    return batch_size == other.batch_size && threads == other.threads;
                }
            };

            struct BatchPoolKeyHash
            {
                std::size_t operator()(const BatchPoolKey& key) const noexcept
                {
                    const std::size_t h1 = std::hash<int> { }(key.batch_size);
                    const std::size_t h2 = std::hash<int> { }(key.threads);
                    return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
                }
            };

            template <class T> struct ScalarBundle
            {
                articulus::Workspace<T> workspace;
                articulus::JvpWorkspace<T> jvp;
                articulus::VjpWorkspace<T> vjp;
                articulus::DerivativeWorkspace<T> derivatives;

                explicit ScalarBundle(const articulus::Model<T>& model) :
                    workspace(model),
                    jvp(model),
                    vjp(model),
                    derivatives(model)
                { }
            };

            template <class T> struct CpuModelEntry
            {
                static constexpr int width = articulus::simd::native_width_v<T>;
                using SimdWorkspace = articulus::simd::Workspace<T, width>;

                articulus::Model<T> model;

                std::mutex scalar_mutex;
                std::vector<std::unique_ptr<ScalarBundle<T>>> scalar_pool;

                std::mutex batch_mutex;
                std::unordered_map<BatchPoolKey, std::vector<std::unique_ptr<SimdWorkspace>>,
                    BatchPoolKeyHash>
                    batch_pool;

                explicit CpuModelEntry(articulus::Model<T> snapshot) : model(std::move(snapshot)) { }
            };

            template <class T> class ScalarLease
            {
            public:
                explicit ScalarLease(std::shared_ptr<CpuModelEntry<T>> entry) :
                    entry_(std::move(entry))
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

                BatchLease(std::shared_ptr<CpuModelEntry<T>> entry, int batch_size, int threads) :
                    entry_(std::move(entry)),
                    key_ { batch_size, threads }
                {
                    {
                        std::lock_guard<std::mutex> lock(entry_->batch_mutex);
                        auto it = entry_->batch_pool.find(key_);
                        if (it != entry_->batch_pool.end() && !it->second.empty()) {
                            ws_ = std::move(it->second.back());
                            it->second.pop_back();
                        }
                    }
                    if (!ws_) {
                        ws_ = std::make_unique<SimdWorkspace>(
                            entry_->model, key_.batch_size, key_.threads);
                    }
                }

                ~BatchLease()
                {
                    if (entry_ && ws_) {
                        std::lock_guard<std::mutex> lock(entry_->batch_mutex);
                        entry_->batch_pool[key_].push_back(std::move(ws_));
                    }
                }

                BatchLease(const BatchLease&) = delete;
                BatchLease& operator=(const BatchLease&) = delete;

                SimdWorkspace& operator*() noexcept { return *ws_; }
                SimdWorkspace* operator->() noexcept { return ws_.get(); }
                const articulus::Model<T>& model() const noexcept { return entry_->model; }

            private:
                std::shared_ptr<CpuModelEntry<T>> entry_;
                BatchPoolKey key_;
                std::unique_ptr<SimdWorkspace> ws_;
            };

            template <class T> HandleRegistry<CpuModelEntry<T>>& cpu_model_registry()
            {
                static HandleRegistry<CpuModelEntry<T>> registry;
                return registry;
            }

            template <class T> HandleRegistry<const articulus::ContactSet<T>>& cpu_contact_registry()
            {
                static HandleRegistry<const articulus::ContactSet<T>> registry;
                return registry;
            }

            template <class T>
            ffi::Error rnea_cpu_impl(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
                ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> external_forces,
                ffi::ResultBuffer<ffi_dtype_v<T>> tau, std::int64_t model_handle,
                std::int64_t threads)
            {
                return run_ffi([&]() -> ffi::Error {
                    const std::int64_t batch = leading_batch(q);
                    if (batch == 0) {
                        return ffi::Error::Success();
                    }
                    auto entry = cpu_model_registry<T>().get(model_handle);
                    if (!entry) {
                        return invalid_handle_error("CPU model", model_handle);
                    }
                    const bool has_ext = external_forces.element_count() > 0;
                    const T* ext_ptr = has_ext ? external_forces.typed_data() : nullptr;
                    const int eff_threads = threads > 0 ? static_cast<int>(threads) : 1;

                    if (batch == 1 && eff_threads <= 1) {
                        ScalarLease<T> lease(std::move(entry));
                        static_assert(sizeof(articulus::SpatialForce<T>) == 6 * sizeof(T),
                            "SpatialForce must be six contiguous scalars");
                        const auto* ext_sf
                            = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                        articulus::rnea(lease.model(), lease->workspace, q.typed_data(),
                            v.typed_data(), a.typed_data(), ext_sf, tau->typed_data());
                    } else {
                        BatchLease<T> lease(std::move(entry), static_cast<int>(batch), eff_threads);
                        articulus::simd::rnea(lease.model(), *lease, q.typed_data(), v.typed_data(),
                            a.typed_data(), ext_ptr, tau->typed_data());
                    }
                    return ffi::Error::Success();
                });
            }

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cpu_f32, rnea_cpu_impl<float>,
                ffi::Ffi::Bind()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Arg<ffi::Buffer<ffi::F32>>()
                    .Ret<ffi::Buffer<ffi::F32>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"));

            XLA_FFI_DEFINE_HANDLER_SYMBOL(rnea_cpu_f64, rnea_cpu_impl<double>,
                ffi::Ffi::Bind()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Arg<ffi::Buffer<ffi::F64>>()
                    .Ret<ffi::Buffer<ffi::F64>>()
                    .Attr<std::int64_t>("model_handle")
                    .Attr<std::int64_t>("threads"));

        } // namespace

        void bind_jax_ffi_cpu(nb::module_& m)
        {
            m.def(
                "_jax_ffi_targets",
                []() {
                    nb::dict targets;
                    targets["articulus.rnea.f32"] = make_ffi_capsule(rnea_cpu_f32);
                    targets["articulus.rnea.f64"] = make_ffi_capsule(rnea_cpu_f64);
                    return targets;
                },
                "XLA FFI CPU handler capsules keyed by custom call target name.");

            m.def(
                "_jax_ffi_register_model",
                [](const PyModel<double>& model) {
                    return cpu_model_registry<double>().insert(
                        std::make_shared<CpuModelEntry<double>>(model.model));
                },
                "model"_a);
            m.def(
                "_jax_ffi_register_model",
                [](const PyModel<float>& model) {
                    return cpu_model_registry<float>().insert(
                        std::make_shared<CpuModelEntry<float>>(model.model));
                },
                "model"_a);

            m.def(
                "_jax_ffi_unregister_model",
                [](std::int64_t handle, bool is_f32) {
                    if (is_f32) {
                        return cpu_model_registry<float>().erase(handle);
                    }
                    return cpu_model_registry<double>().erase(handle);
                },
                "handle"_a, "is_f32"_a);

            m.def(
                "_jax_ffi_clear_registry",
                []() {
                    cpu_model_registry<double>().clear();
                    cpu_model_registry<float>().clear();
                    cpu_contact_registry<double>().clear();
                    cpu_contact_registry<float>().clear();
                },
                "Release all registered CPU JAX FFI models, contacts, and pooled workspaces.");
        }

    } // namespace jax_ffi
} // namespace articulus_py
