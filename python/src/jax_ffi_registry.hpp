#pragma once

// Process-wide, thread-safe opaque handle registry for XLA FFI handlers.
//
// XLA FFI attributes only carry scalar/array metadata, not Python objects.
// Models and ContactSets are registered from Python (holding an immutable
// shared_ptr snapshot so compiled XLA executables stay valid even if the
// user drops or mutates the original Python object) and referenced by int64_t
// handle inside FFI handlers.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace articulus_py::jax_ffi
{

    template <class T> class HandleRegistry
    {
    public:
        std::int64_t insert(std::shared_ptr<T> item)
        {
            const std::int64_t id = next_id_.fetch_add(1, std::memory_order_relaxed);
            std::unique_lock<std::shared_mutex> lock(mutex_);
            entries_.emplace(id, std::move(item));
            return id;
        }

        std::shared_ptr<T> get(std::int64_t handle) const
        {
            std::shared_lock<std::shared_mutex> lock(mutex_);
            const auto it = entries_.find(handle);
            if (it == entries_.end()) {
                return nullptr;
            }
            return it->second;
        }

        bool erase(std::int64_t handle)
        {
            std::unique_lock<std::shared_mutex> lock(mutex_);
            return entries_.erase(handle) > 0;
        }

        void clear()
        {
            std::unique_lock<std::shared_mutex> lock(mutex_);
            entries_.clear();
        }

        std::size_t size() const
        {
            std::shared_lock<std::shared_mutex> lock(mutex_);
            return entries_.size();
        }

    private:
        mutable std::shared_mutex mutex_;
        std::unordered_map<std::int64_t, std::shared_ptr<T>> entries_;
        std::atomic<std::int64_t> next_id_ { 1 };
    };

} // namespace articulus_py::jax_ffi
