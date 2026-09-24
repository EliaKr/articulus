#pragma once

// Heap-allocation accounting for tests that assert an algorithm call never
// allocates.
//
// Including this header replaces the global allocation functions for the whole
// executable, so include it from exactly one translation unit per test
// executable. Every allocation on any thread is counted while a probe is
// running, so worker threads are covered as well as the caller.

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

namespace articulus_test::allocation
{
    inline std::atomic<bool> counting { false };
    inline std::atomic<std::size_t> count { 0 };

    inline void* allocate(std::size_t size, std::size_t alignment)
    {
        if (counting.load(std::memory_order_relaxed)) {
            count.fetch_add(1, std::memory_order_relaxed);
        }
        if (size == 0) {
            size = 1;
        }
        void* pointer = nullptr;
        if (alignment <= alignof(std::max_align_t)) {
            pointer = std::malloc(size);
        } else {
            const std::size_t rounded = (size + alignment - 1) / alignment * alignment;
            pointer = std::aligned_alloc(alignment, rounded);
        }
        if (pointer == nullptr) {
            throw std::bad_alloc();
        }
        return pointer;
    }

    // Fails if the counter does not see an allocation, which would make every
    // "does not allocate" check pass vacuously. The allocation function is called
    // directly because the compiler may drop an unused new-expression.
    inline void require_probe_works()
    {
        count.store(0);
        counting.store(true);
        void* pointer = ::operator new(16);
        ::operator delete(pointer);
        counting.store(false);
        if (count.load() != 1) {
            throw std::runtime_error("the allocation probe did not count a known allocation");
        }
    }

    // Runs calls one at a time and remembers the names of those that allocated.
    // Nothing is warmed up: a call that allocates only the first time still fails.
    class Report
    {
    public:
        template <class Call> void check(const char* name, Call&& call)
        {
            count.store(0);
            counting.store(true);
            try {
                call();
            } catch (const std::exception& error) {
                counting.store(false);
                throw std::runtime_error(std::string(name) + " threw: " + error.what());
            }
            counting.store(false);
            if (count.load() != 0) {
                offenders_ += std::string(" ") + name + " (" + std::to_string(count.load()) + ")";
            }
        }

        void require_none(const std::string& context) const
        {
            if (!offenders_.empty()) {
                throw std::runtime_error(context + " allocated:" + offenders_);
            }
        }

    private:
        std::string offenders_;
    };
} // namespace articulus_test::allocation

void* operator new(std::size_t size)
{
    return articulus_test::allocation::allocate(size, alignof(std::max_align_t));
}

void* operator new[](std::size_t size)
{
    return articulus_test::allocation::allocate(size, alignof(std::max_align_t));
}

void* operator new(std::size_t size, std::align_val_t alignment)
{
    return articulus_test::allocation::allocate(size, static_cast<std::size_t>(alignment));
}

void* operator new[](std::size_t size, std::align_val_t alignment)
{
    return articulus_test::allocation::allocate(size, static_cast<std::size_t>(alignment));
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept
{
    std::free(pointer);
}
