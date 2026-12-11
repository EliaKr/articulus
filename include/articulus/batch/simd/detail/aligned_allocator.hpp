#pragma once

// clang-format off
/**
 * @file aligned_allocator.hpp
 * @brief Over-aligned STL allocator for packed CPU SIMD workspace storage.
 */
// clang-format on

#include <cstddef>
#include <new>

namespace articulus::simd::detail {

    template <class T, std::size_t Alignment>
    struct AlignedAllocator {
        using value_type = T;

        template <class U>
        struct rebind {
            using other = AlignedAllocator<U, Alignment>;
        };

        AlignedAllocator() noexcept = default;

        template <class U>
        AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

        T* allocate(std::size_t count)
        {
            if (count > std::size_t(-1) / sizeof(T)) {
                throw std::bad_alloc();
            }
            return static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t(Alignment)));
        }

        void deallocate(T* pointer, std::size_t) noexcept
        {
            ::operator delete(pointer, std::align_val_t(Alignment));
        }

        template <class U>
        bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept
        {
            return true;
        }

        template <class U>
        bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept
        {
            return false;
        }
    };

} // namespace articulus::simd::detail
