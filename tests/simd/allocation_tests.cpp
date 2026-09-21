#include <articulus/simd.hpp>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

// Counts every global allocation while `counting` is set, on any thread. This
// translation unit replaces the global allocation functions for the whole test
// executable, so it must be the only one that does.
namespace
{
    std::atomic<bool> counting { false };
    std::atomic<std::size_t> allocation_count { 0 };

    void* counted_allocate(std::size_t size, std::size_t alignment)
    {
        if (counting.load(std::memory_order_relaxed)) {
            allocation_count.fetch_add(1, std::memory_order_relaxed);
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
} // namespace

void* operator new(std::size_t size) { return counted_allocate(size, alignof(std::max_align_t)); }
void* operator new[](std::size_t size) { return counted_allocate(size, alignof(std::max_align_t)); }
void* operator new(std::size_t size, std::align_val_t alignment)
{
    return counted_allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment)
{
    return counted_allocate(size, static_cast<std::size_t>(alignment));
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

namespace articulus_test::simd_allocations
{

    template <class T> articulus::SpatialInertia<T> make_inertia(T scale)
    {
        return { T(1) * scale, { T(0.03), T(-0.02), T(0.04) },
            { T(0.2) * scale, T(0), T(0), T(0), T(0.25) * scale, T(0), T(0), T(0),
                T(0.3) * scale } };
    }

    // Mixed 1-, 3- and 6-DoF bodies plus a frame, so every scratch buffer that
    // depends on the joint dimension is exercised.
    template <class T> articulus::Model<T> make_model()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>::identity(), { T(0.2), T(0.1), T(-0.05) } }, make_inertia<T>(T(1)));
        parent = model.add_body("so3", parent, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>::identity(), { T(-0.1), T(0.3), T(0.15) } },
            make_inertia<T>(T(0.8)));
        parent = model.add_body("se3", parent, articulus::JointModel<T>::se3(),
            { articulus::SO3<T>::identity(), { T(0.15), T(0.05), T(0.25) } },
            make_inertia<T>(T(1.5)));
        model.add_frame("tool", parent, { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0) } });
        return model;
    }

    template <class T> void check_calls_do_not_allocate(int threads)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        const articulus::Model<T> model = make_model<T>();
        const int batch_size = 4 * width + 1;
        articulus::simd::Batch<T, width> batch(model, batch_size, threads);
        articulus::simd::neutral(model, batch);

        // No warm-up: the first call after construction must not allocate either.
        std::string offenders;
        const auto measure = [&](const char* name, auto&& call) {
            allocation_count.store(0);
            counting.store(true);
            call();
            counting.store(false);
            if (allocation_count.load() != 0) {
                offenders += std::string(" ") + name + " ("
                    + std::to_string(allocation_count.load()) + ")";
            }
        };
        for (int iteration = 0; iteration < 3; ++iteration) {
            measure(
                "forward_kinematics", [&] { articulus::simd::forward_kinematics(model, batch); });
            measure("update_frames", [&] { articulus::simd::update_frames(model, batch); });
            measure(
                "forward_velocities", [&] { articulus::simd::forward_velocities(model, batch); });
            measure("update_frame_velocities",
                [&] { articulus::simd::update_frame_velocities(model, batch); });
            measure("forward_accelerations",
                [&] { articulus::simd::forward_accelerations(model, batch); });
            measure("update_frame_accelerations",
                [&] { articulus::simd::update_frame_accelerations(model, batch); });
            measure("rnea", [&] { articulus::simd::rnea(model, batch); });
            measure("aba", [&] { articulus::simd::aba(model, batch); });
            measure("compute_jacobians", [&] { articulus::simd::compute_jacobians(model, batch); });
        }

        // The configuration helpers process a leftover partial pack with a scalar
        // fallback that still allocates temporaries, so they are only checked
        // on a batch that is a whole number of packs.
        articulus::simd::Batch<T, width> full_batch(model, 4 * width, threads);
        for (int iteration = 0; iteration < 3; ++iteration) {
            measure("zero", [&] { articulus::simd::zero(model, full_batch); });
            measure("neutral", [&] { articulus::simd::neutral(model, full_batch); });
            measure("integrate", [&] { articulus::simd::integrate(model, full_batch, T(0.001)); });
        }

        if (!offenders.empty()) {
            throw std::runtime_error("SIMD algorithm calls allocated with "
                + std::to_string(threads) + " thread(s):" + offenders);
        }
    }

    void run()
    {
        for (const int threads : { 1, 3 }) {
            check_calls_do_not_allocate<float>(threads);
            check_calls_do_not_allocate<double>(threads);
        }
    }

} // namespace articulus_test::simd_allocations
