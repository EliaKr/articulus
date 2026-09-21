#pragma once

#include <articulus/simd/pack.hpp>

#include <array>
#include <cstddef>

namespace articulus::simd::detail
{

    // Coordinate-major, robot-fastest loads and stores of one SIMD pack. A
    // trailing partial pack is handled without allocating: missing lanes are
    // zero-filled on load and never written on store.
    template <class T, int Width>
    Pack<T, Width> load_coordinate(const T* source, int coordinate, int batch_size, int base)
    {
        if (base + Width <= batch_size) {
            return Pack<T, Width>::load(
                source + static_cast<std::size_t>(coordinate) * batch_size + base);
        }
        std::array<T, Width> values { };
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            values[static_cast<std::size_t>(lane)]
                = source[static_cast<std::size_t>(coordinate) * batch_size + base + lane];
        }
        return Pack<T, Width>::load(values.data());
    }

    template <class T, int Width>
    void store_coordinate(
        Pack<T, Width> value, T* destination, int coordinate, int batch_size, int base)
    {
        if (base + Width <= batch_size) {
            value.store(destination + static_cast<std::size_t>(coordinate) * batch_size + base);
            return;
        }
        std::array<T, Width> values { };
        value.store(values.data());
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            destination[static_cast<std::size_t>(coordinate) * batch_size + base + lane]
                = values[static_cast<std::size_t>(lane)];
        }
    }

} // namespace articulus::simd::detail
