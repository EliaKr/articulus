#pragma once

#include <articulus/simd/pack.hpp>

#include <array>
#include <cstddef>

namespace articulus::simd
{

    // How a (robots, coordinates) array is laid out. Coordinate-major, array[coordinate * robots +
    // robot], is the library's own; robot-major, array[robot * coordinates + coordinate], is what
    // PyTorch and most machine-learning code holds. See simd::robot_major.
    enum class ArrayLayout
    {
        coordinate_major,
        robot_major
    };

} // namespace articulus::simd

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

    // The first `lanes` robots of a pack at array[index], array[index + 1], ...: an output of the
    // batch or of a tile (OutputTile), whole-pack when the pack is full.
    template <class T, int Width>
    void store_lanes(Pack<T, Width> value, T* array, std::size_t index, int lanes)
    {
        if (lanes == Width) {
            value.store(array + index);
            return;
        }
        std::array<T, Width> values { };
        value.store(values.data());
        for (int lane = 0; lane < lanes; ++lane) {
            array[index + static_cast<std::size_t>(lane)] = values[static_cast<std::size_t>(lane)];
        }
    }

    template <class T, int Width>
    Pack<T, Width> load_lanes(const T* array, std::size_t index, int lanes)
    {
        if (lanes == Width) {
            return Pack<T, Width>::load(array + index);
        }
        std::array<T, Width> values { };
        for (int lane = 0; lane < lanes; ++lane) {
            values[static_cast<std::size_t>(lane)] = array[index + static_cast<std::size_t>(lane)];
        }
        return Pack<T, Width>::load(values.data());
    }

    // One pack's coordinate arrays, in a small coordinate-major block owned by the worker: the
    // recursions read and update that block, and only the finished outputs reach the caller's
    // arrays. Neighbouring packs, which other workers may be running, share cache lines in the
    // caller's coordinate-major arrays, and the reverse passes update their outputs many times.
    // Missing lanes of a trailing partial pack are zero and never stored.
    template <class T, int Width, ArrayLayout Layout> struct PackBlock
    {
        T* next;
        int base;
        int batch_size;

        const T* input(const T* source, int dimension)
        {
            if (source == nullptr) {
                return nullptr;
            }
            T* block = allocate(dimension);
            const int lanes = batch_size - base < Width ? batch_size - base : Width;
            if constexpr (Layout == ArrayLayout::robot_major) {
                for (int entry = 0; entry < dimension * Width; ++entry) {
                    block[entry] = T(0);
                }
                for (int lane = 0; lane < lanes; ++lane) {
                    const T* robot = source + static_cast<std::size_t>(base + lane) * dimension;
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        block[coordinate * Width + lane] = robot[coordinate];
                    }
                }
            } else {
                for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                    load_lanes<T, Width>(
                        source, static_cast<std::size_t>(coordinate) * batch_size + base, lanes)
                        .store(block + coordinate * Width);
                }
            }
            return block;
        }

        T* output(int dimension)
        {
            T* block = allocate(dimension);
            for (int entry = 0; entry < dimension * Width; ++entry) {
                block[entry] = T(0);
            }
            return block;
        }

        void store(const T* block, T* destination, int dimension) const
        {
            const int lanes = batch_size - base < Width ? batch_size - base : Width;
            if constexpr (Layout == ArrayLayout::robot_major) {
                for (int lane = 0; lane < lanes; ++lane) {
                    T* robot = destination + static_cast<std::size_t>(base + lane) * dimension;
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        robot[coordinate] = block[coordinate * Width + lane];
                    }
                }
            } else {
                for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                    store_lanes<T, Width>(Pack<T, Width>::load(block + coordinate * Width),
                        destination, static_cast<std::size_t>(coordinate) * batch_size + base,
                        lanes);
                }
            }
        }

        template <class Context> void attach(Context& context) const
        {
            context.io_batch_size = Width;
            context.io_base = 0;
        }

    private:
        T* allocate(int dimension)
        {
            T* block = next;
            next += static_cast<std::size_t>(dimension) * Width;
            return block;
        }
    };

} // namespace articulus::simd::detail
