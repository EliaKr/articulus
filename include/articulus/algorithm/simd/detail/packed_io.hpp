#pragma once

#include <articulus/simd/pack.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace articulus::simd::detail
{

    // The caller's batch arrays are robot-major: robot r's `entries` values at
    // array[r * entries .. (r + 1) * entries), in the scalar API's order. The algorithms work on
    // packs of Width robots held lane-wise (`block[entry * Width + lane]`), so a pack is gathered
    // from, and scattered back to, Width rows of the caller's array. A trailing partial pack is
    // handled without allocating: missing lanes are zero on load and never written on store.

    // Value `index` of a pack-local lane-wise block (`block[coordinate * Width + lane]`).
    template <class T, int Width>
    ARTICULUS_FORCEINLINE Pack<T, Width> load_pack_coordinate(const T* source, int coordinate)
    {
        return Pack<T, Width>::load(source + static_cast<std::size_t>(coordinate) * Width);
    }

    template <class T, int Width>
    ARTICULUS_FORCEINLINE void store_pack_coordinate(
        Pack<T, Width> value, T* destination, int coordinate)
    {
        value.store(destination + static_cast<std::size_t>(coordinate) * Width);
    }

    // Value `index` of a lane-wise block or array whose packs are `batch_size` robots apart: the
    // pack-local blocks (batch_size = Width, base = 0) and the workspace's own lane-wise arrays.
    template <class T, int Width>
    ARTICULUS_FORCEINLINE Pack<T, Width> load_coordinate(
        const T* source, int coordinate, int batch_size, int base)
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
    ARTICULUS_FORCEINLINE void store_coordinate(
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

    // The first `lanes` robots of a pack at array[index], array[index + 1], ...
    template <class T, int Width>
    ARTICULUS_FORCEINLINE void store_lanes(
        Pack<T, Width> value, T* array, std::size_t index, int lanes)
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
    ARTICULUS_FORCEINLINE Pack<T, Width> load_lanes(const T* array, std::size_t index, int lanes)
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

    // Value `entry` of the robots base .. base + Width - 1 of a robot-major array with `entries`
    // values per robot (one strided gather; for arrays read once or twice per pack).
    template <class T, int Width>
    Pack<T, Width> load_robot_major(
        const T* source, int entry, int entries, int batch_size, int base)
    {
        std::array<T, Width> values { };
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            values[static_cast<std::size_t>(lane)]
                = source[static_cast<std::size_t>(base + lane) * entries + entry];
        }
        return Pack<T, Width>::load(values.data());
    }

    template <class T, int Width>
    void store_robot_major(
        Pack<T, Width> value, T* destination, int entry, int entries, int batch_size, int base)
    {
        std::array<T, Width> values { };
        value.store(values.data());
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            destination[static_cast<std::size_t>(base + lane) * entries + entry]
                = values[static_cast<std::size_t>(lane)];
        }
    }

    // Width x Width transpose: rows[i * row_stride + lane] -> columns[lane * column_stride + i].
    // Lane-wise values of Width consecutive entries become each robot's Width consecutive entries
    // (and back), read and written in place, so a pack's block moves to and from the robots' rows
    // of a robot-major array without an intermediate copy.
    template <class T, int Width>
    void transpose_square(
        const T* rows, std::size_t row_stride, T* columns, std::size_t column_stride)
    {
#if defined(__AVX2__)
        if constexpr (std::is_same_v<T, double> && Width == 4) {
            const __m256d r0 = _mm256_loadu_pd(rows), r1 = _mm256_loadu_pd(rows + row_stride),
                          r2 = _mm256_loadu_pd(rows + 2 * row_stride),
                          r3 = _mm256_loadu_pd(rows + 3 * row_stride);
            const __m256d t0 = _mm256_unpacklo_pd(r0, r1), t1 = _mm256_unpackhi_pd(r0, r1),
                          t2 = _mm256_unpacklo_pd(r2, r3), t3 = _mm256_unpackhi_pd(r2, r3);
            _mm256_storeu_pd(columns, _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(columns + column_stride, _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(columns + 2 * column_stride, _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(columns + 3 * column_stride, _mm256_permute2f128_pd(t1, t3, 0x31));
            return;
        }
        if constexpr (std::is_same_v<T, float> && Width == 8) {
            __m256 r[8];
            for (int i = 0; i < 8; ++i) {
                r[i] = _mm256_loadu_ps(rows + i * row_stride);
            }
            const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]),
                         t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]),
                         t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]),
                         t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
            const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE),
                         s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE),
                         s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE),
                         s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_storeu_ps(columns, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(columns + column_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(columns + 2 * column_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(columns + 3 * column_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(columns + 4 * column_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(columns + 5 * column_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(columns + 6 * column_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(columns + 7 * column_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
            return;
        }
#endif
        for (int i = 0; i < Width; ++i) {
            for (int lane = 0; lane < Width; ++lane) {
                columns[lane * column_stride + i] = rows[i * row_stride + lane];
            }
        }
    }

    // Lane-wise block (block[entry * Width + lane], `entries` values) of the robots base .. base
    // + lanes - 1 to and from their rows of a robot-major array; whole Width x Width squares go
    // through transpose_square.
    template <class T, int Width>
    void gather_robots(const T* source, int entries, int base, int lanes, T* block)
    {
        int entry = 0;
        if (lanes == Width) {
            const T* robots = source + static_cast<std::size_t>(base) * entries;
            for (; entry + Width <= entries; entry += Width) {
                transpose_square<T, Width>(robots + entry, static_cast<std::size_t>(entries),
                    block + entry * Width, Width);
            }
        }
        for (; entry < entries; ++entry) {
            for (int lane = 0; lane < Width; ++lane) {
                block[entry * Width + lane] = lane < lanes
                    ? source[static_cast<std::size_t>(base + lane) * entries + entry]
                    : T(0);
            }
        }
    }

    template <class T, int Width>
    void scatter_robots(const T* block, int entries, int base, int lanes, T* destination)
    {
        int entry = 0;
        if (lanes == Width) {
            T* robots = destination + static_cast<std::size_t>(base) * entries;
            for (; entry + Width <= entries; entry += Width) {
                transpose_square<T, Width>(block + entry * Width, Width, robots + entry,
                    static_cast<std::size_t>(entries));
            }
        }
        for (; entry < entries; ++entry) {
            for (int lane = 0; lane < lanes; ++lane) {
                destination[static_cast<std::size_t>(base + lane) * entries + entry]
                    = block[entry * Width + lane];
            }
        }
    }

    // One pack's arrays, in a small lane-wise block owned by the worker: the recursions read and
    // update that block, and only the finished outputs reach the caller's robot-major arrays.
    template <class T, int Width> struct PackBlock
    {
        T* next;
        int base;
        int batch_size;
        // The end of the worker's block (Workspace::pack_block_end), checked with validation.
        const T* end { nullptr };

        int lanes() const { return batch_size - base < Width ? batch_size - base : Width; }

        const T* input(const T* source, int dimension)
        {
            if (source == nullptr) {
                return nullptr;
            }
            T* block = allocate(dimension);
            gather_robots<T, Width>(source, dimension, base, lanes(), block);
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

        // For outputs whose algorithm writes every entry unconditionally before reading or
        // scattering (RNEA tau, ABA acceleration, JVP dtau).
        T* output_uninitialized(int dimension) { return allocate(dimension); }

        void store(const T* block, T* destination, int dimension) const
        {
            scatter_robots<T, Width>(block, dimension, base, lanes(), destination);
        }

        template <class Context> void attach(Context&) const { }

    private:
        T* allocate(int dimension)
        {
            T* block = next;
            next += static_cast<std::size_t>(dimension) * Width;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (end != nullptr && next > end) {
                throw std::logic_error("SIMD pack block overflow: more arrays than it holds");
            }
#endif
            return block;
        }
    };

} // namespace articulus::simd::detail
