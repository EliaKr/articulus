#pragma once

#include <articulus/algorithm/detail/tree_factor.hpp>
#include <articulus/simd/pack.hpp>

#include <array>
#include <cstddef>

// The dense constraint solves (detail/constraint_dense.hpp, detail/tree_factor.hpp) on a whole SIMD
// pack of robots: the lane-wise tests they use, overloaded for packs (found by argument-dependent
// lookup), and the packs' element type. A pack takes the exact path only when every lane does;
// otherwise its solve sets `fallback` and its robots are solved one by one.
namespace articulus::simd
{

    // Every lane is zero.
    template <class T, int Width> bool dense_zero(const Pack<T, Width>& value)
    {
        for (int lane = 0; lane < Width; ++lane) {
            if (value.lane(lane) != T(0)) {
                return false;
            }
        }
        return true;
    }

    // Every lane is greater than the floor's (false at a NaN).
    template <class T, int Width>
    bool dense_greater(const Pack<T, Width>& value, const Pack<T, Width>& floor)
    {
        return !any_not_greater(value, floor);
    }

    template <class T, int Width>
    Pack<T, Width> dense_max(const Pack<T, Width>& a, const Pack<T, Width>& b)
    {
        return select(a > b, a, b);
    }

    template <class T, int Width> Pack<T, Width> dense_sqrt(const Pack<T, Width>& value)
    {
        return math::sqrt(value);
    }

} // namespace articulus::simd

namespace articulus::detail
{

    template <class T, int Width> struct dense_scalar<simd::Pack<T, Width>>
    {
        using type = T;
    };

} // namespace articulus::detail

namespace articulus::simd::detail
{

    // Entry `entry` of the robots base .. base + Width - 1 of a lane-wise batch array
    // (`array[entry * batch_size + robot]`, the constraint frames); a short last pack repeats its
    // last robot in the lanes past the batch's end, so they factor as a real robot does.
    template <class T, int Width>
    Pack<T, Width> load_dense_lanes(const T* array, std::size_t entry, int batch_size, int base);

    // Entry `entry` of the robots base .. base + Width - 1 of a robot-major batch array with
    // `entries` values per robot; a short last pack repeats its last robot.
    template <class T, int Width>
    Pack<T, Width> load_dense_robots(
        const T* array, std::size_t entry, std::size_t entries, int batch_size, int base)
    {
        std::array<T, Width> lanes { };
        for (int lane = 0; lane < Width; ++lane) {
            const int robot = base + lane < batch_size ? base + lane : batch_size - 1;
            lanes[static_cast<std::size_t>(lane)]
                = array[static_cast<std::size_t>(robot) * entries + entry];
        }
        return Pack<T, Width>::load(lanes.data());
    }

    template <class T, int Width>
    Pack<T, Width> load_dense_lanes(const T* array, std::size_t entry, int batch_size, int base)
    {
        const T* values = array + entry * static_cast<std::size_t>(batch_size) + base;
        if (base + Width <= batch_size) {
            return Pack<T, Width>::load(values);
        }
        std::array<T, Width> lanes { };
        const int valid = batch_size - base;
        for (int lane = 0; lane < Width; ++lane) {
            lanes[static_cast<std::size_t>(lane)] = values[lane < valid ? lane : valid - 1];
        }
        return Pack<T, Width>::load(lanes.data());
    }

    // Entry `entry` of the robots base .. base + Width - 1 into a robot-major batch array with
    // `entries` values per robot (lanes past the batch are not written).
    template <class T, int Width>
    void store_dense_robots(const Pack<T, Width>& value, T* array, std::size_t entry,
        std::size_t entries, int batch_size, int base)
    {
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            array[static_cast<std::size_t>(base + lane) * entries + entry] = value.lane(lane);
        }
    }

} // namespace articulus::simd::detail
