#pragma once

#include <articulus/config.hpp>

#include <array>
#include <cmath>
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <cstddef>
#include <type_traits>

namespace articulus::simd
{

    template <class T, int Width> struct pack_storage
    {
        using type = std::array<T, Width>;
        static constexpr bool avx_float = false;
        static constexpr bool avx_double = false;
    };

#if defined(__AVX2__)
    template <> struct pack_storage<float, 8>
    {
        using type = __m256;
        static constexpr bool avx_float = true;
        static constexpr bool avx_double = false;
    };

    template <> struct pack_storage<double, 4>
    {
        using type = __m256d;
        static constexpr bool avx_float = false;
        static constexpr bool avx_double = true;
    };
#endif

    template <class T, int Width> struct Mask
    {
        std::array<bool, Width> lanes { };

        bool operator[](int lane) const { return lanes[static_cast<std::size_t>(lane)]; }
    };

    template <class T, int Width> struct Pack
    {
        static_assert(Width > 0, "SIMD pack width must be positive");
        static constexpr int width = Width;

        static constexpr bool avx_float = pack_storage<T, Width>::avx_float;
        static constexpr bool avx_double = pack_storage<T, Width>::avx_double;
        using storage_type = typename pack_storage<T, Width>::type;

        storage_type value { };

        Pack() = default;

        explicit Pack(T scalar)
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                value = _mm256_set1_ps(scalar);
            } else if constexpr (avx_double) {
                value = _mm256_set1_pd(scalar);
            } else
#endif
            {
                value.fill(scalar);
            }
        }

        static Pack load(const T* pointer)
        {
            Pack result;
#if defined(__AVX2__)
            if constexpr (avx_float) {
                result.value = _mm256_loadu_ps(pointer);
            } else if constexpr (avx_double) {
                result.value = _mm256_loadu_pd(pointer);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    result.value[static_cast<std::size_t>(lane)] = pointer[lane];
                }
            }
            return result;
        }

        void store(T* pointer) const
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                _mm256_storeu_ps(pointer, value);
            } else if constexpr (avx_double) {
                _mm256_storeu_pd(pointer, value);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    pointer[lane] = value[static_cast<std::size_t>(lane)];
                }
            }
        }

        T lane(int index) const
        {
#if defined(__AVX2__)
            if constexpr (avx_float || avx_double) {
                std::array<T, Width> unpacked { };
                store(unpacked.data());
                return unpacked[static_cast<std::size_t>(index)];
            } else
#endif
            {
                return value[static_cast<std::size_t>(index)];
            }
        }

        Pack& operator+=(const Pack& other)
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                value = _mm256_add_ps(value, other.value);
            } else if constexpr (avx_double) {
                value = _mm256_add_pd(value, other.value);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    value[static_cast<std::size_t>(lane)]
                        += other.value[static_cast<std::size_t>(lane)];
                }
            }
            return *this;
        }

        Pack& operator-=(const Pack& other)
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                value = _mm256_sub_ps(value, other.value);
            } else if constexpr (avx_double) {
                value = _mm256_sub_pd(value, other.value);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    value[static_cast<std::size_t>(lane)]
                        -= other.value[static_cast<std::size_t>(lane)];
                }
            }
            return *this;
        }

        Pack& operator*=(const Pack& other)
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                value = _mm256_mul_ps(value, other.value);
            } else if constexpr (avx_double) {
                value = _mm256_mul_pd(value, other.value);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    value[static_cast<std::size_t>(lane)]
                        *= other.value[static_cast<std::size_t>(lane)];
                }
            }
            return *this;
        }

        Pack& operator/=(const Pack& other)
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                value = _mm256_div_ps(value, other.value);
            } else if constexpr (avx_double) {
                value = _mm256_div_pd(value, other.value);
            } else
#endif
            {
                for (int lane = 0; lane < Width; ++lane) {
                    value[static_cast<std::size_t>(lane)]
                        /= other.value[static_cast<std::size_t>(lane)];
                }
            }
            return *this;
        }
    };

    template <class T, int Width>
    Pack<T, Width> operator+(Pack<T, Width> lhs, const Pack<T, Width>& rhs)
    {
        return lhs += rhs;
    }

    template <class T, int Width>
    Pack<T, Width> operator-(Pack<T, Width> lhs, const Pack<T, Width>& rhs)
    {
        return lhs -= rhs;
    }

    template <class T, int Width>
    Pack<T, Width> operator*(Pack<T, Width> lhs, const Pack<T, Width>& rhs)
    {
        return lhs *= rhs;
    }

    template <class T, int Width>
    Pack<T, Width> operator/(Pack<T, Width> lhs, const Pack<T, Width>& rhs)
    {
        return lhs /= rhs;
    }

    template <class T, int Width> Pack<T, Width> operator-(const Pack<T, Width>& value)
    {
        return Pack<T, Width>(T(0)) - value;
    }

    template <class T, int Width> Pack<T, Width> operator*(Pack<T, Width> lhs, T rhs)
    {
        return lhs * Pack<T, Width>(rhs);
    }

    template <class T, int Width> Pack<T, Width> operator*(T lhs, Pack<T, Width> rhs)
    {
        return Pack<T, Width>(lhs) * rhs;
    }

    template <class T, int Width> Pack<T, Width> operator/(Pack<T, Width> lhs, T rhs)
    {
        return lhs / Pack<T, Width>(rhs);
    }

    template <class T, int Width> Pack<T, Width> operator+(Pack<T, Width> lhs, T rhs)
    {
        return lhs + Pack<T, Width>(rhs);
    }

    template <class T, int Width> Pack<T, Width> operator+(T lhs, Pack<T, Width> rhs)
    {
        return Pack<T, Width>(lhs) + rhs;
    }

    template <class T, int Width> Pack<T, Width> operator-(Pack<T, Width> lhs, T rhs)
    {
        return lhs - Pack<T, Width>(rhs);
    }

    template <class T, int Width> Pack<T, Width> operator-(T lhs, const Pack<T, Width>& rhs)
    {
        return Pack<T, Width>(lhs) - rhs;
    }

    template <class T, int Width> Mask<T, Width> operator<(const Pack<T, Width>& lhs, T rhs)
    {
        Mask<T, Width> result;
        for (int lane = 0; lane < Width; ++lane) {
            result.lanes[static_cast<std::size_t>(lane)] = lhs.lane(lane) < rhs;
        }
        return result;
    }

    template <class T, int Width> Mask<T, Width> operator>(const Pack<T, Width>& lhs, T rhs)
    {
        Mask<T, Width> result;
        for (int lane = 0; lane < Width; ++lane) {
            result.lanes[static_cast<std::size_t>(lane)] = lhs.lane(lane) > rhs;
        }
        return result;
    }

    template <class T, int Width>
    Pack<T, Width> select(const Mask<T, Width>& mask, const Pack<T, Width>& when_true,
        const Pack<T, Width>& when_false)
    {
        std::array<T, Width> values { };
        for (int lane = 0; lane < Width; ++lane) {
            values[static_cast<std::size_t>(lane)]
                = mask[lane] ? when_true.lane(lane) : when_false.lane(lane);
        }
        Pack<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            result.value = _mm256_loadu_ps(values.data());
        } else if constexpr (Pack<T, Width>::avx_double) {
            result.value = _mm256_loadu_pd(values.data());
        } else
#endif
        {
            result = Pack<T, Width>::load(values.data());
        }
        return result;
    }

    template <class T, int Width> T reduce_sum(const Pack<T, Width>& value)
    {
        T result { };
        for (int lane = 0; lane < Width; ++lane) {
            result += value.lane(lane);
        }
        return result;
    }

    template <class T, int Width, class Function>
    Pack<T, Width> unary_math(const Pack<T, Width>& value, Function function)
    {
        std::array<T, Width> input { };
        std::array<T, Width> output { };
        value.store(input.data());
        for (int lane = 0; lane < Width; ++lane) {
            output[static_cast<std::size_t>(lane)]
                = function(input[static_cast<std::size_t>(lane)]);
        }
        return Pack<T, Width>::load(output.data());
    }

    template <class T, int Width, class Function>
    Pack<T, Width> binary_math(
        const Pack<T, Width>& lhs, const Pack<T, Width>& rhs, Function function)
    {
        std::array<T, Width> left { };
        std::array<T, Width> right { };
        std::array<T, Width> output { };
        lhs.store(left.data());
        rhs.store(right.data());
        for (int lane = 0; lane < Width; ++lane) {
            output[static_cast<std::size_t>(lane)] = function(
                left[static_cast<std::size_t>(lane)], right[static_cast<std::size_t>(lane)]);
        }
        return Pack<T, Width>::load(output.data());
    }

    template <class T> struct native_width
    {
#if defined(__AVX2__)
        static constexpr int value
            = std::is_same_v<T, float> ? 8 : (std::is_same_v<T, double> ? 4 : 1);
#else
        static constexpr int value = 1;
#endif
    };

    template <class T> inline constexpr int native_width_v = native_width<T>::value;

} // namespace articulus::simd

namespace articulus::math
{

    template <class T, int Width> simd::Pack<T, Width> sqrt(const simd::Pack<T, Width>& value)
    {
        return simd::unary_math(value, [](T lane) {
            using std::sqrt;
            return sqrt(lane);
        });
    }

    template <class T, int Width> simd::Pack<T, Width> sin(const simd::Pack<T, Width>& value)
    {
        return simd::unary_math(value, [](T lane) {
            using std::sin;
            return sin(lane);
        });
    }

    template <class T, int Width> simd::Pack<T, Width> cos(const simd::Pack<T, Width>& value)
    {
        return simd::unary_math(value, [](T lane) {
            using std::cos;
            return cos(lane);
        });
    }

    template <class T, int Width>
    simd::Pack<T, Width> atan2(const simd::Pack<T, Width>& y, const simd::Pack<T, Width>& x)
    {
        return simd::binary_math(y, x, [](T lhs, T rhs) {
            using std::atan2;
            return atan2(lhs, rhs);
        });
    }

} // namespace articulus::math
