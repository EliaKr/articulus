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

    template <class T, int Width> struct mask_storage
    {
        using type = std::array<bool, Width>;
        static constexpr bool avx_float = false;
        static constexpr bool avx_double = false;
    };

#if defined(__AVX2__)
    template <> struct mask_storage<float, 8>
    {
        using type = __m256;
        static constexpr bool avx_float = true;
        static constexpr bool avx_double = false;
    };

    template <> struct mask_storage<double, 4>
    {
        using type = __m256d;
        static constexpr bool avx_float = false;
        static constexpr bool avx_double = true;
    };
#endif

    template <class T, int Width> struct Mask
    {
        static_assert(Width > 0, "SIMD mask width must be positive");
        static constexpr int width = Width;

        static constexpr bool avx_float = mask_storage<T, Width>::avx_float;
        static constexpr bool avx_double = mask_storage<T, Width>::avx_double;
        using storage_type = typename mask_storage<T, Width>::type;

        storage_type value { };

        bool operator[](int lane) const
        {
#if defined(__AVX2__)
            if constexpr (avx_float) {
                return ((_mm256_movemask_ps(value) >> lane) & 1) != 0;
            } else if constexpr (avx_double) {
                return ((_mm256_movemask_pd(value) >> lane) & 1) != 0;
            } else
#endif
            {
                return value[static_cast<std::size_t>(lane)];
            }
        }
    };

    template <class T, int Width> bool any(const Mask<T, Width>& mask)
    {
#if defined(__AVX2__)
        if constexpr (Mask<T, Width>::avx_float) {
            return _mm256_movemask_ps(mask.value) != 0;
        } else if constexpr (Mask<T, Width>::avx_double) {
            return _mm256_movemask_pd(mask.value) != 0;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            if (mask[lane]) {
                return true;
            }
        }
        return false;
    }

    template <class T, int Width> Mask<T, Width> operator!(const Mask<T, Width>& mask)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Mask<T, Width>::avx_float) {
            result.value = _mm256_xor_ps(mask.value, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
            return result;
        } else if constexpr (Mask<T, Width>::avx_double) {
            result.value = _mm256_xor_pd(mask.value, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = !mask[lane];
        }
        return result;
    }

    template <class T, int Width>
    Mask<T, Width> operator&&(const Mask<T, Width>& lhs, const Mask<T, Width>& rhs)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Mask<T, Width>::avx_float) {
            result.value = _mm256_and_ps(lhs.value, rhs.value);
            return result;
        } else if constexpr (Mask<T, Width>::avx_double) {
            result.value = _mm256_and_pd(lhs.value, rhs.value);
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = lhs[lane] && rhs[lane];
        }
        return result;
    }

    template <class T, int Width>
    Mask<T, Width> operator||(const Mask<T, Width>& lhs, const Mask<T, Width>& rhs)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Mask<T, Width>::avx_float) {
            result.value = _mm256_or_ps(lhs.value, rhs.value);
            return result;
        } else if constexpr (Mask<T, Width>::avx_double) {
            result.value = _mm256_or_pd(lhs.value, rhs.value);
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = lhs[lane] || rhs[lane];
        }
        return result;
    }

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
        Pack<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            result.value = _mm256_xor_ps(value.value, _mm256_set1_ps(-0.0f));
            return result;
        } else if constexpr (Pack<T, Width>::avx_double) {
            result.value = _mm256_xor_pd(value.value, _mm256_set1_pd(-0.0));
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)]
                = -value.value[static_cast<std::size_t>(lane)];
        }
        return result;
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

    template <class T, int Width>
    Mask<T, Width> operator<(const Pack<T, Width>& lhs, const Pack<T, Width>& rhs)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            result.value = _mm256_cmp_ps(lhs.value, rhs.value, _CMP_LT_OQ);
            return result;
        } else if constexpr (Pack<T, Width>::avx_double) {
            result.value = _mm256_cmp_pd(lhs.value, rhs.value, _CMP_LT_OQ);
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = lhs.lane(lane) < rhs.lane(lane);
        }
        return result;
    }

    template <class T, int Width>
    Mask<T, Width> operator>(const Pack<T, Width>& lhs, const Pack<T, Width>& rhs)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            result.value = _mm256_cmp_ps(lhs.value, rhs.value, _CMP_GT_OQ);
            return result;
        } else if constexpr (Pack<T, Width>::avx_double) {
            result.value = _mm256_cmp_pd(lhs.value, rhs.value, _CMP_GT_OQ);
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = lhs.lane(lane) > rhs.lane(lane);
        }
        return result;
    }

    template <class T, int Width>
    Mask<T, Width> operator==(const Pack<T, Width>& lhs, const Pack<T, Width>& rhs)
    {
        Mask<T, Width> result;
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            result.value = _mm256_cmp_ps(lhs.value, rhs.value, _CMP_EQ_OQ);
            return result;
        } else if constexpr (Pack<T, Width>::avx_double) {
            result.value = _mm256_cmp_pd(lhs.value, rhs.value, _CMP_EQ_OQ);
            return result;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            result.value[static_cast<std::size_t>(lane)] = lhs.lane(lane) == rhs.lane(lane);
        }
        return result;
    }

    template <class T, int Width> Mask<T, Width> operator==(const Pack<T, Width>& lhs, T rhs)
    {
        return lhs == Pack<T, Width>(rhs);
    }

    // True when at least one lane of lhs is not strictly greater than the same
    // lane of rhs; a NaN in either operand counts as "not greater". On AVX this
    // is one compare and one movemask, so a validity check that almost always
    // passes does not pay for building a Mask.
    template <class T, int Width>
    bool any_not_greater(const Pack<T, Width>& lhs, const Pack<T, Width>& rhs)
    {
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            return _mm256_movemask_ps(_mm256_cmp_ps(lhs.value, rhs.value, _CMP_NGT_UQ)) != 0;
        } else if constexpr (Pack<T, Width>::avx_double) {
            return _mm256_movemask_pd(_mm256_cmp_pd(lhs.value, rhs.value, _CMP_NGT_UQ)) != 0;
        }
#endif
        for (int lane = 0; lane < Width; ++lane) {
            if (!(lhs.lane(lane) > rhs.lane(lane))) {
                return true;
            }
        }
        return false;
    }

    template <class T, int Width> Mask<T, Width> operator<(const Pack<T, Width>& lhs, T rhs)
    {
        return lhs < Pack<T, Width>(rhs);
    }

    template <class T, int Width> Mask<T, Width> operator>(const Pack<T, Width>& lhs, T rhs)
    {
        return lhs > Pack<T, Width>(rhs);
    }

    template <class T, int Width>
    Pack<T, Width> select(const Mask<T, Width>& mask, const Pack<T, Width>& when_true,
        const Pack<T, Width>& when_false)
    {
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            Pack<T, Width> result;
            result.value = _mm256_blendv_ps(when_false.value, when_true.value, mask.value);
            return result;
        } else if constexpr (Pack<T, Width>::avx_double) {
            Pack<T, Width> result;
            result.value = _mm256_blendv_pd(when_false.value, when_true.value, mask.value);
            return result;
        }
#endif
        std::array<T, Width> values { };
        for (int lane = 0; lane < Width; ++lane) {
            values[static_cast<std::size_t>(lane)]
                = mask[lane] ? when_true.lane(lane) : when_false.lane(lane);
        }
        return Pack<T, Width>::load(values.data());
    }

    template <class T, int Width> T reduce_sum(const Pack<T, Width>& value)
    {
#if defined(__AVX2__)
        if constexpr (Pack<T, Width>::avx_float) {
            const __m128 low = _mm256_castps256_ps128(value.value);
            const __m128 high = _mm256_extractf128_ps(value.value, 1);
            __m128 sum = _mm_add_ps(low, high);
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
            return _mm_cvtss_f32(sum);
        } else if constexpr (Pack<T, Width>::avx_double) {
            const __m128d low = _mm256_castpd256_pd128(value.value);
            const __m128d high = _mm256_extractf128_pd(value.value, 1);
            __m128d sum = _mm_add_pd(low, high);
            sum = _mm_add_sd(sum, _mm_unpackhi_pd(sum, sum));
            return _mm_cvtsd_f64(sum);
        }
#endif
        std::array<T, Width> lanes { };
        value.store(lanes.data());
        T result { };
        for (int lane = 0; lane < Width; ++lane) {
            result += lanes[static_cast<std::size_t>(lane)];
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

#if defined(ARTICULUS_USE_SLEEF) && defined(__AVX2__)

namespace articulus::simd::detail
{

    template <class PackType> struct SinCosPair
    {
        PackType sine;
        PackType cosine;
    };

    // These declarations deliberately use Articulus' Pack type rather than
    // exposing SLEEF's vector ABI in a public header. The definitions live in
    // the private static SIMD math target.
    Pack<float, 8> sleef_sin(Pack<float, 8> value) noexcept;
    Pack<float, 8> sleef_cos(Pack<float, 8> value) noexcept;
    SinCosPair<Pack<float, 8>> sleef_sincos(Pack<float, 8> value) noexcept;
    Pack<float, 8> sleef_atan2(Pack<float, 8> y, Pack<float, 8> x) noexcept;
    Pack<double, 4> sleef_sin(Pack<double, 4> value) noexcept;
    Pack<double, 4> sleef_cos(Pack<double, 4> value) noexcept;
    SinCosPair<Pack<double, 4>> sleef_sincos(Pack<double, 4> value) noexcept;
    Pack<double, 4> sleef_atan2(Pack<double, 4> y, Pack<double, 4> x) noexcept;

} // namespace articulus::simd::detail

#endif

namespace articulus::math
{

    template <class T, int Width> simd::Pack<T, Width> sqrt(const simd::Pack<T, Width>& value)
    {
#if defined(__AVX2__)
        if constexpr (simd::Pack<T, Width>::avx_float) {
            simd::Pack<T, Width> result;
            result.value = _mm256_sqrt_ps(value.value);
            return result;
        } else if constexpr (simd::Pack<T, Width>::avx_double) {
            simd::Pack<T, Width> result;
            result.value = _mm256_sqrt_pd(value.value);
            return result;
        } else
#endif
        {
            return simd::unary_math(value, [](T lane) {
                using std::sqrt;
                return sqrt(lane);
            });
        }
    }

    template <class T, int Width> simd::Pack<T, Width> sin(const simd::Pack<T, Width>& value)
    {
#if defined(ARTICULUS_USE_SLEEF) && defined(__AVX2__)
        if constexpr (std::is_same_v<T, float> && Width == 8) {
            return simd::detail::sleef_sin(value);
        } else if constexpr (std::is_same_v<T, double> && Width == 4) {
            return simd::detail::sleef_sin(value);
        } else
#endif
        {
            return simd::unary_math(value, [](T lane) {
                using std::sin;
                return sin(lane);
            });
        }
    }

    template <class T, int Width> simd::Pack<T, Width> cos(const simd::Pack<T, Width>& value)
    {
#if defined(ARTICULUS_USE_SLEEF) && defined(__AVX2__)
        if constexpr (std::is_same_v<T, float> && Width == 8) {
            return simd::detail::sleef_cos(value);
        } else if constexpr (std::is_same_v<T, double> && Width == 4) {
            return simd::detail::sleef_cos(value);
        } else
#endif
        {
            return simd::unary_math(value, [](T lane) {
                using std::cos;
                return cos(lane);
            });
        }
    }

    template <class T, int Width>
    void sincos(
        const simd::Pack<T, Width>& value, simd::Pack<T, Width>& sine, simd::Pack<T, Width>& cosine)
    {
#if defined(ARTICULUS_USE_SLEEF) && defined(__AVX2__)
        if constexpr (std::is_same_v<T, float> && Width == 8) {
            const auto pair = simd::detail::sleef_sincos(value);
            sine = pair.sine;
            cosine = pair.cosine;
        } else if constexpr (std::is_same_v<T, double> && Width == 4) {
            const auto pair = simd::detail::sleef_sincos(value);
            sine = pair.sine;
            cosine = pair.cosine;
        } else
#endif
        {
            // Qualified: an unqualified call here would also find simd::sin/cos (the ADL
            // forwarders below) via argument-dependent lookup, ambiguous with these two.
            sine = math::sin(value);
            cosine = math::cos(value);
        }
    }

    template <class T, int Width>
    simd::Pack<T, Width> atan2(const simd::Pack<T, Width>& y, const simd::Pack<T, Width>& x)
    {
#if defined(ARTICULUS_USE_SLEEF) && defined(__AVX2__)
        if constexpr (std::is_same_v<T, float> && Width == 8) {
            return simd::detail::sleef_atan2(y, x);
        } else if constexpr (std::is_same_v<T, double> && Width == 4) {
            return simd::detail::sleef_atan2(y, x);
        } else
#endif
        {
            return simd::binary_math(y, x, [](T lhs, T rhs) {
                using std::atan2;
                return atan2(lhs, rhs);
            });
        }
    }

} // namespace articulus::math

namespace articulus::simd
{

    // ADL-visible forwarders to math::sqrt/sin/cos/sincos/atan2's Pack overloads just above. A
    // formula shared with the scalar backend (e.g. SO3::from_unit_axis_angle, Mat3::rotation_z)
    // calls math::* as a *qualified* name, so for a template parsed before this header exists
    // (anything outside algorithm/simd/*), the candidate set for that qualified call is fixed to
    // what was visible at that earlier point and never sees the Pack overloads above. Its generic
    // fallback (math::detail::adl_*) calls the name *unqualified*, which is argument-dependent
    // lookup and so is resolved at instantiation time against Pack's own namespace (this one)
    // instead - these forwarders are what that lookup finds for a Pack<T, Width> argument,
    // regardless of include order.
    template <class T, int Width> Pack<T, Width> sqrt(const Pack<T, Width>& value)
    {
        return math::sqrt(value);
    }

    template <class T, int Width> Pack<T, Width> sin(const Pack<T, Width>& value)
    {
        return math::sin(value);
    }

    template <class T, int Width> Pack<T, Width> cos(const Pack<T, Width>& value)
    {
        return math::cos(value);
    }

    template <class T, int Width>
    void sincos(const Pack<T, Width>& value, Pack<T, Width>& sine, Pack<T, Width>& cosine)
    {
        math::sincos(value, sine, cosine);
    }

    template <class T, int Width>
    Pack<T, Width> atan2(const Pack<T, Width>& y, const Pack<T, Width>& x)
    {
        return math::atan2(y, x);
    }

} // namespace articulus::simd
