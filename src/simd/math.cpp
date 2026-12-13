#include <articulus/simd/pack.hpp>

#if defined(__AVX2__)

#include <immintrin.h>
#include <sleef.h>

namespace articulus::simd::detail
{

    Pack<float, 8> sleef_sin(Pack<float, 8> value) noexcept
    {
        Pack<float, 8> result;
        result.value = Sleef_sinf8_u35avx2(value.value);
        return result;
    }

    Pack<float, 8> sleef_cos(Pack<float, 8> value) noexcept
    {
        Pack<float, 8> result;
        result.value = Sleef_cosf8_u35avx2(value.value);
        return result;
    }

    SinCosPair<Pack<float, 8>> sleef_sincos(Pack<float, 8> value) noexcept
    {
        const Sleef___m256_2 result = Sleef_sincosf8_u35avx2(value.value);
        SinCosPair<Pack<float, 8>> pair;
        pair.sine.value = result.x;
        pair.cosine.value = result.y;
        return pair;
    }

    Pack<float, 8> sleef_atan2(Pack<float, 8> y, Pack<float, 8> x) noexcept
    {
        Pack<float, 8> result;
        result.value = Sleef_atan2f8_u35avx2(y.value, x.value);
        return result;
    }

    Pack<double, 4> sleef_sin(Pack<double, 4> value) noexcept
    {
        Pack<double, 4> result;
        result.value = Sleef_sind4_u35avx2(value.value);
        return result;
    }

    Pack<double, 4> sleef_cos(Pack<double, 4> value) noexcept
    {
        Pack<double, 4> result;
        result.value = Sleef_cosd4_u35avx2(value.value);
        return result;
    }

    SinCosPair<Pack<double, 4>> sleef_sincos(Pack<double, 4> value) noexcept
    {
        const Sleef___m256d_2 result = Sleef_sincosd4_u35avx2(value.value);
        SinCosPair<Pack<double, 4>> pair;
        pair.sine.value = result.x;
        pair.cosine.value = result.y;
        return pair;
    }

    Pack<double, 4> sleef_atan2(Pack<double, 4> y, Pack<double, 4> x) noexcept
    {
        Pack<double, 4> result;
        result.value = Sleef_atan2d4_u35avx2(y.value, x.value);
        return result;
    }

} // namespace articulus::simd::detail

#endif
