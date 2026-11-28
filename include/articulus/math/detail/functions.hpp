#pragma once

#include <articulus/config.hpp>
#include <articulus/math/constants.hpp>

#include <cmath>

namespace articulus::math::detail
{

    // Keep the standard overloads visible while leaving unqualified lookup
    // open to argument-dependent lookup for future SIMD scalar types.
    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T adl_sin(T value)
    {
        using std::sin;
        return sin(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T adl_cos(T value)
    {
        using std::cos;
        return cos(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T adl_acos(T value)
    {
        using std::acos;
        return acos(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T adl_atan2(T y, T x)
    {
        using std::atan2;
        return atan2(y, x);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T adl_sqrt(T value)
    {
        using std::sqrt;
        return sqrt(value);
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void sincos(const T& value, T& sine, T& cosine)
    {
        sine = adl_sin(value);
        cosine = adl_cos(value);
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void adl_sincos(const T& value, T& sine, T& cosine)
    {
        sincos(value, sine, cosine);
    }

} // namespace articulus::math::detail

namespace articulus::math
{

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T sin(T value)
    {
        return detail::adl_sin(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T cos(T value)
    {
        return detail::adl_cos(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T acos(T value)
    {
        return detail::adl_acos(value);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T atan2(T y, T x)
    {
        return detail::adl_atan2(y, x);
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE T sqrt(T value)
    {
        return detail::adl_sqrt(value);
    }

    // Scalar counterpart of simd::sincos (simd/pack.hpp), so formulas shared between the
    // scalar and SIMD backends (e.g. SO3::from_unit_axis_angle, Mat3::rotation_z) can call one
    // sincos overload regardless of T.
    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE void sincos(T value, T& sine, T& cosine)
    {
        detail::adl_sincos(value, sine, cosine);
    }

} // namespace articulus::math
