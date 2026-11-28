#pragma once

// clang-format off
/** @file vec2.hpp @brief Fixed-size two-dimensional vector. */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

#include <cstddef>

namespace articulus
{

    // clang-format off
    /** @brief Small value-type planar vector with public `x` and `y` components (used by SE(2)). */
    // clang-format on
    template <class T> struct Vec2
    {
        T x { };
        T y { };

        constexpr Vec2() = default;
        ARTICULUS_HD constexpr Vec2(T x_, T y_) : x(x_), y(y_) { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE constexpr T& operator[](std::size_t i)
        {
            return i == 0 ? x : y;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE constexpr const T& operator[](std::size_t i) const
        {
            return i == 0 ? x : y;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2& operator+=(const Vec2& other)
        {
            x += other.x;
            y += other.y;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2& operator-=(const Vec2& other)
        {
            x -= other.x;
            y -= other.y;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2& operator*=(T scalar)
        {
            x *= scalar;
            y *= scalar;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2& operator/=(T scalar)
        {
            x /= scalar;
            y /= scalar;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T squared_norm() const { return x * x + y * y; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T norm() const { return math::sqrt(squared_norm()); }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator+(Vec2<T> lhs, const Vec2<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator-(Vec2<T> lhs, const Vec2<T>& rhs)
    {
        return lhs -= rhs;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator-(const Vec2<T>& value)
    {
        return { -value.x, -value.y };
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator*(Vec2<T> value, T scalar)
    {
        return value *= scalar;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator*(T scalar, Vec2<T> value)
    {
        return value *= scalar;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> operator/(Vec2<T> value, T scalar)
    {
        return value /= scalar;
    }

} // namespace articulus
