#pragma once

/** @file vec3.hpp @brief Fixed-size three-dimensional vector. */

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

#include <cstddef>

namespace articulus
{

    /**
     * @brief Small value-type vector with public `x`, `y`, and `z` components.
     *
     * The type is host/device compatible and is used for Euclidean and spatial
     * angular/linear components.
     */
    template <class T> struct Vec3
    {
        T x { };
        T y { };
        T z { };

        ARTICULUS_HD constexpr Vec3() = default;
        ARTICULUS_HD constexpr Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T& operator[](std::size_t i) { return (&x)[i]; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const T& operator[](std::size_t i) const
        {
            return (&x)[i];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3& operator+=(const Vec3& other)
        {
            x += other.x;
            y += other.y;
            z += other.z;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3& operator-=(const Vec3& other)
        {
            x -= other.x;
            y -= other.y;
            z -= other.z;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3& operator*=(T scalar)
        {
            x *= scalar;
            y *= scalar;
            z *= scalar;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3& operator/=(T scalar)
        {
            x /= scalar;
            y /= scalar;
            z /= scalar;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T squared_norm() const { return x * x + y * y + z * z; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T norm() const { return math::sqrt(squared_norm()); }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3 normalized() const
        {
            const T n = norm();
            return n > T(0) ? *this / n : Vec3 { };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T dot(const Vec3& other) const
        {
            return x * other.x + y * other.y + z * other.z;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3 cross(const Vec3& other) const
        {
            return {
                y * other.z - z * other.y,
                z * other.x - x * other.z,
                x * other.y - y * other.x,
            };
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator+(Vec3<T> lhs, const Vec3<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator-(Vec3<T> lhs, const Vec3<T>& rhs)
    {
        return lhs -= rhs;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator-(const Vec3<T>& value)
    {
        return { -value.x, -value.y, -value.z };
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator*(Vec3<T> value, T scalar)
    {
        return value *= scalar;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator*(T scalar, Vec3<T> value)
    {
        return value *= scalar;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator/(Vec3<T> value, T scalar)
    {
        return value /= scalar;
    }

} // namespace articulus
