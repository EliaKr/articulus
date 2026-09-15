#pragma once

#include <articulus/manifold/se3.hpp>

namespace articulus
{

    template <class T> struct SpatialMotion
    {
        Vec3<T> angular { };
        Vec3<T> linear { };

        ARTICULUS_HD constexpr SpatialMotion() = default;
        ARTICULUS_HD constexpr SpatialMotion(const Vec3<T>& w, const Vec3<T>& v) :
            angular(w), linear(v)
        { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion& operator+=(const SpatialMotion& other)
        {
            angular += other.angular;
            linear += other.linear;
            return *this;
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> operator+(
        SpatialMotion<T> lhs, const SpatialMotion<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> operator-(const SpatialMotion<T>& value)
    {
        return { -value.angular, -value.linear };
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> operator*(SpatialMotion<T> value, T scalar)
    {
        value.angular *= scalar;
        value.linear *= scalar;
        return value;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> operator*(T scalar, SpatialMotion<T> value)
    {
        return value * scalar;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> cross_motion(
        const SpatialMotion<T>& v, const SpatialMotion<T>& w)
    {
        return {
            v.angular.cross(w.angular),
            v.angular.cross(w.linear) + v.linear.cross(w.angular),
        };
    }

} // namespace articulus
