#pragma once

#include <articulus/manifold/se3.hpp>

namespace articulus
{

    /**
     * @brief Six-dimensional spatial motion vector in angular-first order.
     *
     * `angular` is the angular velocity/acceleration component and `linear`
     * is the linear component. The two parts are expressed in the same frame.
     */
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
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> operator-(
        const SpatialMotion<T>& lhs, const SpatialMotion<T>& rhs)
    {
        return { lhs.angular - rhs.angular, lhs.linear - rhs.linear };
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

    // Every joint's motion_subspace() column is, by construction, either
    // purely angular or purely linear (never both) for every joint type in
    // this library except ScrewJoint - this holds regardless of the axis
    // direction, unlike AxisKind (spatial/transform.hpp), which only
    // recognizes an axis exactly aligned with X/Y/Z. Classifying it once per
    // column at model-build time lets algorithms that touch a subspace often
    // (motion_force_dot, SpatialMatrix6::mul) skip the always-zero half
    // instead of multiplying it out at every call.
    /** @brief Structural classification used to skip zero spatial components. */
    enum class SubspaceKind : unsigned char
    {
        AngularOnly,
        LinearOnly,
        General
    };

    template <class T>
    ARTICULUS_HD inline SubspaceKind classify_subspace(const SpatialMotion<T>& subspace)
    {
        const bool has_angular = subspace.angular.squared_norm() != T(0);
        const bool has_linear = subspace.linear.squared_norm() != T(0);
        if (has_angular && !has_linear) {
            return SubspaceKind::AngularOnly;
        }
        if (!has_angular && has_linear) {
            return SubspaceKind::LinearOnly;
        }
        return SubspaceKind::General;
    }

} // namespace articulus
