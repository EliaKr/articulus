#pragma once

#include <articulus/manifold/se3.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Six-dimensional spatial motion vector in angular-first order.
     *
     * `angular` is the angular velocity/acceleration component and `linear`
     * is the linear component. The two parts are expressed in the same frame.
     *
     * @math A spatial velocity is @f$V=(\omega,v)@f$ where @f$v@f$ is the velocity of the body-fixed
     * point that currently coincides with the reference origin. Moving the reference point by
     * @f$r@f$ changes only the linear part: @f$v'=v+\omega\times r@f$ (equivalently @f$v-r\times\omega@f$).
     * @f$V@f$ lives in the vector space of motions; forces live in its dual
     * (`SpatialForce`), and their pairing @f$F^{\mathsf T} V=n^{\mathsf T}\omega+f^{\mathsf T} v@f$ is power.
     * @hint Acceleration values are *spatial* accelerations (time derivative of @f$V@f$ in the moving
     * frame); the classical point acceleration is @f$a_{\mathrm{lin}}+\omega\times v_{\mathrm{lin}}@f$.
     */
    // clang-format on
    template <class T> struct SpatialMotion
    {
        Vec3<T> angular { };
        Vec3<T> linear { };

        constexpr SpatialMotion() = default;
        ARTICULUS_HD constexpr SpatialMotion(const Vec3<T>& w, const Vec3<T>& v) :
            angular(w), linear(v)
        { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion& operator+=(const SpatialMotion& other)
        {
            angular += other.angular;
            linear += other.linear;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion& operator-=(const SpatialMotion& other)
        {
            angular -= other.angular;
            linear -= other.linear;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion& operator*=(T scalar)
        {
            angular *= scalar;
            linear *= scalar;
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

    // clang-format off
    /**
     * @brief Spatial motion cross product (Lie bracket) @f$v\times w@f$.
     *
     * @math @f[ v\times w=\begin{bmatrix}\omega_v\times\omega_w\\ \omega_v\times v_w+v_v\times\omega_w\end{bmatrix}. @f]
     * Velocity-level statement that angular velocity rotates a linear velocity *and* moves the
     * point at which it is measured. Used for the bias term @f$c=V\times(Sv)@f$ and for all
     * derivative recursions. The dual operator on forces is `cross_force`; they are related by
     * @f$(v\times w)^{\mathsf T} F=-\,w^{\mathsf T}(v\times^{*}F)@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> cross_motion(
        const SpatialMotion<T>& v, const SpatialMotion<T>& w)
    {
        return {
            v.angular.cross(w.angular),
            v.angular.cross(w.linear) + v.linear.cross(w.angular),
        };
    }

    // clang-format off
    /**
     * @brief Structural classification of a motion-subspace column used to skip zero components.
     *
     * Every built-in joint column is purely angular or purely linear (never both) except the
     * screw joint's coupled column; classifying it once at model-build time lets dot products and
     * inertia products use only the nonzero half (three-term instead of six-term).
     */
    // clang-format on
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
