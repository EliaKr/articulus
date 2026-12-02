#pragma once

#include <articulus/spatial/motion.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Six-dimensional spatial force/wrench in angular-first dual order.
     *
     * `torque` is the moment component and `force` is the linear component;
     * both are expressed in the same frame and about the same origin.
     *
     * @math @f$F=(n,f)@f$ with @f$n@f$ the moment about the reference origin. Shifting the origin by
     * @f$r@f$ changes only the moment, @f$n'=n-r\times f@f$. Power is the pairing with a motion,
     * @f$F^{\mathsf T} V=n^{\mathsf T}\omega+f^{\mathsf T} v@f$, which is why forces transform with the *transpose* of the
     * motion transform, and why a joint's generalized force is @f$\tau=S^{\mathsf T}F@f$.
     */
    // clang-format on
    template <class T> struct SpatialForce
    {
        Vec3<T> torque { };
        Vec3<T> force { };

        constexpr SpatialForce() = default;
        ARTICULUS_HD constexpr SpatialForce(const Vec3<T>& n, const Vec3<T>& f) :
            torque(n), force(f)
        { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce& operator+=(const SpatialForce& other)
        {
            torque += other.torque;
            force += other.force;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce& operator-=(const SpatialForce& other)
        {
            torque -= other.torque;
            force -= other.force;
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce& operator*=(T scalar)
        {
            torque *= scalar;
            force *= scalar;
            return *this;
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> operator+(
        SpatialForce<T> lhs, const SpatialForce<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> operator-(const SpatialForce<T>& value)
    {
        return { -value.torque, -value.force };
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> operator-(
        SpatialForce<T> lhs, const SpatialForce<T>& rhs)
    {
        return lhs -= rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> operator*(SpatialForce<T> value, T scalar)
    {
        return value *= scalar;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> operator*(T scalar, SpatialForce<T> value)
    {
        return value *= scalar;
    }

    // clang-format off
    /**
     * @brief Dual spatial cross product @f$v\times^{*}f@f$ (acts on forces).
     *
     * @math @f[ v\times^{*}F=\begin{bmatrix}\omega\times n+v\times f\\ \omega\times f\end{bmatrix}
     *   =-[v]_\times^{\mathsf T}F . @f]
     * The momentum-rate (gyroscopic) term of Newton--Euler is @f$V\times^{*}(IV)@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> cross_force(
        const SpatialMotion<T>& v, const SpatialForce<T>& f)
    {
        return {
            v.angular.cross(f.torque) + v.linear.cross(f.force),
            v.angular.cross(f.force),
        };
    }

} // namespace articulus
