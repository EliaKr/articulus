#pragma once

#include <articulus/spatial/motion.hpp>

namespace articulus
{

    /**
     * @brief Six-dimensional spatial force/wrench in angular-first dual order.
     *
     * `torque` is the moment component and `force` is the linear component;
     * both are expressed in the same frame and about the same origin.
     */
    template <class T> struct SpatialForce
    {
        Vec3<T> torque { };
        Vec3<T> force { };

        ARTICULUS_HD constexpr SpatialForce() = default;
        ARTICULUS_HD constexpr SpatialForce(const Vec3<T>& n, const Vec3<T>& f) :
            torque(n), force(f)
        { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce& operator+=(const SpatialForce& other)
        {
            torque += other.torque;
            force += other.force;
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
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> cross_force(
        const SpatialMotion<T>& v, const SpatialForce<T>& f)
    {
        return {
            v.angular.cross(f.torque) + v.linear.cross(f.force),
            v.angular.cross(f.force),
        };
    }

} // namespace articulus
