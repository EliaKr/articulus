#pragma once

#include <articulus/manifold/so3.hpp>

namespace articulus
{

    template <class T> struct Twist6
    {
        Vec3<T> angular { };
        Vec3<T> linear { };
    };

    template <class T> struct SE3
    {
        SO3<T> rotation { };
        Vec3<T> translation { };

        ARTICULUS_HD constexpr SE3() = default;
        ARTICULUS_HD constexpr SE3(const SO3<T>& r, const Vec3<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE3 identity() { return SE3 { }; }

        ARTICULUS_HD static SE3 exp(const Twist6<T>& tangent)
        {
            const SO3<T> r = SO3<T>::exp(tangent.angular);
            return { r, SO3<T>::left_jacobian(tangent.angular) * tangent.linear };
        }

        ARTICULUS_HD Twist6<T> log() const
        {
            const Vec3<T> angular = rotation.log();
            return { angular, SO3<T>::left_jacobian_inverse(angular) * translation };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 inverse() const
        {
            const SO3<T> r_inv = rotation.inverse();
            return { r_inv, r_inv.act(-translation) };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> act(const Vec3<T>& point) const
        {
            return rotation.act(point) + translation;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 operator*(const SE3& other) const
        {
            return { rotation * other.rotation, act(other.translation) };
        }

        // Adjoint action on [angular; linear] twists.
        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist6<T> adjoint(const Twist6<T>& twist) const
        {
            const Vec3<T> angular = rotation.act(twist.angular);
            return { angular, rotation.act(twist.linear) + translation.cross(angular) };
        }
    };

} // namespace articulus
