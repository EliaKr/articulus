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
            const T theta2 = angular.squared_norm();

            // The inverse translational Jacobian is
            //
            //   J^{-1}(w) p = alpha p - 1/2 (w x p) + beta (w . p) w.
            //
            // Use its Taylor expansion near the identity and the equivalent
            // 1-cos(theta) form away from it. The latter remains well
            // conditioned as theta approaches pi.
            T alpha;
            T beta;
            // This cutoff also keeps float arithmetic away from the
            // cancellation in 1-cos(theta) and in the beta difference.
            if (theta2 < math::constants<T>::small_angle_squared) {
                const T theta4 = theta2 * theta2;
                alpha = T(1) - theta2 / T(12) - theta4 / T(720);
                beta = T(1) / T(12) + theta2 / T(720);
            } else {
                const T theta = math::sqrt(theta2);
                const T sine = math::sin(theta);
                const T one_minus_cosine = T(1) - math::cos(theta);
                alpha = theta * sine / (T(2) * one_minus_cosine);
                beta = T(1) / theta2 - sine / (T(2) * theta * one_minus_cosine);
            }

            const Vec3<T> linear = translation * alpha - angular.cross(translation) * T(0.5)
                + angular * (angular.dot(translation) * beta);
            return { angular, linear };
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
