#pragma once

/**
 * @file se3.hpp
 * @brief Spatial SE(3) pose and tangent operations.
 */

#include <articulus/manifold/so3.hpp>

namespace articulus
{

    /**
     * @brief Six-dimensional tangent in angular-first \f$(angular,linear)\f$ order.
     */
    template <class T> struct Twist6
    {
        Vec3<T> angular { };
        Vec3<T> linear { };
    };

    /**
     * @brief Spatial rigid transform mapping child points into parent points.
     *
     * `translation` is the child origin expressed in the parent frame. The
     * exponential and logarithm include the SO(3) translational Jacobian.
     */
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
            // One set of coefficients serves both the rotation and the Jacobian,
            // and J(w) p = p + b (w x p) + c w x (w x p) is applied directly
            // instead of building the 3 x 3 matrix.
            const T theta2 = tangent.angular.squared_norm();
            const auto k = SO3<T>::template exp_coefficients<true>(theta2);
            const Vec3<T> first = tangent.angular.cross(tangent.linear);
            const Vec3<T> second = tangent.angular.cross(first);
            return { SO3<T>::exp_from_coefficients(tangent.angular, theta2, k.a, k.b),
                tangent.linear + first * k.b + second * k.c };
        }

        ARTICULUS_HD Twist6<T> log() const
        {
            const Vec3<T> angular = rotation.log();

            // The translation of the logarithm is J^{-1}(w) p, whose
            // coefficients (see SO3::inverse_jacobian_coefficients) are
            // evaluated without the 1 - cos(theta) cancellation and stay well
            // conditioned as theta approaches pi.
            const auto coefficients = SO3<T>::inverse_jacobian_coefficients(angular.squared_norm());

            const Vec3<T> linear = translation * coefficients.alpha
                - angular.cross(translation) * T(0.5)
                + angular * (angular.dot(translation) * coefficients.beta);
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
