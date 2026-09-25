#pragma once

// clang-format off
/**
 * @file se3.hpp
 * @brief Spatial SE(3) pose and tangent operations.
 */
// clang-format on

#include <articulus/manifold/so3.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Six-dimensional tangent in angular-first @f$(angular,linear)@f$ order.
     *
     * The SE(3) tangent @f$\xi=(\phi,\rho)@f$ (rotation vector, translation-like part).
     */
    // clang-format on
    template <class T> struct Twist6
    {
        Vec3<T> angular { };
        Vec3<T> linear { };
    };

    // clang-format off
    /**
     * @brief Spatial rigid transform mapping child points into parent points.
     *
     * `translation` is the child origin expressed in the parent frame. The
     * exponential and logarithm include the SO(3) translational Jacobian.
     *
     * @math @f${}^{P}x={}^{P}R_C\,{}^{C}x+{}^{P}t_C@f$; composition
     * @f$(R_1,t_1)(R_2,t_2)=(R_1R_2,\ R_1t_2+t_1)@f$. The exponential is
     * @f$\mathrm{Exp}(\phi,\rho)=\bigl(\mathrm{Exp}(\phi),\ J_l(\phi)\rho\bigr)@f$ (the translation is the
     * average rotation of the body-fixed translation along the motion) and the logarithm is
     * @f$(\phi,\,J_l(\phi)^{-1}p)@f$ with @f$\phi=\log R@f$, evaluated without forming a matrix as
     * @f$J_l^{-1}p=\alpha p-\tfrac12\phi\times p+\beta\,\phi(\phi\cdot p)@f$, where
     * @f$\alpha=1-\tfrac{\theta^2}{12}-\tfrac{\theta^4}{720}@f$ and @f$\beta=\tfrac1{12}+\tfrac{\theta^2}{720}@f$ near zero
     * (stable closed forms elsewhere). The @f$6\times6@f$ Jacobian is
     * @f$\bigl[\begin{smallmatrix}J_l&0\\Q&J_l\end{smallmatrix}\bigr]@f$.
     * @guide{Section "Derivation of the SE(3) exponential and its Jacobians"}
     */
    // clang-format on
    template <class T> struct SE3
    {
        SO3<T> rotation { };
        Vec3<T> translation { };

        ARTICULUS_HD constexpr SE3() = default;
        ARTICULUS_HD constexpr SE3(const SO3<T>& r, const Vec3<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE3 identity() { return SE3 { }; }

        // clang-format off
        /** @brief Exponential map @f$\mathrm{Exp}(\phi,\rho)=(\mathrm{Exp}(\phi),J_l(\phi)\rho)@f$. */
        // clang-format on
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

        // clang-format off
        /** @brief Logarithm: @f$(\phi,J_l(\phi)^{-1}p)@f$ with @f$\phi=\log R@f$. */
        // clang-format on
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

        // clang-format off
        /** @brief Inverse pose, @f$(R^{\mathsf T},-R^{\mathsf T}t)@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 inverse() const
        {
            const SO3<T> r_inv = rotation.inverse();
            return { r_inv, r_inv.act(-translation) };
        }

        // clang-format off
        /** @brief Transform a point, @f$Rp+t@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> act(const Vec3<T>& point) const
        {
            return rotation.act(point) + translation;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 operator*(const SE3& other) const
        {
            return { rotation * other.rotation, act(other.translation) };
        }

        // Adjoint action on [angular; linear] twists.
        // clang-format off
        /**
         * @brief Adjoint action on a twist: @f$\mathrm{Ad}_g(\omega,v)=(R\omega,\ Rv+t\times R\omega)@f$.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist6<T> adjoint(const Twist6<T>& twist) const
        {
            const Vec3<T> angular = rotation.act(twist.angular);
            return { angular, rotation.act(twist.linear) + translation.cross(angular) };
        }
    };

} // namespace articulus
