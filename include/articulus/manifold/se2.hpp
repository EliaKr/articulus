#pragma once

// clang-format off
/**
 * @file se2.hpp
 * @brief Planar SE(2) pose and tangent operations.
 */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/manifold/so2.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/math/vec2.hpp>

namespace articulus
{

    // clang-format off
    /** @brief SE(2) tangent vector @f$(\omega,\rho_x,\rho_y)@f$ (angular, planar linear). */
    // clang-format on
    template <class T> struct Twist3
    {
        T angular { };
        Vec2<T> linear { };
    };

    // clang-format off
    /**
     * @brief Planar rigid transform composed of SO(2) rotation and translation.
     *
     * Exponential and logarithm include the rotation/translation Jacobian
     * coupling rather than treating the two parts independently.
     *
     * @math @f$\mathrm{Exp}(\omega,\rho)=(R(\omega),\,J(\omega)\rho)@f$ with @f$J(\theta)=aI+bK_2@f$,
     * @f$a=\tfrac{\sin\theta}{\theta}@f$, @f$b=\tfrac{1-\cos\theta}{\theta}@f$ (so @f$J=\int_0^1R(s\theta)ds@f$) and
     * @f$J^{-1}=\tfrac{aI-bK_2}{a^2+b^2}@f$ because @f$K_2^2=-I@f$. The coefficients use Taylor series near
     * zero and the half-angle form of @f$b@f$ elsewhere.
     */
    // clang-format on
    template <class T> struct SE2
    {
        SO2<T> rotation { };
        Vec2<T> translation { };

        ARTICULUS_HD constexpr SE2() = default;
        ARTICULUS_HD constexpr SE2(const SO2<T>& r, const Vec2<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE2 identity() { return SE2 { }; }

        // exp and log share the matrix V(theta) = [[a, -b], [b, a]] with
        //
        //   a = sin(theta) / theta        b = (1 - cos(theta)) / theta.
        //
        // 1 - cos(theta) cancels for small angles (relative error about
        // eps / theta^2, which cost float about 14 eps), so it is evaluated as
        // 2 sin^2(theta/2), giving a = 2 sin(theta/2) cos(theta/2) / theta and
        // b = 2 sin^2(theta/2) / theta. Below the small-angle cutoff the Taylor
        // series is used.
        struct Coefficients
        {
            T a;
            T b;
        };

        ARTICULUS_HD static Coefficients coefficients(T theta)
        {
            const T theta2 = theta * theta;
            if (theta2 < math::constants<T>::small_angle_squared) {
                return { T(1) - theta2 / T(6), theta / T(2) - theta * theta2 / T(24) };
            }
            const T half_angle = theta * T(0.5);
            const T sine = math::sin(half_angle);
            const T cosine = math::cos(half_angle);
            return { T(2) * sine * cosine / theta, T(2) * sine * sine / theta };
        }

        ARTICULUS_HD static SE2 exp(const Twist3<T>& tangent)
        {
            const T theta = tangent.angular;
            const auto [a, b] = coefficients(theta);
            return { SO2<T>::exp(theta),
                { a * tangent.linear.x - b * tangent.linear.y,
                    b * tangent.linear.x + a * tangent.linear.y } };
        }

        ARTICULUS_HD Twist3<T> log() const
        {
            const T theta = rotation.log();
            const auto [a, b] = coefficients(theta);
            const T inverse_determinant = T(1) / (a * a + b * b);
            return { theta,
                { inverse_determinant * (a * translation.x + b * translation.y),
                    inverse_determinant * (-b * translation.x + a * translation.y) } };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE2 inverse() const
        {
            const SO2<T> inverse_rotation = rotation.inverse();
            const T c = math::cos(inverse_rotation.angle);
            const T s = math::sin(inverse_rotation.angle);
            return { inverse_rotation,
                { -(c * translation.x - s * translation.y),
                    -(s * translation.x + c * translation.y) } };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> act(const Vec2<T>& point) const
        {
            const T c = math::cos(rotation.angle);
            const T s = math::sin(rotation.angle);
            return { c * point.x - s * point.y + translation.x,
                s * point.x + c * point.y + translation.y };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE2 operator*(const SE2& other) const
        {
            return { rotation * other.rotation, act(other.translation) };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist3<T> adjoint(const Twist3<T>& twist) const
        {
            const T c = math::cos(rotation.angle);
            const T s = math::sin(rotation.angle);
            const Vec2<T> rotated { c * twist.linear.x - s * twist.linear.y,
                s * twist.linear.x + c * twist.linear.y };
            return { twist.angular,
                { rotated.x + translation.y * twist.angular,
                    rotated.y - translation.x * twist.angular } };
        }
    };

} // namespace articulus
