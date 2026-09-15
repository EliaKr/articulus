#pragma once

#include <articulus/config.hpp>
#include <articulus/manifold/so2.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/math/vec2.hpp>

namespace articulus
{

    template <class T> struct Twist3
    {
        T angular { };
        Vec2<T> linear { };
    };

    template <class T> struct SE2
    {
        SO2<T> rotation { };
        Vec2<T> translation { };

        ARTICULUS_HD constexpr SE2() = default;
        ARTICULUS_HD constexpr SE2(const SO2<T>& r, const Vec2<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE2 identity() { return SE2 { }; }

        ARTICULUS_HD static SE2 exp(const Twist3<T>& tangent)
        {
            const T theta = tangent.angular;
            const T theta2 = theta * theta;
            T a;
            T b;
            if (theta2 < math::constants<T>::small_angle_squared) {
                a = T(1) - theta2 / T(6);
                b = theta / T(2) - theta * theta2 / T(24);
            } else {
                a = math::sin(theta) / theta;
                b = (T(1) - math::cos(theta)) / theta;
            }
            return { SO2<T>::exp(theta),
                { a * tangent.linear.x - b * tangent.linear.y,
                    b * tangent.linear.x + a * tangent.linear.y } };
        }

        ARTICULUS_HD Twist3<T> log() const
        {
            const T theta = rotation.log();
            const T theta2 = theta * theta;
            T a;
            T b;
            if (theta2 < math::constants<T>::small_angle_squared) {
                a = T(1) - theta2 / T(6);
                b = theta / T(2) - theta * theta2 / T(24);
            } else {
                a = math::sin(theta) / theta;
                b = (T(1) - math::cos(theta)) / theta;
            }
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
