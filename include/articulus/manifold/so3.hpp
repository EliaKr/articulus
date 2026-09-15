#pragma once

#include <articulus/manifold/quaternion.hpp>
#include <articulus/math/detail/functions.hpp>

namespace articulus
{

    template <class T> struct SO3
    {
        Mat3<T> rotation = Mat3<T>::identity();

        ARTICULUS_HD constexpr SO3() = default;
        ARTICULUS_HD explicit constexpr SO3(const Mat3<T>& matrix) : rotation(matrix) { }
        ARTICULUS_HD explicit SO3(const Quaternion<T>& quaternion) : rotation(quaternion.matrix())
        { }

        ARTICULUS_HD static constexpr SO3 identity() { return SO3 { }; }

        ARTICULUS_HD static SO3 exp(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;

            T a;
            T b;
            if (theta2 < T(1e-12)) {
                a = T(1) - theta2 / T(6);
                b = T(0.5) - theta2 / T(24);
            } else {
                const T theta = math::sqrt(theta2);
                a = math::sin(theta) / theta;
                b = (T(1) - math::cos(theta)) / theta2;
            }

            Mat3<T> result = Mat3<T>::identity();
            result += K * a;
            result += K2 * b;
            return SO3(result);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const Mat3<T>& matrix() const { return rotation; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Quaternion<T> quaternion() const
        {
            return Quaternion<T>::from_matrix(rotation);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO3 inverse() const { return SO3(rotation.transpose()); }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> act(const Vec3<T>& value) const
        {
            return rotation * value;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO3 operator*(const SO3& other) const
        {
            return SO3(rotation * other.rotation);
        }

        ARTICULUS_HD Vec3<T> log() const
        {
            // Recover the logarithm through a unit quaternion.  In particular,
            // this retains the small scalar component of rotations just below
            // pi, which a trace/acos implementation can round away.
            return Quaternion<T>::from_matrix(rotation).log();
        }

        ARTICULUS_HD static Mat3<T> left_jacobian(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;
            T b;
            T c;
            if (theta2 < T(1e-12)) {
                b = T(0.5) - theta2 / T(24);
                c = T(1) / T(6) - theta2 / T(120);
            } else {
                const T theta = math::sqrt(theta2);
                b = (T(1) - math::cos(theta)) / theta2;
                c = (theta - math::sin(theta)) / (theta2 * theta);
            }
            Mat3<T> result = Mat3<T>::identity();
            result += K * b;
            result += K2 * c;
            return result;
        }

        ARTICULUS_HD static Mat3<T> right_jacobian(const Vec3<T>& tangent)
        {
            return left_jacobian(-tangent);
        }

        ARTICULUS_HD static Mat3<T> left_jacobian_inverse(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;
            T a;
            if (theta2 < T(1e-12)) {
                a = T(1) / T(12) + theta2 / T(720);
            } else {
                const T theta = math::sqrt(theta2);
                a = T(1) / theta2 - (T(1) + math::cos(theta)) / (T(2) * theta * math::sin(theta));
            }
            Mat3<T> result = Mat3<T>::identity();
            result -= K * T(0.5);
            result += K2 * a;
            return result;
        }

        ARTICULUS_HD static Mat3<T> right_jacobian_inverse(const Vec3<T>& tangent)
        {
            return left_jacobian_inverse(-tangent);
        }
    };

} // namespace articulus
