#pragma once

#include <articulus/manifold/quaternion.hpp>

#include <cmath>

namespace articulus {

    template <class T>
    struct SO3 {
        Mat3<T> rotation = Mat3<T>::identity();

        ARTICULUS_HD constexpr SO3() = default;
        ARTICULUS_HD explicit constexpr SO3(const Mat3<T>& matrix) : rotation(matrix) {}
        ARTICULUS_HD explicit SO3(const Quaternion<T>& quaternion)
            : rotation(quaternion.matrix()) {}

        ARTICULUS_HD static constexpr SO3 identity() { return SO3{}; }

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
            }
            else {
                using std::cos;
                using std::sin;
                const T theta = sqrt_value(theta2);
                a = sin(theta) / theta;
                b = (T(1) - cos(theta)) / theta2;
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

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO3 inverse() const
        {
            return SO3(rotation.transpose());
        }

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
            using std::acos;
            using std::sin;
            const T cosine = clamp_value((rotation.trace() - T(1)) / T(2), T(-1), T(1));
            const T theta = acos(cosine);
            const Vec3<T> antisymmetric{
                rotation(2, 1) - rotation(1, 2),
                rotation(0, 2) - rotation(2, 0),
                rotation(1, 0) - rotation(0, 1),
            };

            if (theta < T(1e-7)) {
                return antisymmetric * T(0.5);
            }

            if (T(3.14159265358979323846) - theta < T(1e-5)) {
                // The antisymmetric part becomes poorly conditioned at pi. Select
                // the largest diagonal entry to recover a stable axis.
                const T xx = max_value(T(0), (rotation(0, 0) + T(1)) / T(2));
                const T yy = max_value(T(0), (rotation(1, 1) + T(1)) / T(2));
                const T zz = max_value(T(0), (rotation(2, 2) + T(1)) / T(2));
                Vec3<T> axis;
                if (xx >= yy && xx >= zz) {
                    axis.x = sqrt_value(xx);
                    axis.y = (rotation(0, 1) + rotation(1, 0)) / (T(4) * axis.x);
                    axis.z = (rotation(0, 2) + rotation(2, 0)) / (T(4) * axis.x);
                }
                else if (yy >= zz) {
                    axis.y = sqrt_value(yy);
                    axis.x = (rotation(0, 1) + rotation(1, 0)) / (T(4) * axis.y);
                    axis.z = (rotation(1, 2) + rotation(2, 1)) / (T(4) * axis.y);
                }
                else {
                    axis.z = sqrt_value(zz);
                    axis.x = (rotation(0, 2) + rotation(2, 0)) / (T(4) * axis.z);
                    axis.y = (rotation(1, 2) + rotation(2, 1)) / (T(4) * axis.z);
                }
                return axis.normalized() * theta;
            }

            return antisymmetric * (theta / (T(2) * sin(theta)));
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
            }
            else {
                using std::cos;
                using std::sin;
                const T theta = sqrt_value(theta2);
                b = (T(1) - cos(theta)) / theta2;
                c = (theta - sin(theta)) / (theta2 * theta);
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
            }
            else {
                using std::cos;
                using std::sin;
                const T theta = sqrt_value(theta2);
                a = T(1) / theta2 - (T(1) + cos(theta)) / (T(2) * theta * sin(theta));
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

    private:
        ARTICULUS_HD static T sqrt_value(T value)
        {
            using std::sqrt;
            return sqrt(value);
        }

        ARTICULUS_HD static T clamp_value(T value, T low, T high)
        {
            return value < low ? low : (value > high ? high : value);
        }

        ARTICULUS_HD static T max_value(T lhs, T rhs)
        {
            return lhs > rhs ? lhs : rhs;
        }
    };

} // namespace articulus
