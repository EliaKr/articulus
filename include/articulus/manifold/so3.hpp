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

            T a;
            T b;
            if (theta2 < math::constants<T>::small_angle_squared) {
                a = T(1) - theta2 / T(6);
                b = T(0.5) - theta2 / T(24);
            } else {
                const T theta = math::sqrt(theta2);
                a = math::sin(theta) / theta;
                b = (T(1) - math::cos(theta)) / theta2;
            }

            // K^2 = tangent * tangent^T - theta^2 I for K = [tangent]x.
            // Writing the entries directly avoids a general 3x3 matrix
            // multiplication in this very common exponential map.
            const T x = tangent.x;
            const T y = tangent.y;
            const T z = tangent.z;
            return SO3(Mat3<T> {
                T(1) + b * (x * x - theta2),
                -a * z + b * x * y,
                a * y + b * x * z,
                a * z + b * x * y,
                T(1) + b * (y * y - theta2),
                -a * x + b * y * z,
                -a * y + b * x * z,
                a * x + b * y * z,
                T(1) + b * (z * z - theta2),
            });
        }

        // Construct a rotation from an axis that is already normalized. This
        // is the fast path used by one-DoF rotational joints, whose axis is
        // normalized once when the model is built.
        ARTICULUS_HD static SO3 from_unit_axis_angle(const Vec3<T>& axis, T angle)
        {
            const T x = axis.x;
            const T y = axis.y;
            const T z = axis.z;
            const T sine = math::sin(angle);
            const T cosine = math::cos(angle);
            const T one_minus_cosine = T(1) - cosine;
            return SO3(Mat3<T> {
                cosine + x * x * one_minus_cosine,
                x * y * one_minus_cosine - z * sine,
                x * z * one_minus_cosine + y * sine,
                y * x * one_minus_cosine + z * sine,
                cosine + y * y * one_minus_cosine,
                y * z * one_minus_cosine - x * sine,
                z * x * one_minus_cosine - y * sine,
                z * y * one_minus_cosine + x * sine,
                cosine + z * z * one_minus_cosine,
            });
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
            // A = sin(theta) * axis.  Using atan2(||A||, cos(theta)) retains
            // the small distance from pi even when cos(theta) rounds to -1.
            const Vec3<T> antisymmetric {
                (rotation(2, 1) - rotation(1, 2)) * T(0.5),
                (rotation(0, 2) - rotation(2, 0)) * T(0.5),
                (rotation(1, 0) - rotation(0, 1)) * T(0.5),
            };
            const T antisymmetric_squared = antisymmetric.squared_norm();
            const T sine = math::sqrt(antisymmetric_squared);
            const T raw_cosine = (rotation.trace() - T(1)) * T(0.5);
            const T cosine = raw_cosine < T(-1) ? T(-1) : (raw_cosine > T(1) ? T(1) : raw_cosine);

            if (cosine > T(0) && antisymmetric_squared < math::constants<T>::small_angle_squared) {
                // theta / sin(theta) expressed in sin(theta), through fourth
                // order. This avoids cancellation in the identity limit.
                const T squared_squared = antisymmetric_squared * antisymmetric_squared;
                const T scale
                    = T(1) + antisymmetric_squared / T(6) + T(3) * squared_squared / T(40);
                return antisymmetric * scale;
            }

            const T theta = math::atan2(sine, cosine);
            if (cosine < T(0) && antisymmetric_squared < math::constants<T>::near_pi_squared) {
                // The antisymmetric part vanishes at pi. Recover the axis from
                // the largest diagonal component and the symmetric terms.
                const T one_minus_cosine = T(1) - cosine;
                const T diagonal_x = rotation(0, 0) - cosine;
                const T diagonal_y = rotation(1, 1) - cosine;
                const T diagonal_z = rotation(2, 2) - cosine;
                Vec3<T> axis;
                int largest = 0;
                if (diagonal_y > diagonal_x && diagonal_y >= diagonal_z) {
                    largest = 1;
                } else if (diagonal_z > diagonal_x && diagonal_z > diagonal_y) {
                    largest = 2;
                }

                if (largest == 0) {
                    axis.x = math::sqrt(diagonal_x < T(0) ? T(0) : diagonal_x / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.x;
                    axis.y = (rotation(0, 1) + rotation(1, 0)) / denominator;
                    axis.z = (rotation(0, 2) + rotation(2, 0)) / denominator;
                } else if (largest == 1) {
                    axis.y = math::sqrt(diagonal_y < T(0) ? T(0) : diagonal_y / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.y;
                    axis.x = (rotation(0, 1) + rotation(1, 0)) / denominator;
                    axis.z = (rotation(1, 2) + rotation(2, 1)) / denominator;
                } else {
                    axis.z = math::sqrt(diagonal_z < T(0) ? T(0) : diagonal_z / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.z;
                    axis.x = (rotation(0, 2) + rotation(2, 0)) / denominator;
                    axis.y = (rotation(1, 2) + rotation(2, 1)) / denominator;
                }

                // Below pi, the antisymmetric part selects the sign. At exact
                // pi it is zero and the positive representative is sufficient.
                if ((largest == 0 ? antisymmetric.x
                                  : (largest == 1 ? antisymmetric.y : antisymmetric.z))
                    < T(0)) {
                    axis = -axis;
                }
                return axis.normalized() * theta;
            }

            return sine > T(0) ? antisymmetric * (theta / sine) : Vec3<T> { };
        }

        ARTICULUS_HD static Mat3<T> left_jacobian(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;
            T b;
            T c;
            if (theta2 < math::constants<T>::small_angle_squared) {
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
            if (theta2 < math::constants<T>::small_angle_squared) {
                a = T(1) / T(12) + theta2 / T(720);
            } else {
                const T theta = math::sqrt(theta2);
                // This form is equivalent to (1 + cos(theta)) / sin(theta),
                // but avoids cancellation in the numerator near pi.
                a = T(1) / theta2 - math::sin(theta) / (T(2) * theta * (T(1) - math::cos(theta)));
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
