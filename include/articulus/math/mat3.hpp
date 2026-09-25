#pragma once

// clang-format off
/** @file mat3.hpp @brief Fixed-size row-major three-by-three matrix. */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/math/vec3.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Small row-major 3-by-3 matrix value type.
     *
     * Nine values stored row-major in `v`; products are written out explicitly (27 multiplies,
     * no loop) so host and device compilers keep them in registers.
     * @math `skew(a)` is @f$[a]_\times=\begin{bmatrix}0&-a_z&a_y\\a_z&0&-a_x\\-a_y&a_x&0\end{bmatrix}@f$;
     * `rotation_x/y/z` are the right-handed elementary rotations; `from_axis_angle` uses Rodrigues'
     * formula.
     */
    // clang-format on
    template <class T> struct Mat3
    {
        T v[9] { };

        ARTICULUS_HD constexpr Mat3() = default;

        ARTICULUS_HD constexpr Mat3(T m00, T m01, T m02, T m10, T m11, T m12, T m20, T m21, T m22) :
            v { m00, m01, m02, m10, m11, m12, m20, m21, m22 }
        { }

        ARTICULUS_HD static constexpr Mat3 identity()
        {
            return { T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(1) };
        }

        ARTICULUS_HD static constexpr Mat3 zero() { return { }; }

        // clang-format off
        /** @brief Cross-product matrix @f$[a]_\times@f$, so @f$[a]_\times b=a\times b@f$. */
        // clang-format on
        ARTICULUS_HD static constexpr Mat3 skew(const Vec3<T>& a)
        {
            return { T(0), -a.z, a.y, a.z, T(0), -a.x, -a.y, a.x, T(0) };
        }

        ARTICULUS_HD static Mat3 rotation_x(T angle)
        {
            const T c = math::cos(angle);
            const T s = math::sin(angle);
            return { T(1), T(0), T(0), T(0), c, -s, T(0), s, c };
        }

        ARTICULUS_HD static Mat3 rotation_y(T angle)
        {
            const T c = math::cos(angle);
            const T s = math::sin(angle);
            return { c, T(0), s, T(0), T(1), T(0), -s, T(0), c };
        }

        ARTICULUS_HD static Mat3 rotation_z(T angle)
        {
            const T c = math::cos(angle);
            const T s = math::sin(angle);
            return { c, -s, T(0), s, c, T(0), T(0), T(0), T(1) };
        }

        // clang-format off
        /** @brief Rotation by `angle` about `axis` (normalized internally): Rodrigues' formula. */
        // clang-format on
        ARTICULUS_HD static Mat3 from_axis_angle(Vec3<T> axis, T angle)
        {
            axis = axis.normalized();
            const Mat3 K = skew(axis);
            const Mat3 K2 = K * K;
            const T c = math::cos(angle);
            const T s = math::sin(angle);
            Mat3 result = identity();
            result += K * s;
            result += K2 * (T(1) - c);
            return result;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T& operator()(int row, int col)
        {
            return v[row * 3 + col];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const T& operator()(int row, int col) const
        {
            return v[row * 3 + col];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3& operator+=(const Mat3& other)
        {
            for (int i = 0; i < 9; ++i) {
                v[i] += other.v[i];
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3& operator-=(const Mat3& other)
        {
            for (int i = 0; i < 9; ++i) {
                v[i] -= other.v[i];
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3& operator*=(T scalar)
        {
            for (T& value : v) {
                value *= scalar;
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> operator*(const Vec3<T>& x) const
        {
            return {
                v[0] * x.x + v[1] * x.y + v[2] * x.z,
                v[3] * x.x + v[4] * x.y + v[5] * x.z,
                v[6] * x.x + v[7] * x.y + v[8] * x.z,
            };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3 operator*(const Mat3& other) const
        {
            // Keep this fixed-size operation fully explicit. It is used in
            // every kinematics support-path update; the generic triply nested
            // loop inhibits the compiler's best scheduling and SIMD choices
            // on some host and device compilers.
            return {
                v[0] * other.v[0] + v[1] * other.v[3] + v[2] * other.v[6],
                v[0] * other.v[1] + v[1] * other.v[4] + v[2] * other.v[7],
                v[0] * other.v[2] + v[1] * other.v[5] + v[2] * other.v[8],
                v[3] * other.v[0] + v[4] * other.v[3] + v[5] * other.v[6],
                v[3] * other.v[1] + v[4] * other.v[4] + v[5] * other.v[7],
                v[3] * other.v[2] + v[4] * other.v[5] + v[5] * other.v[8],
                v[6] * other.v[0] + v[7] * other.v[3] + v[8] * other.v[6],
                v[6] * other.v[1] + v[7] * other.v[4] + v[8] * other.v[7],
                v[6] * other.v[2] + v[7] * other.v[5] + v[8] * other.v[8],
            };
        }

        // clang-format off
        /** @brief Transpose (the inverse for a rotation). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3 transpose() const
        {
            return { v[0], v[3], v[6], v[1], v[4], v[7], v[2], v[5], v[8] };
        }

        // clang-format off
        /** @brief Sum of the diagonal, @f$v_0+v_4+v_8@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE T trace() const { return v[0] + v[4] + v[8]; }

        // clang-format off
        /** @brief Determinant. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE T determinant() const
        {
            return v[0] * (v[4] * v[8] - v[5] * v[7]) - v[1] * (v[3] * v[8] - v[5] * v[6])
                + v[2] * (v[3] * v[7] - v[4] * v[6]);
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> operator+(Mat3<T> lhs, const Mat3<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> operator-(Mat3<T> lhs, const Mat3<T>& rhs)
    {
        return lhs -= rhs;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> operator*(Mat3<T> value, T scalar)
    {
        return value *= scalar;
    }

    template <class T> ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> operator*(T scalar, Mat3<T> value)
    {
        return value *= scalar;
    }

} // namespace articulus
