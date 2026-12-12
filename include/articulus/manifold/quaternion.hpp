#pragma once

// clang-format off
/**
 * @file quaternion.hpp
 * @brief Compact quaternion representation used by rotational manifolds.
 */
// clang-format on

#include <articulus/math/detail/functions.hpp>
#include <articulus/math/mat3.hpp>

namespace articulus
{

    // Unit quaternions are used for joint configuration storage.  The scalar is
    // first: q = w + xi + yj + zk.  They represent the same active rotation as
    // SO3 and are normalized at the boundary where configurations are consumed.
    // clang-format off
    /**
     * @brief Quaternion in scalar-first @f$(w,x,y,z)@f$ order.
     *
     * `normalized()` and `matrix()` provide safe boundary operations for
     * configuration input. `log()` returns the local three-dimensional
     * rotation tangent and chooses the non-negative scalar representative.
     *
     * @math The rotation matrix of a unit quaternion is
     * @f$R(q)=\begin{bmatrix}1-2(y^2+z^2)&2(xy-wz)&2(xz+wy)\\2(xy+wz)&1-2(x^2+z^2)&2(yz-wx)\\2(xz-wy)&2(yz+wx)&1-2(x^2+y^2)\end{bmatrix}@f$;
     * @f$q@f$ and @f$-q@f$ are the same rotation. With @f$q=(w,r)@f$:
     * @f$\mathrm{Exp}_q(\phi)=(\cos\tfrac\theta2,\ \tfrac{\sin(\theta/2)}{\theta}\phi)@f$ and
     * @f$\log q=2\,\tfrac{\mathrm{atan2}(\|r\|,w)}{\|r\|}\,r@f$.
     * @impl Compact for configuration storage, integration, and interpolation; applying a rotation to
     * many vectors uses the matrix form to avoid repeated quaternion products. Near zero the
     * components use Taylor series (@f$\cos\tfrac\theta2=1-\tfrac{\theta^2}{8}+\tfrac{\theta^4}{384}@f$,
     * @f$\tfrac{\sin(\theta/2)}{\theta}=\tfrac12-\tfrac{\theta^2}{48}+\tfrac{\theta^4}{3840}@f$) because
     * normalizing @f$(1,\phi/2)@f$ is only accurate to @f$O(\theta^2)@f$. Integration
     * @f$q\,\mathrm{Exp}_q(v\,dt)@f$ keeps the sign of `q` (continuous in `dt`).
     * @hint Normalize at public boundaries before treating a stored quaternion as a rotation.
     */
    // clang-format on
    template <class T> struct Quaternion
    {
        T w { T(1) };
        T x { };
        T y { };
        T z { };

        constexpr Quaternion() = default;
        ARTICULUS_HD constexpr Quaternion(T w_, T x_, T y_, T z_) : w(w_), x(x_), y(y_), z(z_) { }

        ARTICULUS_HD static constexpr Quaternion identity() { return { }; }

        // clang-format off
        /** @brief Quaternion exponential of a rotation vector (rotation by @f$\|\phi\|@f$ about @f$\phi@f$). */
        // clang-format on
        ARTICULUS_HD static Quaternion exp(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            if (theta2 < math::constants<T>::small_angle_squared) {
                // cos(theta/2) = 1 - theta^2/8 + theta^4/384 and
                // sin(theta/2)/theta = 1/2 - theta^2/48 + theta^4/3840. (Normalizing
                // (1, tangent/2) instead is only right to O(theta^2) relative, which
                // is up to ~1500 double eps just below the cutoff.)
                const T theta4 = theta2 * theta2;
                const T scale = T(0.5) - theta2 / T(48) + theta4 / T(3840);
                return { T(1) - theta2 / T(8) + theta4 / T(384), tangent.x * scale,
                    tangent.y * scale, tangent.z * scale };
            }
            const T half_angle = math::sqrt(theta2) * T(0.5);
            T sine;
            T cosine;
            math::sincos(half_angle, sine, cosine);
            const T scale = sine / (T(2) * half_angle);
            return { cosine, tangent.x * scale, tangent.y * scale, tangent.z * scale };
        }

        // clang-format off
        /** @brief Quaternion of a rotation matrix (Shepperd's largest-component branch for stability). */
        // clang-format on
        ARTICULUS_HD static Quaternion from_matrix(const Mat3<T>& matrix)
        {
            const T trace = matrix.trace();
            Quaternion result;
            if (trace > T(0)) {
                const T scale = math::sqrt(trace + T(1)) * T(2);
                result.w = scale * T(0.25);
                result.x = (matrix(2, 1) - matrix(1, 2)) / scale;
                result.y = (matrix(0, 2) - matrix(2, 0)) / scale;
                result.z = (matrix(1, 0) - matrix(0, 1)) / scale;
            } else if (matrix(0, 0) > matrix(1, 1) && matrix(0, 0) > matrix(2, 2)) {
                const T scale
                    = math::sqrt(T(1) + matrix(0, 0) - matrix(1, 1) - matrix(2, 2)) * T(2);
                result.w = (matrix(2, 1) - matrix(1, 2)) / scale;
                result.x = scale * T(0.25);
                result.y = (matrix(0, 1) + matrix(1, 0)) / scale;
                result.z = (matrix(0, 2) + matrix(2, 0)) / scale;
            } else if (matrix(1, 1) > matrix(2, 2)) {
                const T scale
                    = math::sqrt(T(1) + matrix(1, 1) - matrix(0, 0) - matrix(2, 2)) * T(2);
                result.w = (matrix(0, 2) - matrix(2, 0)) / scale;
                result.x = (matrix(0, 1) + matrix(1, 0)) / scale;
                result.y = scale * T(0.25);
                result.z = (matrix(1, 2) + matrix(2, 1)) / scale;
            } else {
                const T scale
                    = math::sqrt(T(1) + matrix(2, 2) - matrix(0, 0) - matrix(1, 1)) * T(2);
                result.w = (matrix(1, 0) - matrix(0, 1)) / scale;
                result.x = (matrix(0, 2) + matrix(2, 0)) / scale;
                result.y = (matrix(1, 2) + matrix(2, 1)) / scale;
                result.z = scale * T(0.25);
            }
            return result.normalized();
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T squared_norm() const
        {
            return w * w + x * x + y * y + z * z;
        }

        // clang-format off
        /** @brief Divide by the norm; use at public boundaries before treating a quaternion as a rotation. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Quaternion normalized() const
        {
            const T length = math::sqrt(squared_norm());
            return length == T(0) ? identity()
                                  : Quaternion(w / length, x / length, y / length, z / length);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Quaternion conjugate() const
        {
            return { w, -x, -y, -z };
        }

        // clang-format off
        /**
         * @brief Rotation vector of the quaternion, with the angle in @f$[0,\pi]@f$ (sign flipped if @f$w<0@f$).
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> log() const
        {
            Quaternion value = normalized();
            if (value.w < T(0)) {
                value = { -value.w, -value.x, -value.y, -value.z };
            }

            const T vector_squared = value.x * value.x + value.y * value.y + value.z * value.z;
            if (vector_squared < math::constants<T>::small_angle_squared) {
                // 2 * asin(s) / s = 2 * (1 + s^2/6 + 3s^4/40 + ...),
                // where s is the norm of the vector part.
                const T vector_squared_squared = vector_squared * vector_squared;
                const T scale
                    = T(2) * (T(1) + vector_squared / T(6) + T(3) * vector_squared_squared / T(40));
                return { value.x * scale, value.y * scale, value.z * scale };
            }

            // atan2 remains well-conditioned both when the rotation is close
            // to identity and when it is close to pi.
            const T vector_norm = math::sqrt(vector_squared);
            const T half_angle = math::atan2(vector_norm, value.w);
            const T scale = T(2) * half_angle / vector_norm;
            return { value.x * scale, value.y * scale, value.z * scale };
        }

        // Rotation matrix of a quaternion that is already unit length; skips the
        // normalization that matrix() performs.
        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> unit_matrix() const
        {
            const Quaternion value = *this;
            const T xx = value.x * value.x;
            const T yy = value.y * value.y;
            const T zz = value.z * value.z;
            const T xy = value.x * value.y;
            const T xz = value.x * value.z;
            const T yz = value.y * value.z;
            const T wx = value.w * value.x;
            const T wy = value.w * value.y;
            const T wz = value.w * value.z;
            return {
                T(1) - T(2) * (yy + zz),
                T(2) * (xy - wz),
                T(2) * (xz + wy),
                T(2) * (xy + wz),
                T(1) - T(2) * (xx + zz),
                T(2) * (yz - wx),
                T(2) * (xz - wy),
                T(2) * (yz + wx),
                T(1) - T(2) * (xx + yy),
            };
        }

        // clang-format off
        /** @brief Rotation matrix of the (normalized) quaternion. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> matrix() const
        {
            return normalized().unit_matrix();
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Quaternion operator*(const Quaternion& other) const
        {
            return {
                w * other.w - x * other.x - y * other.y - z * other.z,
                w * other.x + x * other.w + y * other.z - z * other.y,
                w * other.y - x * other.z + y * other.w + z * other.x,
                w * other.z + x * other.y - y * other.x + z * other.w,
            };
        }
    };

} // namespace articulus
