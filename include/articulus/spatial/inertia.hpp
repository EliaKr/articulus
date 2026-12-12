#pragma once

// clang-format off
/**
 * @file inertia.hpp
 * @brief Physical spatial inertia and its fixed-size operations.
 */
// clang-format on

#include <articulus/spatial/transform.hpp>

#include <type_traits>

namespace articulus
{

    // clang-format off
    /**
     * @brief Physical rigid-body inertia parameterized by mass, center, and COM inertia.
     *
     * The representation is compact for model storage. General articulated
     * six-by-six operators use `SpatialMatrix6` in the ABA workspace.
     *
     * @math A body of mass @f$m@f$, center of mass @f$c@f$ and rotational inertia @f$I_C@f$ about the
     * COM (all in the body frame) has, about the body origin,
     * @f[
     *   I_O=I_C-m[c]_\times^2=I_C+m(\|c\|^2\mathbf 1-cc^{\mathsf T}),
     *   \qquad
     *   I^{\mathrm{sp}}=\begin{bmatrix}I_O&m[c]_\times\\-m[c]_\times&m\mathbf 1\end{bmatrix},
     * @f]
     * and acts on a spatial acceleration @f$A=(\alpha,a)@f$ as
     * @f$IA=(I_C\alpha+c\times f,\ f)@f$ with @f$f=m(a-c\times\alpha)@f$.
     * @impl Storing @f$(m,c,I_C)@f$ (13 scalars) keeps composite-inertia merging in physical form
     * (parallel-axis theorem) without a dense @f$6\times6@f$ per body.
     */
    // clang-format on
    template <class T> struct CompactInertia;

    template <class T> struct SpatialInertia
    {
        T mass { };
        Vec3<T> center { };
        Mat3<T> inertia_com { };

        // clang-format off
        /** @brief Build from mass, center of mass, and rotational inertia about the COM (body frame). */
        // clang-format on
        ARTICULUS_HD static SpatialInertia from_com(
            T mass_, const Vec3<T>& center_, const Mat3<T>& inertia_com_)
        {
            return { mass_, center_, inertia_com_ };
        }

        // clang-format off
        /**
         * @brief Rotational inertia about the body origin, @f$I_O=I_C+m(\|c\|^2\mathbf 1-cc^{\mathsf T})@f$ (parallel-axis theorem).
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Mat3<T> inertia_origin() const
        {
            const T x = center.x;
            const T y = center.y;
            const T z = center.z;
            const T m = mass;
            return { inertia_com.v[0] + m * (y * y + z * z), inertia_com.v[1] - m * x * y,
                inertia_com.v[2] - m * x * z, inertia_com.v[3] - m * x * y,
                inertia_com.v[4] + m * (x * x + z * z), inertia_com.v[5] - m * y * z,
                inertia_com.v[6] - m * x * z, inertia_com.v[7] - m * y * z,
                inertia_com.v[8] + m * (x * x + y * y) };
        }

        // clang-format off
        /**
         * @brief Apply the inertia to a spatial acceleration: @f$F=IA@f$.
         *
         * @math @f$f=m(a-c\times\alpha)@f$, @f$n=I_C\alpha+c\times f@f$.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& a) const
        {
            const Vec3<T> force = (a.linear - center.cross(a.angular)) * mass;
            return { inertia_com * a.angular + center.cross(force), force };
        }

        // clang-format off
        /** @brief Spatial momentum @f$h=IV@f$ of a spatial velocity (same formula as `mul`). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> momentum(const SpatialMotion<T>& v) const
        {
            const Vec3<T> force = (v.linear - center.cross(v.angular)) * mass;
            return { inertia_com * v.angular + center.cross(force), force };
        }

        // clang-format off
        /**
         * @brief Transform this physical inertia through a motion transform into the parent frame.
         *
         * @math @f$m'=m@f$, @f$c'=r+E^{\mathsf T}c@f$, @f$I_C'=E^{\mathsf T}I_CE@f$ (a rotation of the
         * COM inertia; no parallel-axis term because it is still about the COM). Unlike the general
         * @f$6\times6@f$ operator used by ABA, a composite inertia remains physical.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia transform_to_parent(
            const SpatialTransform<T>& X) const
        {
            const Mat3<T> Et = X.E.transpose();
            return { mass, X.r + Et * center, (Et * inertia_com) * X.E };
        }

        // clang-format off
        /**
         * @brief `*this += child.transform_to_parent(X)`, fused.
         *
         * The child's COM inertia is rotated once (exploiting its symmetry) and merged with the
         * parallel-axis theorem directly in COM form, instead of materializing the transformed child
         * and converting both operands to origin-referenced inertias and back.
         *
         * @math With reduced mass @f$\mu=\tfrac{m_1m_2}{m_1+m_2}@f$ and center offset @f$d@f$:
         * @f$I_C\mathrel{+}=E^{\mathsf T}I_2E+\mu(\|d\|^2\mathbf 1-dd^{\mathsf T})@f$, and the new COM is the
         * mass-weighted mean.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE void add_transformed_child(
            const SpatialInertia& child, const SpatialTransform<T>& X)
        {
            const T total_mass = mass + child.mass;
            if constexpr (std::is_arithmetic_v<T>) {
                if (total_mass == T(0)) {
                    *this += child.transform_to_parent(X);
                    return;
                }
            }
            const T* E = X.E.v;
            const T* I = child.inertia_com.v;

            // A = E^T * I_child, then Ir = A * E (symmetric: 6 unique entries).
            T A[9];
            for (int i = 0; i < 3; ++i) {
                for (int k = 0; k < 3; ++k) {
                    A[i * 3 + k] = E[0 * 3 + i] * I[0 * 3 + k] + E[1 * 3 + i] * I[1 * 3 + k]
                        + E[2 * 3 + i] * I[2 * 3 + k];
                }
            }
            T Ir[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    Ir[i * 3 + j] = A[i * 3 + 0] * E[0 * 3 + j] + A[i * 3 + 1] * E[1 * 3 + j]
                        + A[i * 3 + 2] * E[2 * 3 + j];
                }
            }

            const Vec3<T> child_center = { X.r.x + E[0] * child.center.x + E[3] * child.center.y
                    + E[6] * child.center.z,
                X.r.y + E[1] * child.center.x + E[4] * child.center.y + E[7] * child.center.z,
                X.r.z + E[2] * child.center.x + E[5] * child.center.y + E[8] * child.center.z };

            T inverse_mass;
            if constexpr (std::is_arithmetic_v<T>) {
                inverse_mass = T(1) / total_mass;
            } else {
                const auto positive = total_mass > T(0);
                const T safe_mass = select(positive, total_mass, T(1));
                inverse_mass = select(positive, T(1) / safe_mass, T(0));
            }
            const T reduced_mass = mass * child.mass * inverse_mass;
            const T dx = center.x - child_center.x;
            const T dy = center.y - child_center.y;
            const T dz = center.z - child_center.z;
            const T d2 = dx * dx + dy * dy + dz * dz;

            T* P = inertia_com.v;
            P[0] += Ir[0] + reduced_mass * (d2 - dx * dx);
            P[4] += Ir[4] + reduced_mass * (d2 - dy * dy);
            P[8] += Ir[8] + reduced_mass * (d2 - dz * dz);
            P[1] += Ir[1] - reduced_mass * dx * dy;
            P[2] += Ir[2] - reduced_mass * dx * dz;
            P[5] += Ir[5] - reduced_mass * dy * dz;
            P[3] = P[1];
            P[6] = P[2];
            P[7] = P[5];

            center = { (mass * center.x + child.mass * child_center.x) * inverse_mass,
                (mass * center.y + child.mass * child_center.y) * inverse_mass,
                (mass * center.z + child.mass * child_center.z) * inverse_mass };
            mass = total_mass;
        }

        // clang-format off
        /**
         * @brief Add two physical inertias expressed in the same frame (mass, COM, and inertia combine).
         *
         * Adds first moments and origin inertias and re-expresses the sum about the new COM; keeping
         * the composite-inertia pass in this compact representation avoids a dense @f$6\times6@f$ per body.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia& operator+=(const SpatialInertia& other)
        {
            const T total_mass = mass + other.mass;
            const Vec3<T> first_moment = mass * center + other.mass * other.center;
            const Mat3<T> origin_inertia = inertia_origin() + other.inertia_origin();

            if constexpr (std::is_arithmetic_v<T>) {
                if (total_mass != T(0)) {
                    center = first_moment / total_mass;
                    const T x = center.x;
                    const T y = center.y;
                    const T z = center.z;
                    const Mat3<T> com_shift { y * y + z * z, -x * y, -x * z, -x * y, x * x + z * z,
                        -y * z, -x * z, -y * z, x * x + y * y };
                    inertia_com = origin_inertia - total_mass * com_shift;
                } else {
                    center = { };
                    inertia_com = origin_inertia;
                }
            } else {
                const auto positive = total_mass > T(0);
                const T safe_mass = select(positive, total_mass, T(1));
                const T inverse_mass = select(positive, T(1) / safe_mass, T(0));
                center = first_moment * inverse_mass;
                const T x = center.x;
                const T y = center.y;
                const T z = center.z;
                const Mat3<T> com_shift { y * y + z * z, -x * y, -x * z, -x * y, x * x + z * z,
                    -y * z, -x * z, -y * z, x * x + y * y };
                inertia_com = origin_inertia - total_mass * com_shift;
            }
            mass = total_mass;
            return *this;
        }
    };

    // clang-format off
    /**
     * @brief The ten independent numbers of a `SpatialInertia`, stored where memory traffic matters.
     *
     * The batched backends keep one of these per body (and per robot, with per-robot parameters) and
     * rebuild the inertia or its 6x6 matrix where it is used: reading 80 bytes instead of 392 per
     * body is worth far more than the few multiplications of the rebuild.
     */
    // clang-format on
    template <class T> struct CompactInertia
    {
        T mass { };
        Vec3<T> center { };
        T xx { }, xy { }, xz { }, yy { }, yz { }, zz { };

        /** @brief The upper triangle of a symmetric `inertia.inertia_com`. */
        ARTICULUS_HD static CompactInertia from(const SpatialInertia<T>& inertia)
        {
            const Mat3<T>& I = inertia.inertia_com;
            return { inertia.mass, inertia.center, I.v[0], I.v[1], I.v[2], I.v[4], I.v[5], I.v[8] };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& a) const
        {
            const Vec3<T> force = (a.linear - center.cross(a.angular)) * mass;
            const Vec3<T> torque { xx * a.angular.x + xy * a.angular.y + xz * a.angular.z,
                xy * a.angular.x + yy * a.angular.y + yz * a.angular.z,
                xz * a.angular.x + yz * a.angular.y + zz * a.angular.z };
            return { torque + center.cross(force), force };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> momentum(const SpatialMotion<T>& v) const
        {
            return mul(v);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia<T> transform_to_parent(
            const SpatialTransform<T>& X) const
        {
            return expand().transform_to_parent(X);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE operator SpatialInertia<T>() const { return expand(); }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia<T> expand() const
        {
            SpatialInertia<T> result;
            result.mass = mass;
            result.center = center;
            result.inertia_com.v[0] = xx;
            result.inertia_com.v[1] = xy;
            result.inertia_com.v[2] = xz;
            result.inertia_com.v[3] = xy;
            result.inertia_com.v[4] = yy;
            result.inertia_com.v[5] = yz;
            result.inertia_com.v[6] = xz;
            result.inertia_com.v[7] = yz;
            result.inertia_com.v[8] = zz;
            return result;
        }
    };

} // namespace articulus
