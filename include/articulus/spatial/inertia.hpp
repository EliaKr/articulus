#pragma once

/**
 * @file inertia.hpp
 * @brief Physical spatial inertia and its fixed-size operations.
 */

#include <articulus/spatial/transform.hpp>

#include <type_traits>

namespace articulus
{

    // Spatial inertia is stored as mass, center of mass in the body frame, and
    // rotational inertia about the center of mass expressed in that frame.
    /**
     * @brief Physical rigid-body inertia parameterized by mass, center, and COM inertia.
     *
     * The representation is compact for model storage. General articulated
     * six-by-six operators use `SpatialMatrix6` in the ABA workspace.
     */
    template <class T> struct SpatialInertia
    {
        T mass { };
        Vec3<T> center { };
        Mat3<T> inertia_com { };

        ARTICULUS_HD static SpatialInertia from_com(
            T mass_, const Vec3<T>& center_, const Mat3<T>& inertia_com_)
        {
            return { mass_, center_, inertia_com_ };
        }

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

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& a) const
        {
            const Vec3<T> force = (a.linear - center.cross(a.angular)) * mass;
            return { inertia_com * a.angular + center.cross(force), force };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> momentum(const SpatialMotion<T>& v) const
        {
            const Vec3<T> force = (v.linear - center.cross(v.angular)) * mass;
            return { inertia_com * v.angular + center.cross(force), force };
        }

        // Transform this physical rigid-body inertia through an Xup transform
        // into the parent frame.  Unlike the general 6x6 operator used by
        // ABA, a composite CRBA inertia remains a physical inertia, so its
        // mass, center, and 3x3 COM inertia are sufficient.
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia transform_to_parent(
            const SpatialTransform<T>& X) const
        {
            const Mat3<T> Et = X.E.transpose();
            return { mass, X.r + Et * center, (Et * inertia_com) * X.E };
        }

        // *this += child.transform_to_parent(X), fused: the child's COM
        // inertia is rotated once (exploiting its symmetry) and merged with
        // the parallel-axis theorem directly in COM form, instead of
        // materializing the transformed child and then converting both
        // operands to origin-referenced inertias and back.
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

            const T inverse_mass = T(1) / total_mass;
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

        // Add two physical inertias using their COM representation.  Keeping
        // CRBA's composite-inertia pass in this compact representation avoids
        // materializing a dense 6x6 matrix for every body.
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
                center = first_moment / total_mass;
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

} // namespace articulus
