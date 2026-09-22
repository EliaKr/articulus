#pragma once

#include <articulus/spatial/transform.hpp>

#include <type_traits>

namespace articulus
{

    // Spatial inertia is stored as mass, center of mass in the body frame, and
    // rotational inertia about the center of mass expressed in that frame.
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

        // Add two physical inertias using their COM representation.  Keeping
        // CRBA's composite-inertia pass in this compact representation avoids
        // materializing a dense 6x6 matrix for every body.
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialInertia& operator+=(
            const SpatialInertia& other)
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
                    const Mat3<T> com_shift { y * y + z * z, -x * y, -x * z,
                        -x * y, x * x + z * z, -y * z, -x * z, -y * z, x * x + y * y };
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
                const Mat3<T> com_shift { y * y + z * z, -x * y, -x * z,
                    -x * y, x * x + z * z, -y * z, -x * z, -y * z, x * x + y * y };
                inertia_com = origin_inertia - total_mass * com_shift;
            }
            mass = total_mass;
            return *this;
        }
    };

} // namespace articulus
