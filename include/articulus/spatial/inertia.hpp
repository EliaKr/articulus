#pragma once

#include <articulus/spatial/transform.hpp>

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
    };

} // namespace articulus
