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

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& a) const
        {
            const Mat3<T> C = Mat3<T>::skew(center);
            const Mat3<T> inertia_origin = inertia_com - (C * C) * mass;
            return {
                inertia_origin * a.angular + (center.cross(a.linear) * mass),
                (a.linear - center.cross(a.angular)) * mass,
            };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> momentum(const SpatialMotion<T>& v) const
        {
            const Mat3<T> C = Mat3<T>::skew(center);
            const Mat3<T> inertia_origin = inertia_com - (C * C) * mass;
            return {
                inertia_origin * v.angular + (center.cross(v.linear) * mass),
                (v.linear - center.cross(v.angular)) * mass,
            };
        }
    };

} // namespace articulus
