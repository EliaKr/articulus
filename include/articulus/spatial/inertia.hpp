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

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(
            const SpatialMotion<T>& acceleration) const
        {
            const Mat3<T> C = Mat3<T>::skew(center);
            const Mat3<T> inertia_origin = inertia_com - (C * C) * mass;
            return {
                inertia_origin * acceleration.angular + (center.cross(acceleration.linear) * mass),
                (acceleration.linear - center.cross(acceleration.angular)) * mass,
            };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> momentum(
            const SpatialMotion<T>& velocity) const
        {
            const Mat3<T> C = Mat3<T>::skew(center);
            const Mat3<T> inertia_origin = inertia_com - (C * C) * mass;
            return {
                inertia_origin * velocity.angular + (center.cross(velocity.linear) * mass),
                (velocity.linear - center.cross(velocity.angular)) * mass,
            };
        }
    };

} // namespace articulus
