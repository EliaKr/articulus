#pragma once

#include <articulus/spatial/force.hpp>

namespace articulus
{

    // X maps a spatial motion expressed in a parent body frame into the child
    // body frame. E maps parent-frame vectors to child-frame vectors, while r
    // is the child origin expressed in the parent frame.
    template <class T> struct SpatialTransform
    {
        Mat3<T> E = Mat3<T>::identity();
        Vec3<T> r { };

        ARTICULUS_HD static SpatialTransform identity() { return { }; }

        ARTICULUS_HD static SpatialTransform from_pose(const SE3<T>& child_to_parent)
        {
            return { child_to_parent.rotation.matrix().transpose(), child_to_parent.translation };
        }

        // Compose a fixed parent-to-child transform with a joint motion pose.
        // This is the Xup form of Xtree * motion and avoids constructing an
        // intermediate SE3 only to transpose its rotation again.
        ARTICULUS_HD ARTICULUS_FORCEINLINE static SpatialTransform compose(
            const SpatialTransform& Xtree, const SE3<T>& motion)
        {
            return { motion.rotation.matrix().transpose() * Xtree.E,
                Xtree.r + Xtree.E.transpose() * motion.translation };
        }

        // Compose two spatial motion transforms. The result maps motion
        // vectors from the outer transform's source frame to its target
        // frame through the inner transform.
        ARTICULUS_HD ARTICULUS_FORCEINLINE static SpatialTransform compose(
            const SpatialTransform& outer, const SpatialTransform& inner)
        {
            return { outer.E * inner.E, inner.r + inner.E.transpose() * outer.r };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3<T> to_pose() const
        {
            return { SO3<T>(E.transpose()), r };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> apply_motion(
            const SpatialMotion<T>& parent_motion) const
        {
            return {
                E * parent_motion.angular,
                E * (parent_motion.linear - r.cross(parent_motion.angular)),
            };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> apply_force_to_parent(
            const SpatialForce<T>& child_force) const
        {
            const Mat3<T> Et = E.transpose();
            const Vec3<T> parent_force = Et * child_force.force;
            return {
                Et * child_force.torque + r.cross(parent_force),
                parent_force,
            };
        }
    };

} // namespace articulus
