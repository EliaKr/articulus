#pragma once

#include <articulus/spatial/force.hpp>

namespace articulus
{

    // A one-DoF rotation whose axis lies exactly along a coordinate axis (or its
    // negation) has a rotation matrix with structural zeros. Recording that once,
    // when the joint is built, lets every backend skip the general axis-angle
    // formula and most of the 3x3 product in the kinematics hot path. Anything
    // that is not exactly axis-aligned stays on the general path.
    enum class AxisKind : unsigned char
    {
        Generic,
        X,
        Y,
        Z
    };

    template <class T> ARTICULUS_HD inline AxisKind classify_axis(const Vec3<T>& axis)
    {
        const auto unit = [](T value) { return value == T(1) || value == T(-1); };
        if (axis.y == T(0) && axis.z == T(0) && unit(axis.x)) {
            return AxisKind::X;
        }
        if (axis.x == T(0) && axis.z == T(0) && unit(axis.y)) {
            return AxisKind::Y;
        }
        if (axis.x == T(0) && axis.y == T(0) && unit(axis.z)) {
            return AxisKind::Z;
        }
        return AxisKind::Generic;
    }

    /**
     * @brief Featherstone spatial motion transform from parent coordinates to child coordinates.
     *
     * `E` maps parent-frame vectors to child-frame vectors and `r` is the child
     * origin expressed in the parent frame. The dual force operation maps a
     * child wrench back to the parent. This is distinct from a point-only
     * `SE3` transform because motion and force translation terms differ.
     */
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

        // Xtree composed with a pure rotation about a coordinate axis, without
        // building the rotation matrix. `sine` is sin(q) times the axis sign
        // (+1 or -1) and `cosine` is cos(q). This equals
        // compose(Xtree, SE3{R, 0}) for the axis-angle rotation R, but uses the
        // structural zeros of R: 12 products instead of 27, no general
        // axis-angle formula, and an exactly unit diagonal entry. T may be a
        // scalar or a SIMD pack.
        template <AxisKind Kind>
        ARTICULUS_HD ARTICULUS_FORCEINLINE static SpatialTransform compose_axis_rotation(
            const SpatialTransform& Xtree, T sine, T cosine)
        {
            static_assert(Kind != AxisKind::Generic, "a principal axis is required");
            const Mat3<T>& E = Xtree.E;
            if constexpr (Kind == AxisKind::X) {
                return { Mat3<T> { E(0, 0), E(0, 1), E(0, 2), cosine * E(1, 0) + sine * E(2, 0),
                             cosine * E(1, 1) + sine * E(2, 1), cosine * E(1, 2) + sine * E(2, 2),
                             cosine * E(2, 0) - sine * E(1, 0), cosine * E(2, 1) - sine * E(1, 1),
                             cosine * E(2, 2) - sine * E(1, 2) },
                    Xtree.r };
            } else if constexpr (Kind == AxisKind::Y) {
                return { Mat3<T> { cosine * E(0, 0) - sine * E(2, 0),
                             cosine * E(0, 1) - sine * E(2, 1), cosine * E(0, 2) - sine * E(2, 2),
                             E(1, 0), E(1, 1), E(1, 2), sine * E(0, 0) + cosine * E(2, 0),
                             sine * E(0, 1) + cosine * E(2, 1), sine * E(0, 2) + cosine * E(2, 2) },
                    Xtree.r };
            } else {
                return { Mat3<T> { cosine * E(0, 0) + sine * E(1, 0),
                             cosine * E(0, 1) + sine * E(1, 1), cosine * E(0, 2) + sine * E(1, 2),
                             cosine * E(1, 0) - sine * E(0, 0), cosine * E(1, 1) - sine * E(0, 1),
                             cosine * E(1, 2) - sine * E(0, 2), E(2, 0), E(2, 1), E(2, 2) },
                    Xtree.r };
            }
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

        // Inverse of apply_motion(): child-frame motion expressed in the parent frame.
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> apply_motion_to_parent(
            const SpatialMotion<T>& child_motion) const
        {
            const Mat3<T> Et = E.transpose();
            const Vec3<T> angular = Et * child_motion.angular;
            return { angular, Et * child_motion.linear + r.cross(angular) };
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
