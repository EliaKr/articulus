#pragma once

#include <articulus/spatial/force.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Classifies a rotation axis that lies exactly along a coordinate axis.
     *
     * A one-DoF rotation about @f$\pm x,\pm y,\pm z@f$ has a rotation matrix with structural zeros;
     * recording that once when the joint is built lets every backend skip the general axis-angle
     * formula and most of the @f$3\times3@f$ product in the kinematics hot path. Any other axis is
     * `Generic`.
     */
    // clang-format on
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

    // clang-format off
    /**
     * @brief Featherstone spatial motion transform from parent coordinates to child coordinates.
     *
     * `E` maps parent-frame vectors to child-frame vectors and `r` is the child
     * origin expressed in the parent frame. The dual force operation maps a
     * child wrench back to the parent. This is distinct from a point-only
     * `SE3` transform because motion and force translation terms differ.
     *
     * @math With @f$E={}^{C}R_P@f$ and @f$r={}^{P}r_C@f$ the transform is the @f$6\times6@f$ matrix
     * @f[
     *   {}^{C}X_P=\begin{bmatrix}E&0\\-E\,[r]_\times&E\end{bmatrix},
     *   \qquad
     *   {}^{C}V={}^{C}X_P\,{}^{P}V:\ \
     *   \omega_C=E\omega_P,\ \ v_C=E(v_P-r\times\omega_P).
     * @f]
     * Forces use the transpose (power invariance,
     * @f$({}^{P}F)^{\mathsf T}\,{}^{P}V=({}^{C}F)^{\mathsf T}\,{}^{C}V@f$):
     * @f[
     *   {}^{P}F=({}^{C}X_P)^{\mathsf T}\,{}^{C}F:\ \
     *   f_P=E^{\mathsf T}f_C,\ \ n_P=E^{\mathsf T}n_C+r\times f_P .
     * @f]
     * Composition of transforms in the dynamics is @f${}^{i}X_{p(i)}=X^{J}(q_i)\,{}^{i'}X^{\mathrm{tree}}_{p(i)}@f$
     * (joint factor on the left).
     * @impl Only `E` and `r` are stored (12 scalars); the @f$6\times6@f$ matrix is never formed.
     * Each action is two @f$3\times3@f$ matrix-vector products and one cross product.
     * @hint Never infer the direction from a variable name: `X.apply_motion(v)` maps
     * *parent* motion into the *child* frame; `apply_motion_to_parent` is its inverse.
     */
    // clang-format on
    template <class T> struct SpatialTransform
    {
        Mat3<T> E = Mat3<T>::identity();
        Vec3<T> r { };

        // clang-format off
        /** @brief The identity transform (@f$E=\mathbf 1@f$, @f$r=0@f$). */
        // clang-format on
        ARTICULUS_HD static SpatialTransform identity() { return { }; }

        // clang-format off
        /**
         * @brief Build the motion transform from a child-to-parent pose @f${}^{P}T_C@f$.
         *
         * @math @f$E={}^{P}R_C^{\mathsf T}={}^{C}R_P@f$, @f$r={}^{P}t_C@f$.
         */
        // clang-format on
        ARTICULUS_HD static SpatialTransform from_pose(const SE3<T>& child_to_parent)
        {
            return { child_to_parent.rotation.matrix().transpose(), child_to_parent.translation };
        }

        // clang-format off
        /**
         * @brief Compose a fixed placement with a joint pose: the joint's `Xup`.
         *
         * @math Result @f$X=X^{J}\,X^{\mathrm{tree}}@f$: @f$E=R_J^{\mathsf T}E^{\mathrm{tree}}@f$,
         * @f$r=r^{\mathrm{tree}}+(E^{\mathrm{tree}})^{\mathsf T}t_J@f$. Avoids building an intermediate
         * `SE3` only to transpose its rotation again.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE static SpatialTransform compose_joint(
            const SpatialTransform& Xtree, const SE3<T>& motion)
        {
            return { motion.rotation.matrix().transpose() * Xtree.E,
                Xtree.r + Xtree.E.transpose() * motion.translation };
        }

        // clang-format off
        /**
         * @brief `compose_joint(Xtree, SE3{R, 0})` for a rotation about a principal axis, without building @f$R@f$.
         *
         * @tparam Kind The principal axis (`X`, `Y`, or `Z`).
         * @param Xtree Fixed placement.
         * @param sine @f$\sin q@f$ times the axis sign (@f$\pm1@f$).
         * @param cosine @f$\cos q@f$.
         *
         * Uses the structural zeros of @f$R@f$: 12 products instead of 27, no general axis-angle
         * formula, and an exactly unit diagonal entry. `T` may be a scalar or a SIMD pack.
         */
        // clang-format on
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

        // clang-format off
        /**
         * @brief Compose two motion transforms: the result applies `inner` first, then `outer`.
         *
         * @math @f$E=E_oE_i@f$, @f$r=r_i+E_i^{\mathsf T}r_o@f$ (used to build world transforms
         * @f${}^{i}X_W={}^{i}X_{p(i)}\,{}^{p(i)}X_W@f$).
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE static SpatialTransform compose(
            const SpatialTransform& outer, const SpatialTransform& inner)
        {
            return { outer.E * inner.E, inner.r + inner.E.transpose() * outer.r };
        }

        // clang-format off
        /** @brief Convert back to the child-to-parent pose @f${}^{P}T_C=(E^{\mathsf T},r)@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3<T> to_pose() const
        {
            return { SO3<T>(E.transpose()), r };
        }

        // clang-format off
        /**
         * @brief Map a parent-frame motion to the child frame, @f${}^{C}V={}^{C}X_P\,{}^{P}V@f$.
         *
         * @math @f$\omega_C=E\omega_P@f$, @f$v_C=E(v_P-r\times\omega_P)@f$ (moves the reference point to the child origin).
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> apply_motion(
            const SpatialMotion<T>& parent_motion) const
        {
            return {
                E * parent_motion.angular,
                E * (parent_motion.linear - r.cross(parent_motion.angular)),
            };
        }

        // clang-format off
        /**
         * @brief Inverse of `apply_motion`: a child-frame motion expressed in the parent frame.
         *
         * @math @f$\omega_P=E^{\mathsf T}\omega_C@f$, @f$v_P=E^{\mathsf T}v_C+r\times\omega_P@f$.
         * Used to map body quantities to world axes at the world origin (the world Plücker representation).
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> apply_motion_to_parent(
            const SpatialMotion<T>& child_motion) const
        {
            const Mat3<T> Et = E.transpose();
            const Vec3<T> angular = Et * child_motion.angular;
            return { angular, Et * child_motion.linear + r.cross(angular) };
        }

        // clang-format off
        /**
         * @brief Map a child-frame wrench to the parent frame, @f${}^{P}F=({}^{C}X_P)^{\mathsf T}\,{}^{C}F@f$.
         *
         * @math @f$f_P=E^{\mathsf T}f_C@f$, @f$n_P=E^{\mathsf T}n_C+r\times f_P@f$. Power-preserving: the joint
         * power computed from the child wrench equals the one computed from the transformed wrench.
         */
        // clang-format on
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
