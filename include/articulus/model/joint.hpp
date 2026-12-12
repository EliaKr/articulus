#pragma once

#include <articulus/manifold/quaternion.hpp>
#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/math/mat3.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/transform.hpp>

#include <type_traits>
#include <utility>
#include <variant>

namespace articulus
{

    namespace detail
    {

        // Xtree composed with a one-DoF rotation about `axis`. Axes that lie
        // exactly along X, Y, or Z (recorded in `kind` when the joint is built)
        // take the specialised path; every other axis uses the general one.
        template <class T>
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> compose_axis_rotation_joint(
            const Vec3<T>& axis, AxisKind kind, const SpatialTransform<T>& Xtree, const T* q)
        {
            if (kind == AxisKind::Generic) {
                return SpatialTransform<T>::compose_joint(
                    Xtree, SE3<T> { SO3<T>::from_unit_axis_angle(axis, q[0]), Vec3<T> { } });
            }
            T s;
            T c;
            math::sincos(q[0], s, c);
            switch (kind) {
            case AxisKind::X:
                return SpatialTransform<T>::template compose_axis_rotation<AxisKind::X>(
                    Xtree, axis.x * s, c);
            case AxisKind::Y:
                return SpatialTransform<T>::template compose_axis_rotation<AxisKind::Y>(
                    Xtree, axis.y * s, c);
            default:
                return SpatialTransform<T>::template compose_axis_rotation<AxisKind::Z>(
                    Xtree, axis.z * s, c);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief A zero-DoF joint that contributes an identity motion.
     *
     * @details
     * **Joint interface** (shared by every joint type below): `nq()`/`nv()` the configuration and
     * tangent dimensions; `pose(q)` the joint pose @f$g(q)@f$; `motion(v)` the spatial velocity
     * @f$Sv@f$; `motion_subspace(k)` the constant column @f$S_k@f$ (angular-first, expressed in
     * the *body frame*); `integrate`, `difference`, `neutral_configuration` the manifold
     * operations; and `cast<U>()`. The motion subspace never depends on @f$q@f$ (right
     * trivialization), which is what makes the analytical derivatives closed-form.
     *
     * @math @f$g(q)=\mathbf 1@f$, @f$S=\emptyset@f$. The body is rigidly attached to its parent (its
     * placement is still applied, so a fixed joint carries a transform but no coordinates).
     */
    // clang-format on
    template <class T> struct FixedJoint
    {
        ARTICULUS_HD int nq() const { return 0; }
        ARTICULUS_HD int nv() const { return 0; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P*) const
        {
            return SE3<P>::identity();
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T*) const { return { }; }
        ARTICULUS_HD SpatialMotion<T> motion_subspace(int) const { return { }; }
        ARTICULUS_HD void integrate(const T*, const T*, T, T*) const { }
        ARTICULUS_HD void difference(const T*, const T*, T*) const { }
        ARTICULUS_HD void neutral_configuration(T*) const { }

        template <class U> FixedJoint<U> cast() const { return { }; }
    };

    // clang-format off
    /**
     * @brief One-DoF rotation about a fixed, normalized axis.
     *
     * The configuration is an unwrapped scalar angle and the tangent is one
     * angular rate. `HingeJoint` is an alias. Optional limits are model
     * metadata and are not enforced by joint operations.
     *
     * @math For a unit axis @f$\hat a@f$ (body frame):
     * @f$g(q)=(\mathrm{Exp}(q\hat a),0)@f$, @f$S=(\hat a,\,0)@f$. Integration adds
     * (@f$q+v\,dt@f$) without wrapping.
     * @impl Axis-aligned axes (@f$\pm x,\pm y,\pm z@f$) are detected once at construction and compose
     * with the fixed placement without building a rotation matrix (12 products instead of 27); the
     * motion subspace is classified angular-only so dot products use three terms.
     */
    // clang-format on
    template <class T> struct RevoluteJoint
    {
        Vec3<T> axis { T(1), T(0), T(0) };
        // Set from `axis` when the joint is constructed; keep them consistent
        // if a joint is built by hand.
        AxisKind axis_kind { AxisKind::X };

        RevoluteJoint() = default;
        ARTICULUS_HD explicit RevoluteJoint(const Vec3<T>& axis_) :
            axis(axis_.normalized()), axis_kind(classify_axis(axis))
        { }

        // Xtree composed with this joint's rotation (the body's Xup).
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> compose(
            const SpatialTransform<T>& Xtree, const T* q) const
        {
            return detail::compose_axis_rotation_joint(axis, axis_kind, Xtree, q);
        }

        ARTICULUS_HD int nq() const { return 1; }
        ARTICULUS_HD int nv() const { return 1; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            return { SO3<P>::from_unit_axis_angle(
                         Vec3<P> { P(axis.x), P(axis.y), P(axis.z) }, q[0]),
                Vec3<P> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { axis * v[0], Vec3<T> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { axis, Vec3<T> { } } : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = q[0] + v[0] * dt;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = q_to[0] - q_from[0];
        }

        ARTICULUS_HD void neutral_configuration(T* q) const { q[0] = T(0); }

        template <class U> RevoluteJoint<U> cast() const
        {
            return RevoluteJoint<U> { Vec3<U> {
                static_cast<U>(axis.x), static_cast<U>(axis.y), static_cast<U>(axis.z) } };
        }
    };

    // clang-format off
    /**
     * @brief One-DoF rotation whose stored angle is the principal SO(2) angle.
     *
     * Integration and difference wrap the scalar through the SO(2) group, so
     * the representation stays in the principal interval instead of
     * accumulating turns.
     *
     * @math Same pose and subspace as a revolute joint, but
     * @f$q_+=\mathrm{atan2}\bigl(\sin(q+v\,dt),\cos(q+v\,dt)\bigr)\in(-\pi,\pi]@f$ and
     * @f$\mathrm{difference}(q_1,q_2)=\mathrm{wrap}(q_2-q_1)@f$.
     * @hint Use for wheels and unlimited joints; a limited joint should be a `RevoluteJoint`.
     */
    // clang-format on
    template <class T> struct ContinuousRotationJoint
    {
        Vec3<T> axis { T(1), T(0), T(0) };
        AxisKind axis_kind { AxisKind::X };

        ContinuousRotationJoint() = default;
        ARTICULUS_HD explicit ContinuousRotationJoint(const Vec3<T>& axis_) :
            axis(axis_.normalized()), axis_kind(classify_axis(axis))
        { }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> compose(
            const SpatialTransform<T>& Xtree, const T* q) const
        {
            return detail::compose_axis_rotation_joint(axis, axis_kind, Xtree, q);
        }

        // The scalar configuration is a principal SO(2) angle. Integration
        // and difference wrap it through the SO(2) group operation.
        ARTICULUS_HD int nq() const { return 1; }
        ARTICULUS_HD int nv() const { return 1; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            return { SO3<P>::from_unit_axis_angle(
                         Vec3<P> { P(axis.x), P(axis.y), P(axis.z) }, q[0]),
                Vec3<P> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { axis * v[0], Vec3<T> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { axis, Vec3<T> { } } : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = SO2<T>(q[0] + v[0] * dt).log();
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = (SO2<T>(q_from[0]).inverse() * SO2<T>(q_to[0])).log();
        }

        ARTICULUS_HD void neutral_configuration(T* q) const { q[0] = T(0); }

        template <class U> ContinuousRotationJoint<U> cast() const
        {
            return ContinuousRotationJoint<U> { Vec3<U> {
                static_cast<U>(axis.x), static_cast<U>(axis.y), static_cast<U>(axis.z) } };
        }
    };

    template <class T> using HingeJoint = RevoluteJoint<T>;

    // clang-format off
    /**
     * @brief One-DoF translation along a fixed, normalized axis.
     *
     * @math @f$g(q)=(\mathbf 1,\,q\hat a)@f$, @f$S=(0,\,\hat a)@f$; the translation is expressed in the
     * zero frame, so it is rotated by the fixed placement in the motion transform
     * @f$r={}^{p}r^{\mathrm{tree}}+E^{\mathrm{tree}\,\mathsf T}(q\hat a)@f$.
     */
    // clang-format on
    template <class T> struct PrismaticJoint
    {
        Vec3<T> axis { T(1), T(0), T(0) };

        PrismaticJoint() = default;
        ARTICULUS_HD explicit PrismaticJoint(const Vec3<T>& axis_) : axis(axis_.normalized()) { }

        ARTICULUS_HD int nq() const { return 1; }
        ARTICULUS_HD int nv() const { return 1; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            return { SO3<P>::identity(), Vec3<P> { P(axis.x), P(axis.y), P(axis.z) } * q[0] };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { Vec3<T> { }, axis * v[0] };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { Vec3<T> { }, axis } : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = q[0] + v[0] * dt;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = q_to[0] - q_from[0];
        }

        ARTICULUS_HD void neutral_configuration(T* q) const { q[0] = T(0); }

        template <class U> PrismaticJoint<U> cast() const
        {
            return PrismaticJoint<U> { Vec3<U> {
                static_cast<U>(axis.x), static_cast<U>(axis.y), static_cast<U>(axis.z) } };
        }
    };

    template <class T> using TranslationalJoint = PrismaticJoint<T>;

    // clang-format off
    /**
     * @brief Three independent translations along the joint frame axes.
     *
     * Configuration and tangent layouts are both `(x, y, z)`.
     *
     * @math @f$g(q)=(\mathbf 1,\,q)@f$, @f$S=\begin{bmatrix}0\\ \mathbf 1_3\end{bmatrix}@f$.
     */
    // clang-format on
    template <class T> struct Translation3Joint
    {
        ARTICULUS_HD int nq() const { return 3; }
        ARTICULUS_HD int nv() const { return 3; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            return { SO3<P>::identity(), { q[0], q[1], q[2] } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { Vec3<T> { }, { v[0], v[1], v[2] } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column >= 0 && column < 3 ? SpatialMotion<T> { Vec3<T> { }, unit_vector(column) }
                                             : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = q[0] + v[0] * dt;
            q_next[1] = q[1] + v[1] * dt;
            q_next[2] = q[2] + v[2] * dt;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = q_to[0] - q_from[0];
            tangent[1] = q_to[1] - q_from[1];
            tangent[2] = q_to[2] - q_from[2];
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            q[0] = T(0);
            q[1] = T(0);
            q[2] = T(0);
        }

        template <class U> Translation3Joint<U> cast() const { return { }; }

    private:
        ARTICULUS_HD static Vec3<T> unit_vector(int index)
        {
            return index == 0 ? Vec3<T> { T(1), T(0), T(0) }
                : index == 1  ? Vec3<T> { T(0), T(1), T(0) }
                              : Vec3<T> { T(0), T(0), T(1) };
        }
    };

    template <class T> using R3Joint = Translation3Joint<T>;

    // clang-format off
    /**
     * @brief One-DoF rotation and translation coupled by a screw pitch.
     *
     * A value of @f$pitch@f$ produces translation
     * @f$axis\,(pitch\,q)@f$ and tangent linear component
     * @f$axis\,(pitch\,v)@f$.
     *
     * @math @f$g(q)=(\mathrm{Exp}(q\hat a),\,h\,q\,\hat a)@f$, @f$S=(\hat a,\,h\hat a)@f$ with pitch
     * @f$h@f$ (translation per radian). The only built-in joint whose subspace column is
     * neither purely angular nor purely linear.
     */
    // clang-format on
    template <class T> struct ScrewJoint
    {
        Vec3<T> axis { T(1), T(0), T(0) };
        T pitch { };

        ScrewJoint() = default;
        ARTICULUS_HD ScrewJoint(const Vec3<T>& axis_, T pitch_) :
            axis(axis_.normalized()), pitch(pitch_)
        { }

        ARTICULUS_HD int nq() const { return 1; }
        ARTICULUS_HD int nv() const { return 1; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            const Vec3<P> promoted_axis { P(axis.x), P(axis.y), P(axis.z) };
            return { SO3<P>::from_unit_axis_angle(promoted_axis, q[0]),
                promoted_axis * (P(pitch) * q[0]) };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { axis * v[0], axis * (pitch * v[0]) };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { axis, axis * pitch } : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = q[0] + v[0] * dt;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = q_to[0] - q_from[0];
        }

        ARTICULUS_HD void neutral_configuration(T* q) const { q[0] = T(0); }

        template <class U> ScrewJoint<U> cast() const
        {
            return ScrewJoint<U> { Vec3<U> { static_cast<U>(axis.x), static_cast<U>(axis.y),
                                       static_cast<U>(axis.z) },
                static_cast<U>(pitch) };
        }
    };

    // clang-format off
    /**
     * @brief Two-DoF rotation and translation about a common axis.
     *
     * The flat layout is `(rotation, translation)` for configuration and
     * tangent coordinates.
     *
     * @math @f$g(q)=(\mathrm{Exp}(q_1\hat a),\,q_2\hat a)@f$, @f$S=\bigl[(\hat a,0),\,(0,\hat a)\bigr]@f$
     * (independent columns; the two motions commute because they share an axis).
     */
    // clang-format on
    template <class T> struct CylindricalJoint
    {
        Vec3<T> axis { T(1), T(0), T(0) };

        CylindricalJoint() = default;
        ARTICULUS_HD explicit CylindricalJoint(const Vec3<T>& axis_) : axis(axis_.normalized()) { }

        // Configuration and tangent layout: (rotation, translation).
        ARTICULUS_HD int nq() const { return 2; }
        ARTICULUS_HD int nv() const { return 2; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            const Vec3<P> promoted_axis { P(axis.x), P(axis.y), P(axis.z) };
            return { SO3<P>::from_unit_axis_angle(promoted_axis, q[0]), promoted_axis * q[1] };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { axis * v[0], axis * v[1] };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { axis, Vec3<T> { } }
                : column == 1  ? SpatialMotion<T> { Vec3<T> { }, axis }
                               : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = q[0] + v[0] * dt;
            q_next[1] = q[1] + v[1] * dt;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = q_to[0] - q_from[0];
            tangent[1] = q_to[1] - q_from[1];
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            q[0] = T(0);
            q[1] = T(0);
        }

        template <class U> CylindricalJoint<U> cast() const
        {
            return CylindricalJoint<U> { Vec3<U> {
                static_cast<U>(axis.x), static_cast<U>(axis.y), static_cast<U>(axis.z) } };
        }
    };

    // clang-format off
    /**
     * @brief Principal-angle SO(2) joint about the local z axis.
     *
     * @math @f$g(\theta)=(R_z(\theta),0)@f$, @f$S=(e_z,0)@f$; integration wraps to the principal interval.
     */
    // clang-format on
    template <class T> struct SO2Joint
    {
        ARTICULUS_HD int nq() const { return 1; }
        ARTICULUS_HD int nv() const { return 1; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            return { SO3<P>(Mat3<P>::rotation_z(q[0])), Vec3<P> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { Vec3<T> { T(0), T(0), v[0] }, Vec3<T> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0 ? SpatialMotion<T> { Vec3<T> { T(0), T(0), T(1) }, Vec3<T> { } }
                               : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            q_next[0] = SO2<T>(q[0] + v[0] * dt).log();
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            tangent[0] = (SO2<T>(q_from[0]).inverse() * SO2<T>(q_to[0])).log();
        }

        ARTICULUS_HD void neutral_configuration(T* q) const { q[0] = T(0); }

        template <class U> SO2Joint<U> cast() const { return { }; }
    };

    // clang-format off
    /**
     * @brief Three-dimensional rotational joint stored as a unit quaternion.
     *
     * The configuration layout is @f$(w,x,y,z)@f$ and the tangent layout is
     * @f$(angular_x,angular_y,angular_z)@f$. `SphericalJoint` is an alias.
     *
     * @math @f$g(q)=(R(q),0)@f$ with @f$R(q)@f$ the rotation matrix of the unit quaternion,
     * @f$S=\begin{bmatrix}\mathbf 1_3\\0\end{bmatrix}@f$ (right trivialization: the tangent is a
     * *body-frame* angular velocity). Integration is @f$q\,\mathrm{Exp}_q(\omega\,dt)@f$ and the
     * difference is the quaternion logarithm of @f$q_1^{-1}q_2@f$.
     * @hint The angular velocity is expressed in the body frame, unlike a world-frame
     * angular velocity used by many simulators; convert with @f$R@f$ when interfacing.
     */
    // clang-format on
    template <class T> struct SO3Joint
    {
        ARTICULUS_HD int nq() const { return 4; }
        ARTICULUS_HD int nv() const { return 3; }

        // Not templated on the value type like the other joints' pose(): quaternion
        // normalization branches on a condition (near-zero norm) that is a per-lane Mask, not a
        // bool, for the SIMD backend, so it cannot share this scalar ternary; see
        // simd::detail::packed_quaternion_normalized (simd/manifold.hpp), which selects per-lane
        // instead of branching.
        ARTICULUS_HD SE3<T> pose(const T* q) const
        {
            return { SO3<T>(Quaternion<T> { q[0], q[1], q[2], q[3] }), Vec3<T> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { { v[0], v[1], v[2] }, Vec3<T> { } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column >= 0 && column < 3 ? SpatialMotion<T> { unit_vector(column), Vec3<T> { } }
                                             : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            const Quaternion<T> current = Quaternion<T> { q[0], q[1], q[2], q[3] }.normalized();
            const Quaternion<T> next
                = current * Quaternion<T>::exp(Vec3<T> { v[0], v[1], v[2] } * dt);
            q_next[0] = next.w;
            q_next[1] = next.x;
            q_next[2] = next.y;
            q_next[3] = next.z;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            const Quaternion<T> from_rotation { q_from[0], q_from[1], q_from[2], q_from[3] };
            const Quaternion<T> to_rotation { q_to[0], q_to[1], q_to[2], q_to[3] };
            const Vec3<T> value = (from_rotation.conjugate() * to_rotation).log();
            tangent[0] = value.x;
            tangent[1] = value.y;
            tangent[2] = value.z;
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            q[0] = T(1);
            q[1] = T(0);
            q[2] = T(0);
            q[3] = T(0);
        }

        template <class U> SO3Joint<U> cast() const { return { }; }

    private:
        ARTICULUS_HD static Vec3<T> unit_vector(int index)
        {
            return index == 0 ? Vec3<T> { T(1), T(0), T(0) }
                : index == 1  ? Vec3<T> { T(0), T(1), T(0) }
                              : Vec3<T> { T(0), T(0), T(1) };
        }
    };

    template <class T> using SphericalJoint = SO3Joint<T>;

    // clang-format off
    /**
     * @brief Planar SE(2) joint with a configurable plane basis.
     *
     * The default plane is XY. The configuration layout is
     * @f$(angle,translation_x,translation_y)@f$ and the tangent layout is
     * @f$(angular_z,linear_x,linear_y)@f$ in the joint basis.
     *
     * @math @f$g(\theta,x,y)=(R_z(\theta),(x,y,0))@f$ in the plane basis; the exponential is
     * @f$\mathrm{Exp}(\omega,\rho)=(R(\omega),\,J(\omega)\rho)@f$ with
     * @f$J(\theta)=\tfrac{\sin\theta}{\theta}\mathbf 1+\tfrac{1-\cos\theta}{\theta}K_2@f$,
     * @f$K_2=\bigl[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\bigr]@f$. Right trivialization:
     * body-frame linear velocity.
     */
    // clang-format on
    template <class T> struct SE2Joint
    {
        // Configuration layout: (angle, translation_x, translation_y).
        // Tangent layout: (angular_z, linear_x, linear_y).
        Mat3<T> basis = Mat3<T>::identity();

        SE2Joint() = default;
        ARTICULUS_HD explicit SE2Joint(const Vec3<T>& normal) : basis(make_basis(normal)) { }

        ARTICULUS_HD int nq() const { return 3; }
        ARTICULUS_HD int nv() const { return 3; }

        template <class P = T> ARTICULUS_HD SE3<P> pose(const P* q) const
        {
            const Mat3<P> promoted_basis { P(basis.v[0]), P(basis.v[1]), P(basis.v[2]),
                P(basis.v[3]), P(basis.v[4]), P(basis.v[5]), P(basis.v[6]), P(basis.v[7]),
                P(basis.v[8]) };
            const Mat3<P> canonical_rotation = Mat3<P>::rotation_z(q[0]);
            return { SO3<P>(promoted_basis * canonical_rotation * promoted_basis.transpose()),
                promoted_basis * Vec3<P> { q[1], q[2], P(0) } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { basis * Vec3<T> { T(0), T(0), v[0] }, basis * Vec3<T> { v[1], v[2], T(0) } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column == 0
                ? SpatialMotion<T> { basis * Vec3<T> { T(0), T(0), T(1) }, Vec3<T> { } }
                : column == 1
                ? SpatialMotion<T> { Vec3<T> { }, basis * Vec3<T> { T(1), T(0), T(0) } }
                : column == 2
                ? SpatialMotion<T> { Vec3<T> { }, basis * Vec3<T> { T(0), T(1), T(0) } }
                : SpatialMotion<T> { };
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            const SE2<T> current { SO2<T>(q[0]), { q[1], q[2] } };
            const Twist3<T> increment { v[0] * dt, { v[1] * dt, v[2] * dt } };
            const SE2<T> next = current * SE2<T>::exp(increment);
            q_next[0] = next.rotation.log();
            q_next[1] = next.translation.x;
            q_next[2] = next.translation.y;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            const SE2<T> from { SO2<T>(q_from[0]), { q_from[1], q_from[2] } };
            const SE2<T> to { SO2<T>(q_to[0]), { q_to[1], q_to[2] } };
            const Twist3<T> value = (from.inverse() * to).log();
            tangent[0] = value.angular;
            tangent[1] = value.linear.x;
            tangent[2] = value.linear.y;
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            q[0] = T(0);
            q[1] = T(0);
            q[2] = T(0);
        }

        template <class U> SE2Joint<U> cast() const
        {
            SE2Joint<U> result;
            result.basis = { static_cast<U>(basis.v[0]), static_cast<U>(basis.v[1]),
                static_cast<U>(basis.v[2]), static_cast<U>(basis.v[3]), static_cast<U>(basis.v[4]),
                static_cast<U>(basis.v[5]), static_cast<U>(basis.v[6]), static_cast<U>(basis.v[7]),
                static_cast<U>(basis.v[8]) };
            return result;
        }

    private:
        ARTICULUS_HD static Mat3<T> make_basis(const Vec3<T>& normal)
        {
            const Vec3<T> z = normal.squared_norm() == T(0) ? Vec3<T> { T(0), T(0), T(1) }
                                                            : normal.normalized();
            const Vec3<T> reference = z.z < T(0.9) && z.z > T(-0.9) ? Vec3<T> { T(0), T(0), T(1) }
                                                                    : Vec3<T> { T(0), T(1), T(0) };
            const Vec3<T> x = reference.cross(z).normalized();
            const Vec3<T> y = z.cross(x);
            return { x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z };
        }
    };

    template <class T> using PlanarJoint = SE2Joint<T>;

    // clang-format off
    /**
     * @brief Free SE(3) joint with quaternion rotation and translation.
     *
     * The configuration layout is
     * @f$(quaternion[w,x,y,z],translation[3])@f$; the tangent layout is
     * @f$(angular[3],linear[3])@f$. `FreeJoint` is an alias.
     *
     * @math @f$g(q)=(R(q_{0..3}),\,t)@f$, @f$S=\mathbf 1_6@f$. Integration
     * @f$(R,p)\bigl(\mathrm{Exp}(\omega dt),\,J_l(\omega dt)\nu\,dt\bigr)@f$ with
     * @f$(\omega,\nu)@f$ the **body-frame** angular and linear velocity (right trivialization), and
     * the difference is @f$(\phi,\,J_l(\phi)^{-1}p)@f$ with @f$\phi=\log R@f$.
     * @hint A floating base is added with `Model::add_free_floating_base`. Its linear velocity is
     * the velocity of the body origin in body axes, *not* the world-frame velocity of the
     * origin: @f$\dot p={}^{W}R\,\nu@f$.
     */
    // clang-format on
    template <class T> struct SE3Joint
    {
        // Configuration layout: (quaternion(w, x, y, z), translation[3]).
        // Tangent layout: (angular[3], linear[3]).
        ARTICULUS_HD int nq() const { return 7; }
        ARTICULUS_HD int nv() const { return 6; }

        // Not templated on the value type; see SO3Joint::pose above.
        ARTICULUS_HD SE3<T> pose(const T* q) const
        {
            return { SO3<T>(Quaternion<T> { q[0], q[1], q[2], q[3] }), { q[4], q[5], q[6] } };
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return { { v[0], v[1], v[2] }, { v[3], v[4], v[5] } };
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return column >= 0 && column < 6
                ? (column < 3 ? SpatialMotion<T> { unit_vector(column), Vec3<T> { } }
                              : SpatialMotion<T> { Vec3<T> { }, unit_vector(column - 3) })
                : SpatialMotion<T> { };
        }

        // q_next = q * exp(v dt), computed as a quaternion product. The result
        // stays on the same sheet of the quaternion double cover as q, so it is
        // continuous in dt and matches SO3Joint::integrate and the SIMD backend;
        // converting a rotation matrix back to a quaternion would pick an
        // arbitrary sign (and cost more). The translation is q's translation
        // plus R(q) J(w) p, with J applied to p without forming a matrix. One
        // half-angle sine/cosine serves both the quaternion and the Jacobian.
        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            const Quaternion<T> current = Quaternion<T> { q[0], q[1], q[2], q[3] }.normalized();
            const Vec3<T> angular { v[0] * dt, v[1] * dt, v[2] * dt };
            const Vec3<T> linear { v[3] * dt, v[4] * dt, v[5] * dt };
            const auto k = SO3<T>::template exp_coefficients<true, true>(angular.squared_norm());
            const Vec3<T> first = angular.cross(linear);
            const Vec3<T> second = angular.cross(first);
            const Vec3<T> translation
                = current.unit_matrix() * (linear + first * k.b + second * k.c);
            const Quaternion<T> next = current
                * Quaternion<T> { k.half_cosine, angular.x * k.half_sine_over_theta,
                      angular.y * k.half_sine_over_theta, angular.z * k.half_sine_over_theta };
            q_next[0] = next.w;
            q_next[1] = next.x;
            q_next[2] = next.y;
            q_next[3] = next.z;
            q_next[4] = q[4] + translation.x;
            q_next[5] = q[5] + translation.y;
            q_next[6] = q[6] + translation.z;
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            const Twist6<T> value = (pose(q_from).inverse() * pose(q_to)).log();
            tangent[0] = value.angular.x;
            tangent[1] = value.angular.y;
            tangent[2] = value.angular.z;
            tangent[3] = value.linear.x;
            tangent[4] = value.linear.y;
            tangent[5] = value.linear.z;
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            q[0] = T(1);
            q[1] = T(0);
            q[2] = T(0);
            q[3] = T(0);
            q[4] = T(0);
            q[5] = T(0);
            q[6] = T(0);
        }

        template <class U> SE3Joint<U> cast() const { return { }; }

    private:
        ARTICULUS_HD static Vec3<T> unit_vector(int index)
        {
            return index == 0 ? Vec3<T> { T(1), T(0), T(0) }
                : index == 1  ? Vec3<T> { T(0), T(1), T(0) }
                : index == 2  ? Vec3<T> { T(0), T(0), T(1) }
                              : Vec3<T> { };
        }
    };

    template <class T> using FreeJoint = SE3Joint<T>;

    template <class T>
    using JointVariant = std::variant<FixedJoint<T>, RevoluteJoint<T>, ContinuousRotationJoint<T>,
        PrismaticJoint<T>, Translation3Joint<T>, ScrewJoint<T>, CylindricalJoint<T>, SO2Joint<T>,
        SO3Joint<T>, SE2Joint<T>, SE3Joint<T>>;

    namespace detail
    {

        template <class T> struct JointNqVisitor
        {
            template <class Joint> ARTICULUS_HD int operator()(const Joint& joint) const
            {
                return joint.nq();
            }
        };

        template <class T> struct JointNvVisitor
        {
            template <class Joint> ARTICULUS_HD int operator()(const Joint& joint) const
            {
                return joint.nv();
            }
        };

        template <class T> struct JointPoseVisitor
        {
            const T* q;

            template <class Joint> ARTICULUS_HD SE3<T> operator()(const Joint& joint) const
            {
                return joint.pose(q);
            }
        };

        template <class T> struct JointComposeVisitor
        {
            const SpatialTransform<T>* Xtree;
            const T* q;

            template <class Joint>
            ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> operator()(
                const Joint& joint) const
            {
                if constexpr (std::is_same_v<Joint, RevoluteJoint<T>>
                    || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
                    return joint.compose(*Xtree, q);
                } else {
                    return SpatialTransform<T>::compose_joint(*Xtree, joint.pose(q));
                }
            }
        };

        template <class T> struct JointMotionVisitor
        {
            const T* v;

            template <class Joint>
            ARTICULUS_HD SpatialMotion<T> operator()(const Joint& joint) const
            {
                return joint.motion(v);
            }
        };

        template <class T> struct JointSubspaceVisitor
        {
            int column;

            template <class Joint>
            ARTICULUS_HD SpatialMotion<T> operator()(const Joint& joint) const
            {
                return joint.motion_subspace(column);
            }
        };

        template <class T> struct JointIntegrateVisitor
        {
            const T* q;
            const T* v;
            T dt;
            T* q_next;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint.integrate(q, v, dt, q_next);
            }
        };

        // The tangent maps of q' = integrate(q, v, dt) = q Exp(v dt) on each joint's own group,
        // tangents and cotangents of q in its body tangent (the layout of v): with xi = v dt,
        // dq' = Ad_{Exp(xi)^-1} dq + J_r(xi) dt dv. Neither depends on q itself; on the
        // Euclidean and angle joints both maps are the identity in dq and dt in dv.
        template <class T, class Joint>
        ARTICULUS_HD void joint_integrate_jvp(
            const Joint& joint, const T* v, T dt, const T* dq, const T* dv, T* dq_next)
        {
            (void)joint;
            if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const Vec3<T> xi { v[0] * dt, v[1] * dt, v[2] * dt };
                const Vec3<T> value
                    = SO3<T>::compose_jvp(SO3<T>::exp(xi), Vec3<T> { dq[0], dq[1], dq[2] },
                        SO3<T>::exp_right_jacobian_action(
                            xi, Vec3<T> { dv[0] * dt, dv[1] * dt, dv[2] * dt }));
                dq_next[0] = value.x;
                dq_next[1] = value.y;
                dq_next[2] = value.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const Twist3<T> xi { v[0] * dt, { v[1] * dt, v[2] * dt } };
                const Twist3<T> value
                    = SE2<T>::compose_jvp(SE2<T>::exp(xi), Twist3<T> { dq[0], { dq[1], dq[2] } },
                        SE2<T>::exp_right_jacobian_action(
                            xi, Twist3<T> { dv[0] * dt, { dv[1] * dt, dv[2] * dt } }));
                dq_next[0] = value.angular;
                dq_next[1] = value.linear.x;
                dq_next[2] = value.linear.y;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const Twist6<T> xi { { v[0] * dt, v[1] * dt, v[2] * dt },
                    { v[3] * dt, v[4] * dt, v[5] * dt } };
                const Twist6<T> value = SE3<T>::compose_jvp(SE3<T>::exp(xi),
                    Twist6<T> { { dq[0], dq[1], dq[2] }, { dq[3], dq[4], dq[5] } },
                    SE3<T>::exp_right_jacobian_action(xi,
                        Twist6<T> { { dv[0] * dt, dv[1] * dt, dv[2] * dt },
                            { dv[3] * dt, dv[4] * dt, dv[5] * dt } }));
                dq_next[0] = value.angular.x;
                dq_next[1] = value.angular.y;
                dq_next[2] = value.angular.z;
                dq_next[3] = value.linear.x;
                dq_next[4] = value.linear.y;
                dq_next[5] = value.linear.z;
            } else {
                (void)v;
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    dq_next[coordinate] = dq[coordinate] + dv[coordinate] * dt;
                }
            }
        }

        // The transpose of joint_integrate_jvp: q_bar = Ad_{Exp(xi)^-1}^T q_next_bar and
        // v_bar = dt J_r(xi)^T q_next_bar.
        template <class T, class Joint>
        ARTICULUS_HD void joint_integrate_vjp(
            const Joint& joint, const T* v, T dt, const T* q_next_bar, T* q_bar, T* v_bar)
        {
            (void)joint;
            if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const Vec3<T> xi { v[0] * dt, v[1] * dt, v[2] * dt };
                const auto [previous, increment] = SO3<T>::compose_vjp(
                    SO3<T>::exp(xi), Vec3<T> { q_next_bar[0], q_next_bar[1], q_next_bar[2] });
                const Vec3<T> velocity
                    = SO3<T>::exp_right_jacobian_transpose_action(xi, increment) * dt;
                q_bar[0] = previous.x;
                q_bar[1] = previous.y;
                q_bar[2] = previous.z;
                v_bar[0] = velocity.x;
                v_bar[1] = velocity.y;
                v_bar[2] = velocity.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const Twist3<T> xi { v[0] * dt, { v[1] * dt, v[2] * dt } };
                const auto [previous, increment] = SE2<T>::compose_vjp(
                    SE2<T>::exp(xi), Twist3<T> { q_next_bar[0], { q_next_bar[1], q_next_bar[2] } });
                const Twist3<T> velocity
                    = SE2<T>::exp_right_jacobian_transpose_action(xi, increment);
                q_bar[0] = previous.angular;
                q_bar[1] = previous.linear.x;
                q_bar[2] = previous.linear.y;
                v_bar[0] = velocity.angular * dt;
                v_bar[1] = velocity.linear.x * dt;
                v_bar[2] = velocity.linear.y * dt;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const Twist6<T> xi { { v[0] * dt, v[1] * dt, v[2] * dt },
                    { v[3] * dt, v[4] * dt, v[5] * dt } };
                const auto [previous, increment] = SE3<T>::compose_vjp(SE3<T>::exp(xi),
                    Twist6<T> { { q_next_bar[0], q_next_bar[1], q_next_bar[2] },
                        { q_next_bar[3], q_next_bar[4], q_next_bar[5] } });
                const Twist6<T> velocity
                    = SE3<T>::exp_right_jacobian_transpose_action(xi, increment);
                q_bar[0] = previous.angular.x;
                q_bar[1] = previous.angular.y;
                q_bar[2] = previous.angular.z;
                q_bar[3] = previous.linear.x;
                q_bar[4] = previous.linear.y;
                q_bar[5] = previous.linear.z;
                v_bar[0] = velocity.angular.x * dt;
                v_bar[1] = velocity.angular.y * dt;
                v_bar[2] = velocity.angular.z * dt;
                v_bar[3] = velocity.linear.x * dt;
                v_bar[4] = velocity.linear.y * dt;
                v_bar[5] = velocity.linear.z * dt;
            } else {
                (void)v;
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    q_bar[coordinate] = q_next_bar[coordinate];
                    v_bar[coordinate] = q_next_bar[coordinate] * dt;
                }
            }
        }

        // The tangent map of v = difference(q_from, q_to) = Log(q_from^-1 q_to) on each joint's
        // own group, tangents of both configurations in their body tangents: with
        // E = q_from^-1 q_to, dv = J_r(v)^-1 (dq_to - Ad_{E^-1} dq_from), the two-element log's
        // JVP. On the Euclidean and angle joints, dv = dq_to - dq_from.
        template <class T, class Joint>
        ARTICULUS_HD void joint_difference_jvp(const Joint& joint, const T* q_from, const T* q_to,
            const T* dq_from, const T* dq_to, T* dv)
        {
            if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const Vec3<T> value = SO3<T>::log_jvp(joint.pose(q_to).rotation,
                    joint.pose(q_from).rotation, Vec3<T> { dq_to[0], dq_to[1], dq_to[2] },
                    Vec3<T> { dq_from[0], dq_from[1], dq_from[2] });
                dv[0] = value.x;
                dv[1] = value.y;
                dv[2] = value.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const Twist3<T> value
                    = SE2<T>::log_jvp(SE2<T> { SO2<T>(q_to[0]), { q_to[1], q_to[2] } },
                        SE2<T> { SO2<T>(q_from[0]), { q_from[1], q_from[2] } },
                        Twist3<T> { dq_to[0], { dq_to[1], dq_to[2] } },
                        Twist3<T> { dq_from[0], { dq_from[1], dq_from[2] } });
                dv[0] = value.angular;
                dv[1] = value.linear.x;
                dv[2] = value.linear.y;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const Twist6<T> value = SE3<T>::log_jvp(joint.pose(q_to), joint.pose(q_from),
                    Twist6<T> {
                        { dq_to[0], dq_to[1], dq_to[2] }, { dq_to[3], dq_to[4], dq_to[5] } },
                    Twist6<T> { { dq_from[0], dq_from[1], dq_from[2] },
                        { dq_from[3], dq_from[4], dq_from[5] } });
                dv[0] = value.angular.x;
                dv[1] = value.angular.y;
                dv[2] = value.angular.z;
                dv[3] = value.linear.x;
                dv[4] = value.linear.y;
                dv[5] = value.linear.z;
            } else {
                (void)q_from;
                (void)q_to;
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    dv[coordinate] = dq_to[coordinate] - dq_from[coordinate];
                }
            }
        }

        // The transpose of joint_difference_jvp: with e_bar = J_r(v)^-T v_bar, q_to_bar = e_bar
        // and q_from_bar = -Ad_{E^-1}^T e_bar.
        template <class T, class Joint>
        ARTICULUS_HD void joint_difference_vjp(const Joint& joint, const T* q_from, const T* q_to,
            const T* v_bar, T* q_from_bar, T* q_to_bar)
        {
            if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const auto [to, from] = SO3<T>::log_vjp(joint.pose(q_to).rotation,
                    joint.pose(q_from).rotation, Vec3<T> { v_bar[0], v_bar[1], v_bar[2] });
                q_from_bar[0] = from.x;
                q_from_bar[1] = from.y;
                q_from_bar[2] = from.z;
                q_to_bar[0] = to.x;
                q_to_bar[1] = to.y;
                q_to_bar[2] = to.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const auto [to, from]
                    = SE2<T>::log_vjp(SE2<T> { SO2<T>(q_to[0]), { q_to[1], q_to[2] } },
                        SE2<T> { SO2<T>(q_from[0]), { q_from[1], q_from[2] } },
                        Twist3<T> { v_bar[0], { v_bar[1], v_bar[2] } });
                q_from_bar[0] = from.angular;
                q_from_bar[1] = from.linear.x;
                q_from_bar[2] = from.linear.y;
                q_to_bar[0] = to.angular;
                q_to_bar[1] = to.linear.x;
                q_to_bar[2] = to.linear.y;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const auto [to, from] = SE3<T>::log_vjp(joint.pose(q_to), joint.pose(q_from),
                    Twist6<T> {
                        { v_bar[0], v_bar[1], v_bar[2] }, { v_bar[3], v_bar[4], v_bar[5] } });
                q_from_bar[0] = from.angular.x;
                q_from_bar[1] = from.angular.y;
                q_from_bar[2] = from.angular.z;
                q_from_bar[3] = from.linear.x;
                q_from_bar[4] = from.linear.y;
                q_from_bar[5] = from.linear.z;
                q_to_bar[0] = to.angular.x;
                q_to_bar[1] = to.angular.y;
                q_to_bar[2] = to.angular.z;
                q_to_bar[3] = to.linear.x;
                q_to_bar[4] = to.linear.y;
                q_to_bar[5] = to.linear.z;
            } else {
                (void)q_from;
                (void)q_to;
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    q_from_bar[coordinate] = -v_bar[coordinate];
                    q_to_bar[coordinate] = v_bar[coordinate];
                }
            }
        }

        template <class T> struct JointIntegrateJvpVisitor
        {
            const T* v;
            T dt;
            const T* dq;
            const T* dv;
            T* dq_next;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint_integrate_jvp(joint, v, dt, dq, dv, dq_next);
            }
        };

        template <class T> struct JointIntegrateVjpVisitor
        {
            const T* v;
            T dt;
            const T* q_next_bar;
            T* q_bar;
            T* v_bar;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint_integrate_vjp(joint, v, dt, q_next_bar, q_bar, v_bar);
            }
        };

        template <class T> struct JointDifferenceVisitor
        {
            const T* q_from;
            const T* q_to;
            T* tangent;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint.difference(q_from, q_to, tangent);
            }
        };

        template <class T> struct JointDifferenceJvpVisitor
        {
            const T* q_from;
            const T* q_to;
            const T* dq_from;
            const T* dq_to;
            T* dv;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint_difference_jvp(joint, q_from, q_to, dq_from, dq_to, dv);
            }
        };

        template <class T> struct JointDifferenceVjpVisitor
        {
            const T* q_from;
            const T* q_to;
            const T* v_bar;
            T* q_from_bar;
            T* q_to_bar;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint_difference_vjp(joint, q_from, q_to, v_bar, q_from_bar, q_to_bar);
            }
        };

        template <class T> struct JointNeutralVisitor
        {
            T* q;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                joint.neutral_configuration(q);
            }
        };

        template <class T> struct JointJacobianVisitor
        {
            T* output;

            template <class Joint> ARTICULUS_HD void operator()(const Joint& joint) const
            {
                for (int column = 0; column < joint.nv(); ++column) {
                    const SpatialMotion<T> value = joint.motion_subspace(column);
                    output[6 * column + 0] = value.angular.x;
                    output[6 * column + 1] = value.angular.y;
                    output[6 * column + 2] = value.angular.z;
                    output[6 * column + 3] = value.linear.x;
                    output[6 * column + 4] = value.linear.y;
                    output[6 * column + 5] = value.linear.z;
                }
            }
        };

    } // namespace detail

    // clang-format off
    /**
     * @brief Non-owning, host/device-compatible view of one built-in joint.
     *
     * Dispatch is through the closed `JointVariant<T>` visitor. The view is
     * stored in `ModelView` and may be copied into a CUDA device model; it
     * must not outlive the model data it references.
     *
     * @impl A closed `std::variant` keeps the model trivially copyable (required for CUDA
     * upload) and avoids virtual dispatch; hot loops special-case the common revolute/prismatic
     * alternatives to avoid the out-of-line visit.
     */
    // clang-format on
    template <class T> struct JointModelView
    {
        using variant_type = JointVariant<T>;

        variant_type model { FixedJoint<T> { } };

        ARTICULUS_HD int nq() const { return std::visit(detail::JointNqVisitor<T> { }, model); }
        ARTICULUS_HD int nv() const { return std::visit(detail::JointNvVisitor<T> { }, model); }

        ARTICULUS_HD SE3<T> pose(const T* q) const
        {
            return std::visit(detail::JointPoseVisitor<T> { q }, model);
        }

        // Xtree composed with this joint's pose (the body's Xup). Rotations about
        // an exact coordinate axis use a specialised path; see AxisKind.
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> compose_transform(
            const SpatialTransform<T>& Xtree, const T* q) const
        {
            return std::visit(detail::JointComposeVisitor<T> { &Xtree, q }, model);
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            return std::visit(detail::JointMotionVisitor<T> { v }, model);
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            return std::visit(detail::JointSubspaceVisitor<T> { column }, model);
        }

        ARTICULUS_HD void jacobian(T* output) const
        {
            std::visit(detail::JointJacobianVisitor<T> { output }, model);
        }

        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            std::visit(detail::JointIntegrateVisitor<T> { q, v, dt, q_next }, model);
        }

        // Tangent dq_next of integrate's output for the tangent dq of q and dv of v, all in the
        // joint's tangent layout; `q` itself does not enter.
        ARTICULUS_HD void integrate_jvp(
            const T* v, T dt, const T* dq, const T* dv, T* dq_next) const
        {
            std::visit(detail::JointIntegrateJvpVisitor<T> { v, dt, dq, dv, dq_next }, model);
        }

        // Cotangents q_bar and v_bar of integrate's inputs for the cotangent q_next_bar of its
        // output, all in the joint's tangent layout.
        ARTICULUS_HD void integrate_vjp(
            const T* v, T dt, const T* q_next_bar, T* q_bar, T* v_bar) const
        {
            std::visit(
                detail::JointIntegrateVjpVisitor<T> { v, dt, q_next_bar, q_bar, v_bar }, model);
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            std::visit(detail::JointDifferenceVisitor<T> { q_from, q_to, tangent }, model);
        }

        // Tangent dv of difference's output for the tangents dq_from and dq_to of its inputs,
        // all in the joint's tangent layout.
        ARTICULUS_HD void difference_jvp(
            const T* q_from, const T* q_to, const T* dq_from, const T* dq_to, T* dv) const
        {
            std::visit(
                detail::JointDifferenceJvpVisitor<T> { q_from, q_to, dq_from, dq_to, dv }, model);
        }

        // Cotangents q_from_bar and q_to_bar of difference's inputs for the cotangent v_bar of
        // its output, all in the joint's tangent layout.
        ARTICULUS_HD void difference_vjp(
            const T* q_from, const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar) const
        {
            std::visit(
                detail::JointDifferenceVjpVisitor<T> { q_from, q_to, v_bar, q_from_bar, q_to_bar },
                model);
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            std::visit(detail::JointNeutralVisitor<T> { q }, model);
        }

        template <class U> JointModelView<U> cast() const;
    };

    // clang-format off
    /**
     * @brief Owning model of one built-in joint variant.
     *
     * `JointModel` is used while constructing a `Model`; algorithms consume
     * its lightweight `view()`. Factory functions make common joint families
     * explicit without exposing a public joint-type enum.
     */
    // clang-format on
    template <class T> struct JointModel
    {
        using variant_type = JointVariant<T>;

        variant_type model { FixedJoint<T> { } };

        JointModel() = default;
        explicit JointModel(variant_type model_) : model(std::move(model_)) { }

        template <class Joint,
            class = std::enable_if_t<!std::is_same_v<std::decay_t<Joint>, JointModel>
                && std::is_constructible_v<variant_type, Joint&&>>>
        explicit JointModel(Joint&& joint) : model(std::forward<Joint>(joint))
        { }

        static JointModel fixed() { return JointModel { FixedJoint<T> { } }; }

        static JointModel revolute(const Vec3<T>& axis)
        {
            return JointModel { RevoluteJoint<T> { axis } };
        }

        static JointModel continuous_rotation(const Vec3<T>& axis)
        {
            return JointModel { ContinuousRotationJoint<T> { axis } };
        }

        static JointModel prismatic(const Vec3<T>& axis)
        {
            return JointModel { PrismaticJoint<T> { axis } };
        }

        static JointModel screw(const Vec3<T>& axis, T pitch)
        {
            return JointModel { ScrewJoint<T> { axis, pitch } };
        }

        static JointModel translation3() { return JointModel { Translation3Joint<T> { } }; }

        static JointModel cylindrical(const Vec3<T>& axis)
        {
            return JointModel { CylindricalJoint<T> { axis } };
        }

        static JointModel so2() { return JointModel { SO2Joint<T> { } }; }
        static JointModel so3() { return JointModel { SO3Joint<T> { } }; }
        static JointModel se2() { return JointModel { SE2Joint<T> { } }; }

        static JointModel se2(const Vec3<T>& normal)
        {
            return JointModel { SE2Joint<T> { normal } };
        }

        static JointModel se3() { return JointModel { SE3Joint<T> { } }; }

        JointModelView<T> view() const { return { model }; }
    };

    namespace detail
    {

        template <class U> struct JointCastVisitor
        {
            template <class Joint> JointModel<U> operator()(const Joint& joint) const
            {
                return JointModel<U> { joint.template cast<U>() };
            }
        };

    } // namespace detail

    template <class T> template <class U> JointModelView<U> JointModelView<T>::cast() const
    {
        return std::visit(detail::JointCastVisitor<U> { }, model).view();
    }

} // namespace articulus
