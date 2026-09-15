#pragma once

#include <articulus/manifold/quaternion.hpp>
#include <articulus/spatial/motion.hpp>

#include <cstdint>

namespace articulus
{

    enum class JointType : std::uint8_t
    {
        Fixed = 0,
        Revolute = 1,
        Prismatic = 2,
        Spherical = 3,
        Free = 4,
    };

    // A lightweight, trivially-copyable description of a joint's configuration
    // and tangent spaces.  Keeping the dispatch here makes CPU and CUDA
    // algorithms use precisely the same manifold convention without virtual
    // calls or allocations.
    template <class T> struct JointModelView
    {
        JointType type { JointType::Fixed };
        Vec3<T> axis { };

        ARTICULUS_HD int nq() const
        {
            switch (type) {
            case JointType::Spherical:
                return 4;
            case JointType::Free:
                return 7;
            case JointType::Fixed:
                return 0;
            default:
                return 1;
            }
        }

        ARTICULUS_HD int nv() const
        {
            switch (type) {
            case JointType::Spherical:
                return 3;
            case JointType::Free:
                return 6;
            case JointType::Fixed:
                return 0;
            default:
                return 1;
            }
        }

        ARTICULUS_HD SE3<T> pose(const T* q) const
        {
            switch (type) {
            case JointType::Revolute:
                return { SO3<T>::exp(axis * q[0]), Vec3<T> { } };
            case JointType::Prismatic:
                return { SO3<T>::identity(), axis * q[0] };
            case JointType::Spherical:
                return { SO3<T>(Quaternion<T> { q[0], q[1], q[2], q[3] }), Vec3<T> { } };
            case JointType::Free:
                return { SO3<T>(Quaternion<T> { q[3], q[4], q[5], q[6] }), { q[0], q[1], q[2] } };
            case JointType::Fixed:
            default:
                return SE3<T>::identity();
            }
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* v) const
        {
            switch (type) {
            case JointType::Revolute:
                return { axis * v[0], Vec3<T> { } };
            case JointType::Prismatic:
                return { Vec3<T> { }, axis * v[0] };
            case JointType::Spherical:
                return { { v[0], v[1], v[2] }, Vec3<T> { } };
            case JointType::Free:
                return { { v[0], v[1], v[2] }, { v[3], v[4], v[5] } };
            case JointType::Fixed:
            default:
                return { };
            }
        }

        ARTICULUS_HD SpatialMotion<T> motion_subspace(int column) const
        {
            switch (type) {
            case JointType::Revolute:
                return column == 0 ? SpatialMotion<T> { axis, Vec3<T> { } } : SpatialMotion<T> { };
            case JointType::Prismatic:
                return column == 0 ? SpatialMotion<T> { Vec3<T> { }, axis } : SpatialMotion<T> { };
            case JointType::Spherical:
                return column >= 0 && column < 3
                    ? SpatialMotion<T> { unit_vector(column), Vec3<T> { } }
                    : SpatialMotion<T> { };
            case JointType::Free:
                return column >= 0 && column < 6
                    ? (column < 3 ? SpatialMotion<T> { unit_vector(column), Vec3<T> { } }
                                  : SpatialMotion<T> { Vec3<T> { }, unit_vector(column - 3) })
                    : SpatialMotion<T> { };
            case JointType::Fixed:
            default:
                return { };
            }
        }

        // Write the local joint Jacobian as a 6 x nv column-major matrix.  Its
        // columns are the same motion subspaces used by motion().
        ARTICULUS_HD void jacobian(T* output) const
        {
            for (int column = 0; column < nv(); ++column) {
                const SpatialMotion<T> value = motion_subspace(column);
                output[6 * column + 0] = value.angular.x;
                output[6 * column + 1] = value.angular.y;
                output[6 * column + 2] = value.angular.z;
                output[6 * column + 3] = value.linear.x;
                output[6 * column + 4] = value.linear.y;
                output[6 * column + 5] = value.linear.z;
            }
        }

        // Integrate a tangent-space velocity using the right-trivialized joint
        // convention used by motion(). For scalar joints this is ordinary
        // addition.
        ARTICULUS_HD void integrate(const T* q, const T* v, T dt, T* q_next) const
        {
            switch (type) {
            case JointType::Revolute:
            case JointType::Prismatic:
                q_next[0] = q[0] + v[0] * dt;
                return;
            case JointType::Spherical: {
                const Quaternion<T> current = Quaternion<T> { q[0], q[1], q[2], q[3] }.normalized();
                const Quaternion<T> next
                    = current * Quaternion<T>::exp(Vec3<T> { v[0], v[1], v[2] } * dt);
                q_next[0] = next.w;
                q_next[1] = next.x;
                q_next[2] = next.y;
                q_next[3] = next.z;
                return;
            }
            case JointType::Free: {
                const SE3<T> current = pose(q);
                const SE3<T> increment = SE3<T>::exp(
                    { { v[0] * dt, v[1] * dt, v[2] * dt }, { v[3] * dt, v[4] * dt, v[5] * dt } });
                const SE3<T> next = current * increment;
                const Quaternion<T> rotation = Quaternion<T>::from_matrix(next.rotation.matrix());
                q_next[0] = next.translation.x;
                q_next[1] = next.translation.y;
                q_next[2] = next.translation.z;
                q_next[3] = rotation.w;
                q_next[4] = rotation.x;
                q_next[5] = rotation.y;
                q_next[6] = rotation.z;
                return;
            }
            case JointType::Fixed:
            default:
                return;
            }
        }

        ARTICULUS_HD void difference(const T* q_from, const T* q_to, T* tangent) const
        {
            switch (type) {
            case JointType::Revolute:
            case JointType::Prismatic:
                tangent[0] = q_to[0] - q_from[0];
                return;
            case JointType::Spherical: {
                const Quaternion<T> from_rotation { q_from[0], q_from[1], q_from[2], q_from[3] };
                const Quaternion<T> to_rotation { q_to[0], q_to[1], q_to[2], q_to[3] };
                const Vec3<T> value = (from_rotation.conjugate() * to_rotation).log();
                tangent[0] = value.x;
                tangent[1] = value.y;
                tangent[2] = value.z;
                return;
            }
            case JointType::Free: {
                const SE3<T> delta = pose(q_from).inverse() * pose(q_to);
                const Twist6<T> value = delta.log();
                tangent[0] = value.angular.x;
                tangent[1] = value.angular.y;
                tangent[2] = value.angular.z;
                tangent[3] = value.linear.x;
                tangent[4] = value.linear.y;
                tangent[5] = value.linear.z;
                return;
            }
            case JointType::Fixed:
            default:
                return;
            }
        }

        ARTICULUS_HD void neutral_configuration(T* q) const
        {
            for (int i = 0; i < nq(); ++i) {
                q[i] = T(0);
            }
            if (type == JointType::Spherical) {
                q[0] = T(1);
            } else if (type == JointType::Free) {
                q[3] = T(1);
            }
        }

    private:
        ARTICULUS_HD static Vec3<T> unit_vector(int index)
        {
            return index == 0 ? Vec3<T> { T(1), T(0), T(0) }
                : index == 1  ? Vec3<T> { T(0), T(1), T(0) }
                              : Vec3<T> { T(0), T(0), T(1) };
        }
    };

    template <class T> struct JointModel
    {
        JointType type { JointType::Fixed };
        Vec3<T> axis { };

        ARTICULUS_HD constexpr JointModel() = default;
        ARTICULUS_HD constexpr JointModel(JointType type_, const Vec3<T>& axis_) :
            type(type_), axis(axis_)
        { }

        ARTICULUS_HD static constexpr JointModel fixed()
        {
            return { JointType::Fixed, Vec3<T> { } };
        }

        ARTICULUS_HD static constexpr JointModel revolute(const Vec3<T>& axis)
        {
            return { JointType::Revolute, axis };
        }

        ARTICULUS_HD static constexpr JointModel prismatic(const Vec3<T>& axis)
        {
            return { JointType::Prismatic, axis };
        }

        ARTICULUS_HD static constexpr JointModel spherical()
        {
            return { JointType::Spherical, Vec3<T> { } };
        }

        ARTICULUS_HD static constexpr JointModel free() { return { JointType::Free, Vec3<T> { } }; }

        ARTICULUS_HD JointModelView<T> view() const { return { type, axis }; }
    };

} // namespace articulus
