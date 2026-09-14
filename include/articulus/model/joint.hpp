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

        ARTICULUS_HD SE3<T> pose(const T* configuration) const
        {
            switch (type) {
            case JointType::Revolute:
                return { SO3<T>::exp(axis * configuration[0]), Vec3<T> { } };
            case JointType::Prismatic:
                return { SO3<T>::identity(), axis * configuration[0] };
            case JointType::Spherical:
                return { SO3<T>(Quaternion<T> { configuration[0], configuration[1],
                             configuration[2], configuration[3] }),
                    Vec3<T> { } };
            case JointType::Free:
                return { SO3<T>(Quaternion<T> { configuration[3], configuration[4],
                             configuration[5], configuration[6] }),
                    { configuration[0], configuration[1], configuration[2] } };
            case JointType::Fixed:
            default:
                return SE3<T>::identity();
            }
        }

        ARTICULUS_HD SpatialMotion<T> motion(const T* velocity) const
        {
            switch (type) {
            case JointType::Revolute:
                return { axis * velocity[0], Vec3<T> { } };
            case JointType::Prismatic:
                return { Vec3<T> { }, axis * velocity[0] };
            case JointType::Spherical:
                return { { velocity[0], velocity[1], velocity[2] }, Vec3<T> { } };
            case JointType::Free:
                return { { velocity[0], velocity[1], velocity[2] },
                    { velocity[3], velocity[4], velocity[5] } };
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

        // Integrate a tangent-space velocity using the right-trivialized joint
        // convention used by motion(). For scalar joints this is ordinary
        // addition.
        ARTICULUS_HD void integrate(
            const T* configuration, const T* velocity, T dt, T* result) const
        {
            switch (type) {
            case JointType::Revolute:
            case JointType::Prismatic:
                result[0] = configuration[0] + velocity[0] * dt;
                return;
            case JointType::Spherical: {
                const Quaternion<T> current = Quaternion<T> { configuration[0], configuration[1],
                    configuration[2], configuration[3] }
                                                  .normalized();
                const Quaternion<T> next = current
                    * Quaternion<T>::exp(Vec3<T> { velocity[0], velocity[1], velocity[2] } * dt);
                result[0] = next.w;
                result[1] = next.x;
                result[2] = next.y;
                result[3] = next.z;
                return;
            }
            case JointType::Free: {
                const SE3<T> current = pose(configuration);
                const SE3<T> increment
                    = SE3<T>::exp({ { velocity[0] * dt, velocity[1] * dt, velocity[2] * dt },
                        { velocity[3] * dt, velocity[4] * dt, velocity[5] * dt } });
                const SE3<T> next = current * increment;
                const Quaternion<T> rotation = Quaternion<T>::from_matrix(next.rotation.matrix());
                result[0] = next.translation.x;
                result[1] = next.translation.y;
                result[2] = next.translation.z;
                result[3] = rotation.w;
                result[4] = rotation.x;
                result[5] = rotation.y;
                result[6] = rotation.z;
                return;
            }
            case JointType::Fixed:
            default:
                return;
            }
        }

        ARTICULUS_HD void difference(const T* from, const T* to, T* tangent) const
        {
            switch (type) {
            case JointType::Revolute:
            case JointType::Prismatic:
                tangent[0] = to[0] - from[0];
                return;
            case JointType::Spherical: {
                const Quaternion<T> from_rotation { from[0], from[1], from[2], from[3] };
                const Quaternion<T> to_rotation { to[0], to[1], to[2], to[3] };
                const Vec3<T> value = (from_rotation.conjugate() * to_rotation).log();
                tangent[0] = value.x;
                tangent[1] = value.y;
                tangent[2] = value.z;
                return;
            }
            case JointType::Free: {
                const SE3<T> delta = pose(from).inverse() * pose(to);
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

        ARTICULUS_HD void neutral_configuration(T* configuration) const
        {
            for (int i = 0; i < nq(); ++i) {
                configuration[i] = T(0);
            }
            if (type == JointType::Spherical) {
                configuration[0] = T(1);
            } else if (type == JointType::Free) {
                configuration[3] = T(1);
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
