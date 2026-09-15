#pragma once

#include <articulus/spatial/inertia.hpp>

namespace articulus
{

    // A dense 6 x 6 spatial operator in the ordering
    // (angular, linear).  Unlike SpatialInertia, this also represents the
    // general articulated-body inertia produced by ABA.
    template <class T> struct SpatialMatrix6
    {
        T v[36] { };

        ARTICULUS_HD static SpatialMatrix6 zero() { return { }; }

        ARTICULUS_HD static SpatialMatrix6 from_inertia(const SpatialInertia<T>& inertia)
        {
            const Mat3<T> C = Mat3<T>::skew(inertia.center);
            const Mat3<T> inertia_origin = inertia.inertia_com - (C * C) * inertia.mass;
            SpatialMatrix6 result;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    result(row, column) = inertia_origin(row, column);
                    result(row, column + 3) = inertia.mass * C(row, column);
                    result(row + 3, column) = -inertia.mass * C(row, column);
                    result(row + 3, column + 3) = row == column ? inertia.mass : T(0);
                }
            }
            return result;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T& operator()(int row, int column)
        {
            return v[row * 6 + column];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const T& operator()(int row, int column) const
        {
            return v[row * 6 + column];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6& operator+=(const SpatialMatrix6& other)
        {
            for (int i = 0; i < 36; ++i) {
                v[i] += other.v[i];
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6& operator-=(const SpatialMatrix6& other)
        {
            for (int i = 0; i < 36; ++i) {
                v[i] -= other.v[i];
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& motion) const
        {
            SpatialForce<T> result;
            for (int row = 0; row < 3; ++row) {
                result.torque[row] = (*this)(row, 0) * motion.angular.x
                    + (*this)(row, 1) * motion.angular.y + (*this)(row, 2) * motion.angular.z
                    + (*this)(row, 3) * motion.linear.x + (*this)(row, 4) * motion.linear.y
                    + (*this)(row, 5) * motion.linear.z;
                result.force[row] = (*this)(row + 3, 0) * motion.angular.x
                    + (*this)(row + 3, 1) * motion.angular.y
                    + (*this)(row + 3, 2) * motion.angular.z + (*this)(row + 3, 3) * motion.linear.x
                    + (*this)(row + 3, 4) * motion.linear.y + (*this)(row + 3, 5) * motion.linear.z;
            }
            return result;
        }

        // Return X^T * A * X, where X maps parent motion coordinates to child
        // motion coordinates.  This is the dual transform needed when an
        // articulated inertia is accumulated toward its parent.
        ARTICULUS_HD SpatialMatrix6 transform_to_parent(const SpatialTransform<T>& X) const
        {
            SpatialMatrix6 result;
            for (int column = 0; column < 6; ++column) {
                const SpatialMotion<T> basis = basis_motion(column);
                const SpatialForce<T> child_force = mul(X.apply_motion(basis));
                const SpatialForce<T> parent_force = X.apply_force_to_parent(child_force);
                result(0, column) = parent_force.torque.x;
                result(1, column) = parent_force.torque.y;
                result(2, column) = parent_force.torque.z;
                result(3, column) = parent_force.force.x;
                result(4, column) = parent_force.force.y;
                result(5, column) = parent_force.force.z;
            }
            return result;
        }

    private:
        ARTICULUS_HD static SpatialMotion<T> basis_motion(int index)
        {
            return index < 3 ? SpatialMotion<T> { index == 0 ? Vec3<T> { T(1), T(0), T(0) }
                    : index == 1                             ? Vec3<T> { T(0), T(1), T(0) }
                                                             : Vec3<T> { T(0), T(0), T(1) },
                Vec3<T> { } }
                             : SpatialMotion<T> { Vec3<T> { },
                                   index == 3       ? Vec3<T> { T(1), T(0), T(0) }
                                       : index == 4 ? Vec3<T> { T(0), T(1), T(0) }
                                                    : Vec3<T> { T(0), T(0), T(1) } };
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6<T> operator+(
        SpatialMatrix6<T> lhs, const SpatialMatrix6<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6<T> operator-(
        SpatialMatrix6<T> lhs, const SpatialMatrix6<T>& rhs)
    {
        return lhs -= rhs;
    }

} // namespace articulus
