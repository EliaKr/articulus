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
            const Mat3<T> inertia_origin = inertia.inertia_origin();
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

        // Subtract scale * column * column^T.  ABA uses this rank-one update
        // for every one-DoF joint after eliminating its scalar joint inertia.
        // Keeping the update here makes scalar, SIMD, and CUDA use the same
        // six-component ordering and arithmetic. Each entry is
        // (column[row] * column[col]) * scale: the product of the two column
        // entries is commutative, so a symmetric matrix stays exactly symmetric.
        // The loop is deliberately dense. Updating only the upper triangle does
        // 21 products instead of 36 but measured 8% slower for scalar ABA,
        // because the dense rows are auto-vectorized and the mirrored writes are
        // not.
        ARTICULUS_HD ARTICULUS_FORCEINLINE void subtract_rank_one(
            const SpatialForce<T>& column, T scale)
        {
            const T values[6] = { column.torque.x, column.torque.y, column.torque.z, column.force.x,
                column.force.y, column.force.z };
            for (int row = 0; row < 6; ++row) {
                for (int column_index = 0; column_index < 6; ++column_index) {
                    v[row * 6 + column_index] -= (values[row] * values[column_index]) * scale;
                }
            }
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
            const Mat3<T> Aaa = block(0, 0);
            const Mat3<T> Aal = block(0, 3);
            const Mat3<T> Ala = block(3, 0);
            const Mat3<T> All = block(3, 3);
            const Mat3<T> Et = X.E.transpose();

            // First rotate each 3x3 block, then apply the origin shift. This
            // is algebraically X^T A X, but avoids six full 6x6 multiplies.
            const Mat3<T> Baa = (Et * Aaa) * X.E;
            const Mat3<T> Bal = (Et * Aal) * X.E;
            const Mat3<T> Bla = (Et * Ala) * X.E;
            const Mat3<T> Bll = (Et * All) * X.E;
            const Mat3<T> C = Mat3<T>::skew(X.r);
            const Mat3<T> translated_aa = Baa - Bal * C + C * Bla - C * Bll * C;
            const Mat3<T> translated_al = Bal + C * Bll;
            const Mat3<T> translated_la = Bla - Bll * C;
            const Mat3<T> translated_ll = Bll;

            SpatialMatrix6 result;
            result.set_block(0, 0, translated_aa);
            result.set_block(0, 3, translated_al);
            result.set_block(3, 0, translated_la);
            result.set_block(3, 3, translated_ll);
            return result;
        }

        // Fast X^T * A * X for the symmetric articulated-body inertia used by
        // ABA. Symmetry lets us derive the upper-right block from the
        // lower-left block, replace the six translation-related 3x3 products
        // with direct skew-matrix operations, and compute only the six unique
        // entries of every symmetric 3x3 block (the two diagonal blocks and the
        // translated angular block). The result is exactly symmetric.
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6 transform_symmetric_to_parent(
            const SpatialTransform<T>& X) const
        {
            const Mat3<T> Aaa = block(0, 0);
            const Mat3<T> Ala = block(3, 0);
            const Mat3<T> All = block(3, 3);
            const Mat3<T> Et = X.E.transpose();

            const Mat3<T> Baa = rotate_symmetric(Et, Aaa, X.E);
            const Mat3<T> Bla = (Et * Ala) * X.E;
            const Mat3<T> Bll = rotate_symmetric(Et, All, X.E);

            const Mat3<T> C_Bla = skew_left(X.r, Bla);
            const Mat3<T> C_Bll = skew_left(X.r, Bll);
            const Mat3<T> C_Bll_C = skew_right(C_Bll, X.r);
            Mat3<T> translated_aa;
            for (int row = 0; row < 3; ++row) {
                for (int column = row; column < 3; ++column) {
                    const T value = Baa(row, column) + C_Bla(row, column) + C_Bla(column, row)
                        - C_Bll_C(row, column);
                    translated_aa(row, column) = value;
                    translated_aa(column, row) = value;
                }
            }
            const Mat3<T> translated_la = Bla + C_Bll.transpose();

            SpatialMatrix6 result;
            result.set_block(0, 0, translated_aa);
            result.set_block(0, 3, translated_la.transpose());
            result.set_block(3, 0, translated_la);
            result.set_block(3, 3, Bll);
            return result;
        }

    private:
        ARTICULUS_HD Mat3<T> block(int row, int column) const
        {
            return { (*this)(row, column), (*this)(row, column + 1), (*this)(row, column + 2),
                (*this)(row + 1, column), (*this)(row + 1, column + 1),
                (*this)(row + 1, column + 2), (*this)(row + 2, column),
                (*this)(row + 2, column + 1), (*this)(row + 2, column + 2) };
        }

        ARTICULUS_HD void set_block(int row, int column, const Mat3<T>& value)
        {
            for (int block_row = 0; block_row < 3; ++block_row) {
                for (int block_column = 0; block_column < 3; ++block_column) {
                    (*this)(row + block_row, column + block_column)
                        = value(block_row, block_column);
                }
            }
        }

        // (Et * S) * E for a symmetric S: the result is symmetric, so only its
        // upper triangle is computed (18 products in the second multiply instead
        // of 27) and mirrored. The upper triangle is bit-identical to the full
        // product.
        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> rotate_symmetric(
            const Mat3<T>& Et, const Mat3<T>& S, const Mat3<T>& E)
        {
            const Mat3<T> EtS = Et * S;
            Mat3<T> result;
            for (int row = 0; row < 3; ++row) {
                for (int column = row; column < 3; ++column) {
                    const T value = EtS(row, 0) * E(0, column) + EtS(row, 1) * E(1, column)
                        + EtS(row, 2) * E(2, column);
                    result(row, column) = value;
                    result(column, row) = value;
                }
            }
            return result;
        }

        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> skew_left(
            const Vec3<T>& r, const Mat3<T>& matrix)
        {
            const T x = r.x;
            const T y = r.y;
            const T z = r.z;
            return {
                -z * matrix(1, 0) + y * matrix(2, 0),
                -z * matrix(1, 1) + y * matrix(2, 1),
                -z * matrix(1, 2) + y * matrix(2, 2),
                z * matrix(0, 0) - x * matrix(2, 0),
                z * matrix(0, 1) - x * matrix(2, 1),
                z * matrix(0, 2) - x * matrix(2, 2),
                -y * matrix(0, 0) + x * matrix(1, 0),
                -y * matrix(0, 1) + x * matrix(1, 1),
                -y * matrix(0, 2) + x * matrix(1, 2),
            };
        }

        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> skew_right(
            const Mat3<T>& matrix, const Vec3<T>& r)
        {
            const T x = r.x;
            const T y = r.y;
            const T z = r.z;
            return {
                z * matrix(0, 1) - y * matrix(0, 2),
                -z * matrix(0, 0) + x * matrix(0, 2),
                y * matrix(0, 0) - x * matrix(0, 1),
                z * matrix(1, 1) - y * matrix(1, 2),
                -z * matrix(1, 0) + x * matrix(1, 2),
                y * matrix(1, 0) - x * matrix(1, 1),
                z * matrix(2, 1) - y * matrix(2, 2),
                -z * matrix(2, 0) + x * matrix(2, 2),
                y * matrix(2, 0) - x * matrix(2, 1),
            };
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
