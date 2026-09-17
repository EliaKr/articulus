#pragma once

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

namespace articulus::detail
{

    // Joint-space inertia blocks are symmetric positive definite for valid
    // articulated-body models.  Keep the arithmetic in one fixed-size
    // implementation so scalar, packed, and device ABA paths all use the
    // same lower-triangular Cholesky structure.  The callers perform the
    // backend-specific validity check before accepting the factor.
    template <class T, class Sqrt, class Positive>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool cholesky_factor(
        const T* matrix, int dimension, T* factor, Sqrt sqrt_function, Positive positive)
    {
        for (int row = 0; row < 6; ++row) {
            for (int column = 0; column < 6; ++column) {
                factor[row * 6 + column] = T(0);
            }
        }

        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column <= row; ++column) {
                T value = matrix[row * 6 + column];
                for (int k = 0; k < column; ++k) {
                    value -= factor[row * 6 + k] * factor[column * 6 + k];
                }
                if (row == column) {
                    if (!positive(value)) {
                        return false;
                    }
                    factor[row * 6 + column] = sqrt_function(value);
                } else {
                    factor[row * 6 + column] = value / factor[column * 6 + column];
                }
            }
        }
        return true;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_solve(
        const T* factor, int dimension, const T* rhs, T* solution)
    {
        T forward[6] { };
        for (int row = 0; row < dimension; ++row) {
            T value = rhs[row];
            for (int column = 0; column < row; ++column) {
                value -= factor[row * 6 + column] * forward[column];
            }
            forward[row] = value / factor[row * 6 + row];
        }

        for (int row = dimension - 1; row >= 0; --row) {
            T value = forward[row];
            for (int column = row + 1; column < dimension; ++column) {
                value -= factor[column * 6 + row] * solution[column];
            }
            solution[row] = value / factor[row * 6 + row];
        }
    }

} // namespace articulus::detail
