#pragma once

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

#include <type_traits>
#include <utility>

namespace articulus::detail
{

    template <class Context, class = void> struct context_has_multi_dof : std::true_type
    {
    };
    template <class Context>
    struct context_has_multi_dof<Context, std::void_t<decltype(Context::has_multi_dof)>>
        : std::bool_constant<Context::has_multi_dof>
    {
    };

    // Calls function(std::integral_constant<int, N> { }) with N the joint dimension when it is 1 or
    // 6 (a floating base), and N = 0 otherwise: the callee then reads the dimension at run time. A
    // floating base's small dense blocks unroll into registers instead of going through
    // runtime-indexed arrays (local memory on CUDA). Every size added here is another inlined
    // copy of each caller's block: on CUDA the larger code costs more than it saves for the
    // rarer joints (a 3-DOF case slowed the ABA JVP/VJP kernels by about 20%).
    template <class Function>
    ARTICULUS_HD ARTICULUS_FORCEINLINE decltype(auto) with_joint_dimension(
        int dimension, Function&& function)
    {
        if (dimension == 1) {
            return function(std::integral_constant<int, 1> { });
        }
        if (dimension == 6) {
            return function(std::integral_constant<int, 6> { });
        }
        return function(std::integral_constant<int, 0> { });
    }

    // Same as with_joint_dimension, collapsing to N == 1 when HasMultiDof is false (every
    // non-fixed joint is 1-DoF).
    template <bool HasMultiDof, class Function>
    ARTICULUS_HD ARTICULUS_FORCEINLINE decltype(auto) with_joint_dimension_for(
        int dimension, Function&& function)
    {
        if constexpr (!HasMultiDof) {
            (void)dimension;
            return function(std::integral_constant<int, 1> { });
        } else {
            return with_joint_dimension(dimension, std::forward<Function>(function));
        }
    }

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

        T inverse_diagonal[6] { };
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
                    if (row + 1 < dimension) {
                        inverse_diagonal[column] = T(1) / factor[row * 6 + column];
                    }
                } else {
                    factor[row * 6 + column] = value * inverse_diagonal[column];
                }
            }
        }
        return true;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_solve(
        const T* factor, int dimension, const T* rhs, T* solution)
    {
        // One division per diagonal entry, not two: on CUDA each double division is a long inline
        // sequence, and the unrolled 6-DoF solves had hundreds of them in the derivative kernels.
        T inverse_diagonal[6] { };
        for (int row = 0; row < dimension; ++row) {
            inverse_diagonal[row] = T(1) / factor[row * 6 + row];
        }
        T forward[6] { };
        for (int row = 0; row < dimension; ++row) {
            T value = rhs[row];
            for (int column = 0; column < row; ++column) {
                value -= factor[row * 6 + column] * forward[column];
            }
            forward[row] = value * inverse_diagonal[row];
        }

        for (int row = dimension - 1; row >= 0; --row) {
            T value = forward[row];
            for (int column = row + 1; column < dimension; ++column) {
                value -= factor[column * 6 + row] * solution[column];
            }
            solution[row] = value * inverse_diagonal[row];
        }
    }

    // The inverse of factor * factor^T, from the factor: W = L^-1 column by column, then
    // inverse = W^T W (symmetric, written in full). N as in with_joint_dimension: the dimension
    // when N > 0, `runtime_dimension` otherwise; fixed, the loops unroll.
    template <int N, class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_inverse(
        const T* factor, int runtime_dimension, T inverse[6][6])
    {
        const int dimension = N > 0 ? N : runtime_dimension;
        T inverse_diagonal[6] { };
        for (int row = 0; row < dimension; ++row) {
            inverse_diagonal[row] = T(1) / factor[row * 6 + row];
        }
        T W[6][6] { };
        for (int column = 0; column < dimension; ++column) {
            W[column][column] = inverse_diagonal[column];
            for (int row = column + 1; row < dimension; ++row) {
                T value { };
                for (int k = column; k < row; ++k) {
                    value += factor[row * 6 + k] * W[k][column];
                }
                W[row][column] = -value * inverse_diagonal[row];
            }
        }
        for (int row = 0; row < dimension; ++row) {
            for (int column = row; column < dimension; ++column) {
                T value { };
                for (int k = column; k < dimension; ++k) {
                    value += W[k][row] * W[k][column];
                }
                inverse[row][column] = value;
                inverse[column][row] = value;
            }
        }
    }

} // namespace articulus::detail
