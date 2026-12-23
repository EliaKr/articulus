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

    // Dispatches a multi-DoF (dimension > 1) block to compile-time N = 6 (floating base,
    // allowing small 6-element vectors to scalarize in registers) or runtime N = 0 (2..5 DoF).
    // Never duplicates the 1-DoF fast path.
    template <class Function>
    ARTICULUS_HD ARTICULUS_FORCEINLINE decltype(auto) with_multi_dof_dimension(
        int dimension, Function&& function)
    {
        if (dimension == 6) {
            return function(std::integral_constant<int, 6> { });
        }
        return function(std::integral_constant<int, 0> { });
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

    // In-place column-oriented lower-triangular Cholesky directly on an accessor pair
    // `(get(row, col), set(row, col, val))` (e.g. shared-memory or workspace
    // `articulated_D_factor`). Avoids all 6x6 local stack buffers (`joint_inertia[36]`,
    // `factor[36]`, `inverse_diagonal[6]`) on CUDA while performing one division per diagonal entry
    // and clearing the strict upper triangle.
    template <int N = 0, class T, class Get, class Set, class Sqrt, class Positive>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool cholesky_factor_in_place(
        int runtime_dimension, Get&& get, Set&& set, Sqrt&& sqrt_function, Positive&& positive)
    {
        const int dimension = N > 0 ? N : runtime_dimension;
        for (int column = 0; column < dimension; ++column) {
            T diag = get(column, column);
            for (int k = 0; k < column; ++k) {
                const T l = get(column, k);
                diag -= l * l;
            }
            if (!positive(diag)) {
                return false;
            }
            const T l_cc = sqrt_function(diag);
            set(column, column, l_cc);
            if (column + 1 < dimension) {
                const T inv_diag = T(1) / l_cc;
                for (int row = column + 1; row < dimension; ++row) {
                    T value = get(row, column);
                    for (int k = 0; k < column; ++k) {
                        value -= get(row, k) * get(column, k);
                    }
                    set(row, column, value * inv_diag);
                    set(column, row, T(0));
                }
            }
        }
        return true;
    }

    // In-place forward substitution L x = b (`vec` enters as `b` and exits as `x`), given
    // precomputed `inverse_diagonal[row] = 1 / L(row, row)`.
    template <int N = 0, class T, class GetFactor>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_forward_solve_in_place(
        int runtime_dimension, GetFactor&& get_factor, const T* inverse_diagonal, T* vec)
    {
        const int dimension = N > 0 ? N : runtime_dimension;
        for (int row = 0; row < dimension; ++row) {
            T value = vec[row];
            for (int column = 0; column < row; ++column) {
                value -= get_factor(row, column) * vec[column];
            }
            vec[row] = value * inverse_diagonal[row];
        }
    }

    // In-place solve of L L^T x = b (`vec` enters as `b` and exits as `x`), reading L(row, col)
    // directly from `get_factor`. Uses zero local 6x6 arrays and one division per diagonal entry.
    // When N > 0 (e.g. N == 6 for a floating base), loops have compile-time bounds so `vec` and
    // `inverse_diagonal` scalarize in registers across CPU, SIMD, and CUDA.
    template <int N = 0, class T, class GetFactor>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_solve_in_place(
        int runtime_dimension, GetFactor&& get_factor, T* vec)
    {
        constexpr int cap = N > 0 ? N : 6;
        const int dimension = N > 0 ? N : runtime_dimension;
        T inverse_diagonal[cap] { };
        for (int row = 0; row < dimension; ++row) {
            inverse_diagonal[row] = T(1) / get_factor(row, row);
        }
        for (int row = 0; row < dimension; ++row) {
            T value = vec[row];
            for (int column = 0; column < row; ++column) {
                value -= get_factor(row, column) * vec[column];
            }
            vec[row] = value * inverse_diagonal[row];
        }
        for (int row = dimension - 1; row >= 0; --row) {
            T value = vec[row];
            for (int column = row + 1; column < dimension; ++column) {
                value -= get_factor(column, row) * vec[column];
            }
            vec[row] = value * inverse_diagonal[row];
        }
    }

    // Compute (L L^T)^-1 column-by-column via L L^T z = e_col, writing symmetric entries directly
    // through `set_inv(row, col, val)`. Uses zero 6x6 stack arrays and one division per diagonal.
    template <int N = 0, class T, class GetFactor, class SetInv>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void cholesky_inverse_to_accessor(
        int runtime_dimension, GetFactor&& get_factor, SetInv&& set_inv)
    {
        constexpr int cap = N > 0 ? N : 6;
        const int dimension = N > 0 ? N : runtime_dimension;
        T inverse_diagonal[cap] { };
        for (int row = 0; row < dimension; ++row) {
            inverse_diagonal[row] = T(1) / get_factor(row, row);
        }
        T z[cap] { };
        for (int column = 0; column < dimension; ++column) {
            z[column] = inverse_diagonal[column];
            for (int row = column + 1; row < dimension; ++row) {
                T sum { };
                for (int k = column; k < row; ++k) {
                    sum += get_factor(row, k) * z[k];
                }
                z[row] = -sum * inverse_diagonal[row];
            }
            for (int row = dimension - 1; row >= column; --row) {
                T sum = z[row];
                for (int k = row + 1; k < dimension; ++k) {
                    sum -= get_factor(k, row) * z[k];
                }
                z[row] = sum * inverse_diagonal[row];
            }
            // Write outputs after the backward solve so writes through set_inv cannot alias
            // get_factor reads inside the triangular solve loops.
            for (int row = column; row < dimension; ++row) {
                const T val = z[row];
                set_inv(row, column, val);
                if (row != column) {
                    set_inv(column, row, val);
                }
            }
        }
    }

} // namespace articulus::detail
