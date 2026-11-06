#pragma once

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

#include <cstdint>

// The joint-space inertia M = L^T D L, L unit lower triangular and D diagonal, factored in place
// on its tree sparsity: M_ij is nonzero only when coordinate j is on the path from the root to
// coordinate i (or the reverse), and with the coordinates numbered parents first the factor has
// the same sparsity, so it needs no fill-in. `parent[i]` is the coordinate before i on its path
// (-1 at the root; ModelView::coordinate_parent), and every loop follows it: factoring costs the
// sum over coordinates of their depth squared, and each solve the sum of their depths.
//
// M^-1 = L^-1 D^-1 L^-T: a solve applies L^-T (from the leaves to the root), D^-1, then L^-1 (from
// the root to the leaves). The solves take row-major n x N blocks, one coordinate per row, so each
// step is one row operation across all N right-hand sides.
namespace articulus::detail
{

    // Lane-wise tests of the dense solves, which also run on SIMD packs: simd/pack_dense.hpp
    // overloads them for packs (all lanes zero, all lanes greater, lane-wise maximum), and
    // dense_scalar is the packs' element type.
    template <class T> ARTICULUS_HD bool dense_zero(const T& value) { return value == T(0); }

    template <class T> ARTICULUS_HD bool dense_greater(const T& value, const T& floor)
    {
        return value > floor;
    }

    template <class T> ARTICULUS_HD T dense_max(const T& a, const T& b) { return a > b ? a : b; }

    template <class T> ARTICULUS_HD T dense_sqrt(const T& value) { return math::sqrt(value); }

    template <class T> struct dense_scalar
    {
        using type = T;
    };

    // M (row-major n x n, at least its lower triangle) becomes L below its diagonal and D on it.
    // False at a pivot that is not positive.
    template <class T> ARTICULUS_HD bool tree_factor(T* M, const std::int32_t* parent, int n)
    {
        for (int k = n - 1; k >= 0; --k) {
            const T pivot = M[k * n + k];
            if (!dense_greater(pivot, T(0))) {
                return false;
            }
            for (int i = parent[k]; i >= 0; i = parent[i]) {
                const T a = M[k * n + i] / pivot;
                for (int j = i; j >= 0; j = parent[j]) {
                    M[i * n + j] -= a * M[k * n + j];
                }
                M[k * n + i] = a;
            }
        }
        return true;
    }

    // X (row-major n x N) = L^-T X.
    template <class T>
    ARTICULUS_HD void tree_solve_lt(const T* factor, const std::int32_t* parent, int n, T* X, int N)
    {
        for (int i = n - 1; i >= 0; --i) {
            const T* row = X + i * N;
            for (int j = parent[i]; j >= 0; j = parent[j]) {
                const T l = factor[i * n + j];
                T* target = X + j * N;
                for (int column = 0; column < N; ++column) {
                    target[column] -= l * row[column];
                }
            }
        }
    }

    // X (row-major n x N) = L^-1 X.
    template <class T>
    ARTICULUS_HD void tree_solve_l(const T* factor, const std::int32_t* parent, int n, T* X, int N)
    {
        for (int i = 0; i < n; ++i) {
            T* row = X + i * N;
            for (int j = parent[i]; j >= 0; j = parent[j]) {
                const T l = factor[i * n + j];
                const T* source = X + j * N;
                for (int column = 0; column < N; ++column) {
                    row[column] -= l * source[column];
                }
            }
        }
    }

    // X (row-major n x N) = D^-1 X.
    template <class T> ARTICULUS_HD void tree_solve_d(const T* factor, int n, T* X, int N)
    {
        for (int i = 0; i < n; ++i) {
            const T inverse = T(1) / factor[i * n + i];
            T* row = X + i * N;
            for (int column = 0; column < N; ++column) {
                row[column] *= inverse;
            }
        }
    }

    // X (row-major n x N) = M^-1 X.
    template <class T>
    ARTICULUS_HD void tree_solve(const T* factor, const std::int32_t* parent, int n, T* X, int N)
    {
        tree_solve_lt(factor, parent, n, X, N);
        tree_solve_d(factor, n, X, N);
        tree_solve_l(factor, parent, n, X, N);
    }

} // namespace articulus::detail
