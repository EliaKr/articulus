#pragma once

// Dense matrix-vector products for the "build the dense Jacobian, then multiply" baselines
// of the jvp and vjp families, vectorized with Articulus's own Pack type so the baseline is
// one somebody would actually ship (a naive scalar triple loop would flatter the matrix-free
// products). Matrices are row-major nv x nv; a batch stacks them robot by robot (entry
// (row, column) of robot r at (r * nv + row) * nv + column).

#include <articulus/simd.hpp>

#include <cstddef>

namespace articulus::benchmarks
{

    // y = M x for one robot, vectorized across each row's columns.
    template <class T> void simd_matvec(const T* M, const T* x, T* y, int nv)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using Pack = articulus::simd::Pack<T, width>;
        for (int row = 0; row < nv; ++row) {
            const T* row_values = M + static_cast<std::size_t>(row) * static_cast<std::size_t>(nv);
            Pack accumulator(T(0));
            int column = 0;
            for (; column + width <= nv; column += width) {
                accumulator += Pack::load(row_values + column) * Pack::load(x + column);
            }
            T sum = articulus::simd::reduce_sum(accumulator);
            for (; column < nv; ++column) {
                sum += row_values[column] * x[column];
            }
            y[row] = sum;
        }
    }

    // y = M x for every robot, each robot's block as simd_matvec.
    template <class T> void batched_matvec(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        const std::size_t n = static_cast<std::size_t>(nv);
        for (int robot = 0; robot < batch_size; ++robot) {
            simd_matvec(M + robot * n * n, x + robot * n, y + robot * n, nv);
        }
    }

    // y = M^T x for one robot, as one AXPY per row so the inner loop still vectorizes.
    template <class T> void simd_matvec_transpose(const T* M, const T* x, T* y, int nv)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using Pack = articulus::simd::Pack<T, width>;
        for (int column = 0; column < nv; ++column) {
            y[column] = T(0);
        }
        for (int row = 0; row < nv; ++row) {
            const T* row_values = M + static_cast<std::size_t>(row) * static_cast<std::size_t>(nv);
            const Pack scale(x[row]);
            int column = 0;
            for (; column + width <= nv; column += width) {
                (Pack::load(y + column) + Pack::load(row_values + column) * scale)
                    .store(y + column);
            }
            for (; column < nv; ++column) {
                y[column] += row_values[column] * x[row];
            }
        }
    }

    // y = M^T x for every robot, each robot's block as simd_matvec_transpose.
    template <class T>
    void batched_matvec_transpose(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        const std::size_t n = static_cast<std::size_t>(nv);
        for (int robot = 0; robot < batch_size; ++robot) {
            simd_matvec_transpose(M + robot * n * n, x + robot * n, y + robot * n, nv);
        }
    }

} // namespace articulus::benchmarks
