#pragma once

// Dense matrix-vector products for the "build the dense Jacobian, then multiply" baselines
// of the jvp and vjp families, vectorized with Articulus's own Pack type so the baseline is
// one somebody would actually ship (a naive scalar triple loop would flatter the matrix-free
// products). Single-robot matrices are row-major nv x nv; batched ones store entry
// (row, column) of robot r at (row * nv + column) * robots + r.

#include <articulus/simd.hpp>

#include <algorithm>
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

    // y = M x for every robot, vectorized across robots.
    template <class T, int Width>
    void batched_matvec(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        using Pack = articulus::simd::Pack<T, Width>;
        std::fill(y, y + static_cast<std::size_t>(nv) * batch_size, T(0));
        for (int row = 0; row < nv; ++row) {
            T* y_row = y + static_cast<std::size_t>(row) * batch_size;
            for (int column = 0; column < nv; ++column) {
                const T* m_row = M
                    + (static_cast<std::size_t>(row) * nv + column)
                        * static_cast<std::size_t>(batch_size);
                const T* x_row = x + static_cast<std::size_t>(column) * batch_size;
                int base = 0;
                for (; base + Width <= batch_size; base += Width) {
                    (Pack::load(y_row + base) + Pack::load(m_row + base) * Pack::load(x_row + base))
                        .store(y_row + base);
                }
                for (; base < batch_size; ++base) {
                    y_row[base] += m_row[base] * x_row[base];
                }
            }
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

    // y = M^T x for every robot, vectorized across robots.
    template <class T, int Width>
    void batched_matvec_transpose(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        using Pack = articulus::simd::Pack<T, Width>;
        std::fill(y, y + static_cast<std::size_t>(nv) * batch_size, T(0));
        for (int row = 0; row < nv; ++row) {
            const T* x_row = x + static_cast<std::size_t>(row) * batch_size;
            for (int column = 0; column < nv; ++column) {
                T* y_column = y + static_cast<std::size_t>(column) * batch_size;
                const T* m_row = M
                    + (static_cast<std::size_t>(row) * nv + column)
                        * static_cast<std::size_t>(batch_size);
                int base = 0;
                for (; base + Width <= batch_size; base += Width) {
                    (Pack::load(y_column + base)
                        + Pack::load(m_row + base) * Pack::load(x_row + base))
                        .store(y_column + base);
                }
                for (; base < batch_size; ++base) {
                    y_column[base] += m_row[base] * x_row[base];
                }
            }
        }
    }

} // namespace articulus::benchmarks
