// Small helpers shared by the C++ tutorial programs, so that each tutorial can print and check its
// results in one line, like its Python twin does with NumPy. They are not part of Articulus.
#pragma once

#include <articulus/articulus.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace tutorial
{
    using Vector = std::vector<double>;

    inline int failures = 0;

    // y = A x, for a row-major A with x.size() columns (dense derivatives, mass matrices).
    inline Vector times(const Vector& A, const Vector& x)
    {
        const std::size_t columns = x.size(), rows = A.size() / columns;
        Vector y(rows, 0.0);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < columns; ++column) {
                y[row] += A[row * columns + column] * x[column];
            }
        }
        return y;
    }

    // y = A x, for a column-major A with x.size() columns (Jacobians: A[rows * column + row]).
    inline Vector times_columns(const Vector& A, const Vector& x)
    {
        const std::size_t columns = x.size(), rows = A.size() / columns;
        Vector y(rows, 0.0);
        for (std::size_t column = 0; column < columns; ++column) {
            for (std::size_t row = 0; row < rows; ++row) {
                y[row] += A[rows * column + row] * x[column];
            }
        }
        return y;
    }

    // y = A^T x, for a row-major A with x.size() rows.
    inline Vector transpose_times(const Vector& A, const Vector& x)
    {
        const std::size_t rows = x.size(), columns = A.size() / rows;
        Vector y(columns, 0.0);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < columns; ++column) {
                y[column] += A[row * columns + column] * x[row];
            }
        }
        return y;
    }

    // C = A B, for square row-major matrices.
    inline Vector matmul(const Vector& A, const Vector& B)
    {
        const std::size_t n = static_cast<std::size_t>(std::lround(std::sqrt(A.size())));
        Vector C(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t j = 0; j < n; ++j) {
                    C[i * n + j] += A[i * n + k] * B[k * n + j];
                }
            }
        }
        return C;
    }

    inline double dot(const Vector& a, const Vector& b)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    // A spatial motion as six numbers, (angular, linear), the layout of a Jacobian's rows.
    inline Vector to_vector(const articulus::SpatialMotion<double>& motion)
    {
        return { motion.angular.x, motion.angular.y, motion.angular.z, motion.linear.x,
            motion.linear.y, motion.linear.z };
    }

    // |a - b| <= atol + rtol |b|, like numpy.isclose and numpy.allclose.
    inline bool isclose(double a, double b, double rtol = 1e-5, double atol = 1e-8)
    {
        return std::fabs(a - b) <= atol + rtol * std::fabs(b);
    }

    inline bool allclose(const Vector& a, const Vector& b, double rtol = 1e-5, double atol = 1e-8)
    {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!isclose(a[i], b[i], rtol, atol)) {
                return false;
            }
        }
        return true;
    }

    // Prints "label: True" or "label: False" and counts the failures for exit_code().
    inline void check(const char* label, bool ok)
    {
        std::printf("%s: %s\n", label, ok ? "True" : "False");
        failures += ok ? 0 : 1;
    }

    inline void print(const char* label, const articulus::Vec3<double>& x)
    {
        std::printf("%s (%.4f, %.4f, %.4f)\n", label, x.x, x.y, x.z);
    }

    inline void print(const char* label, const Vector& x)
    {
        std::printf("%s [", label);
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::printf(i == 0 ? "%.4f" : ", %.4f", x[i]);
        }
        std::printf("]\n");
    }

    inline int exit_code() { return failures == 0 ? 0 : 1; }
}
