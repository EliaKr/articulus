#pragma once

#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/workspace.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

// Reduction of a mimic model to the plain tree algorithm, used by
// mass_matrix_inverse.
//
// With q = G y + b (G constant, one row per tree coordinate, kappa in the mimic
// rows) the constrained inverse mass matrix is (G^T M G)^{-1}. Rather than
// forming G, the plain tree algorithm runs with every mimic joint promoted to
// a coordinate (Workspace::mimic holds the expanded state) and the constraints
// K a = 0, with one row K_i = e_m - kappa e_s per mimic joint, are imposed
// through their multipliers (see mass_matrix_inverse.hpp). Everything below is
// the small (nm x nm) part of that projection.
namespace articulus::detail
{

    template <class T> struct MimicPair
    {
        int mimic; // tree coordinate of the mimic joint
        int source; // tree coordinate of its independent source
        T multiplier;
    };

    template <class T> MimicPair<T> mimic_pair(const ModelView<T>& model, int index)
    {
        const int body = model.mimic_bodies[index];
        return { model.tree_v_index[body], model.tree_v_index[model.mimic_source[body]],
            model.mimic_multiplier[body] };
    }

    // Tree-layout q from the public q: independent joints are copied, mimic
    // joints get kappa q_s + beta.
    template <class T> void mimic_expand_positions(const ModelView<T>& model, const T* q, T* tree_q)
    {
        for (int body = 0; body < model.njoints; ++body) {
            if (is_mimic(model, body)) {
                tree_q[model.tree_q_index[body]] = mimic_position(model, body, q);
            } else if (model.q_index[body] >= 0) {
                for (int c = 0; c < model.joint_nq[body]; ++c) {
                    tree_q[model.tree_q_index[body] + c] = q[model.q_index[body] + c];
                }
            }
        }
    }

    // In-place lower Cholesky factorization of the row-major n x n matrix.
    // Returns false if it is not (clearly) positive definite.
    template <class T> bool small_cholesky(T* a, int n)
    {
        for (int j = 0; j < n; ++j) {
            T diagonal = a[j * n + j];
            for (int k = 0; k < j; ++k) {
                diagonal -= a[j * n + k] * a[j * n + k];
            }
            if (!(diagonal > T(0)) || !std::isfinite(diagonal)) {
                return false;
            }
            const T root = std::sqrt(diagonal);
            a[j * n + j] = root;
            for (int i = j + 1; i < n; ++i) {
                T value = a[i * n + j];
                for (int k = 0; k < j; ++k) {
                    value -= a[i * n + k] * a[j * n + k];
                }
                a[i * n + j] = value / root;
            }
        }
        return true;
    }

    // Solves (L L^T) x = b in place, with L from small_cholesky.
    template <class T> void small_cholesky_solve(const T* l, int n, T* b)
    {
        for (int i = 0; i < n; ++i) {
            T value = b[i];
            for (int k = 0; k < i; ++k) {
                value -= l[i * n + k] * b[k];
            }
            b[i] = value / l[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            T value = b[i];
            for (int k = i + 1; k < n; ++k) {
                value -= l[k * n + i] * b[k];
            }
            b[i] = value / l[i * n + i];
        }
    }

    template <class T> void fill_nan(T* data, std::size_t count)
    {
        for (std::size_t i = 0; i < count; ++i) {
            data[i] = std::numeric_limits<T>::quiet_NaN();
        }
    }

} // namespace articulus::detail
