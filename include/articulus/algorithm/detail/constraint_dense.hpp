#pragma once

#include <articulus/algorithm/detail/tree_factor.hpp>
#include <articulus/config.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/model/contacts.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/transform.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// The constrained system K (x, y) = (b1, b2), K = [M -J^T; J 0], solved in closed form for many
// right-hand sides at once, in the contacts' frames (J = J_f, the frames' Jacobian, so that least
// norm is that of the frame forces, as in the iteration of the constrained dynamics).
//
// M comes from CRBA, factored in place as L^T D L on the tree's sparsity (tree_factor.hpp), and
// the Delassus matrix is G = U D^-1 U^T with U = J L^-1, which follows each contact's path to the
// root. Then
//
//   x0 = M^-1 B1      Y = G^-1 (B2 - J x0)      X = x0 + M^-1 J^T Y
//
// each M^-1 one sparse solve. G is factored exactly when it is clearly positive definite; otherwise
// (redundant contacts) with the proximal term mu I, and the solve refined,
// (G + mu I) Y_k+1 = R + mu Y_k, which converges to the least-norm Y as the iteration of the
// constrained dynamics does; with mu = 0 by its pseudo-inverse, Y = G^+ R. project() takes
// values onto the range of G. Both use an orthonormal basis Q of that range (from a pivoted
// Cholesky of G) and the factor of Q^T G Q.
//
// The contacts' coordinates differ from their frames by T_c, block-diagonal per contact: a rotation
// for points and for Local or LocalWorldAligned wrenches, the world transform for a World wrench.
// constraint_frame_map applies T, T^-1 or T^-T to contact-sized columns, from each frame's world
// transform (12 values per contact: its rotation E row by row, then r).
namespace articulus::detail
{

    // Which map of the contacts' coordinates constraint_frame_map applies.
    enum class ConstraintMap
    {
        // T^-1: a residual in the coordinates into the frames.
        motion_from_coordinates,
        // T: a frame residual into the coordinates.
        motion_to_coordinates,
        // T^-T: frame forces into the coordinates.
        force_to_coordinates,
        // T^T: forces in the coordinates into the frames.
        force_from_coordinates,
    };

    template <class T>
    ARTICULUS_HD SpatialTransform<T> load_constraint_frame(const T* transforms, int contact)
    {
        const T* values = transforms + 12 * contact;
        SpatialTransform<T> W { };
        for (int k = 0; k < 9; ++k) {
            W.E.v[k] = values[k];
        }
        W.r = Vec3<T> { values[9], values[10], values[11] };
        return W;
    }

    template <class T>
    ARTICULUS_HD void store_constraint_frame(
        T* transforms, int contact, const SpatialTransform<T>& W)
    {
        T* values = transforms + 12 * contact;
        for (int k = 0; k < 9; ++k) {
            values[k] = W.E.v[k];
        }
        values[9] = W.r[0];
        values[10] = W.r[1];
        values[11] = W.r[2];
    }

    // One contact's values (entry i at block[i * stride]) through T, T^-1 or T^-T, from its
    // frame's transform W; not for Local contacts, whose maps are the identity.
    template <class T>
    ARTICULUS_HD void constraint_block_map(const SpatialTransform<T>& W, bool point,
        ReferenceFrame coordinates, ConstraintMap map, T* block, int stride)
    {
        const auto at = [&](int entry) -> T& { return block[entry * stride]; };
        SpatialMotion<T> value { };
        if (point) {
            value.linear = Vec3<T> { at(0), at(1), at(2) };
        } else {
            value.angular = Vec3<T> { at(0), at(1), at(2) };
            value.linear = Vec3<T> { at(3), at(4), at(5) };
        }
        if (coordinates == ReferenceFrame::LocalWorldAligned || point) {
            // A rotation: a point's World coordinates are its world axes, as LWA's.
            const Mat3<T> R = (map == ConstraintMap::motion_from_coordinates
                                  || map == ConstraintMap::force_from_coordinates)
                ? W.E
                : W.E.transpose();
            value = { R * value.angular, R * value.linear };
        } else if (map == ConstraintMap::motion_from_coordinates) {
            value = W.apply_motion(value);
        } else if (map == ConstraintMap::motion_to_coordinates) {
            value = W.apply_motion_to_parent(value);
        } else if (map == ConstraintMap::force_to_coordinates) {
            const auto force
                = W.apply_force_to_parent(SpatialForce<T> { value.angular, value.linear });
            value = { force.torque, force.force };
        } else {
            value = { W.E * (value.angular - W.r.cross(value.linear)), W.E * value.linear };
        }
        if (point) {
            for (int k = 0; k < 3; ++k) {
                at(k) = value.linear[k];
            }
        } else {
            for (int k = 0; k < 3; ++k) {
                at(k) = value.angular[k];
                at(3 + k) = value.linear[k];
            }
        }
    }

    // X (the contacts' values in rows, row-major m x N) through T, T^-1 or T^-T column by
    // column, contact by contact; Local contacts are left as they are. N = 1 maps one vector.
    template <class S, class T>
    ARTICULUS_HD void constraint_frame_map(
        const ContactSetView<S>& set, const T* transforms, ConstraintMap map, T* X, int N = 1)
    {
        for (int contact = 0; contact < set.count; ++contact) {
            const ReferenceFrame coordinates = set.coordinates(contact);
            if (coordinates == ReferenceFrame::Local) {
                continue;
            }
            const SpatialTransform<T> W = load_constraint_frame(transforms, contact);
            const bool point = set.is_point(contact);
            T* block = X + set.offset[contact] * N;
            for (int column = 0; column < N; ++column) {
                constraint_block_map(W, point, coordinates, map, block + column, N);
            }
        }
    }

    template <class T> struct ConstraintDenseSolve
    {
        int n { };
        int m { };
        const std::int32_t* parent { };
        // M (row-major n x n) on input to prepare(), then its factor L^T D L in place; J in the
        // frames, column-major m x n (J[column * m + row]), which is row-major n x m.
        T* M { };
        const T* Jc { };
        // Scratch: U^T = L^-T J^T (n x m), G, its factor, a basis of its range and a work matrix
        // (m x m), coefficients (m), two n x n blocks and three m x n.
        T* Ut { };
        T* G_kept { };
        T* factor { };
        T* basis { };
        T* work { };
        T* coefficients { };
        T* t { };
        T* Z { };
        T* r { };
        T* y { };
        T* z { };
        T mu { };
        int max_iterations { };
        T tolerance { };
        bool refine { };
        // G is singular and mu is 0: the solve is by the pseudo-inverse.
        bool pseudo { };
        bool decomposed { };
        // The numerical rank of G, set by decompose().
        int rank { };
        // M was not positive definite: every solve gives NaN.
        bool failed { };
        // A SIMD pack (T a pack type) has a lane with a singular M or G: the exact factors do not
        // hold for the whole pack, and its robots go through the scalar solve one by one.
        bool fallback { };
        static constexpr bool lanes = !std::is_arithmetic_v<T>;
        using scalar = typename dense_scalar<T>::type;
        // The proximal refinements of the last solve, after its first (0 for the exact
        // factorization).
        int iterations { };

        // An orthonormal basis of the range of G (the first `rank` columns of `basis`), and the
        // factor of H = Q^T G Q (r x r, in `work`). The range comes from a pivoted Cholesky of G
        // (each step takes the largest remaining pivot and stops at the roundoff floor of the
        // exact factorization), its columns orthonormalized by modified Gram-Schmidt, twice.
        ARTICULUS_HD void decompose()
        {
            if (decomposed) {
                return;
            }
            // The residual S = G - sum of l l^T in `work`, the columns l in `basis`.
            T largest { };
            for (int i = 0; i < m * m; ++i) {
                work[i] = G_kept[i];
            }
            for (int i = 0; i < m; ++i) {
                largest = work[i * m + i] > largest ? work[i * m + i] : largest;
            }
            const T floor = largest * T(m) * math::constants<T>::epsilon * T(100);
            rank = 0;
            while (rank < m) {
                int pivot = -1;
                T best = floor;
                for (int i = 0; i < m; ++i) {
                    if (work[i * m + i] > best) {
                        best = work[i * m + i];
                        pivot = i;
                    }
                }
                if (pivot < 0) {
                    break;
                }
                T* l = basis + rank * m;
                const T inverse = T(1) / math::sqrt(best);
                for (int i = 0; i < m; ++i) {
                    l[i] = work[i * m + pivot] * inverse;
                }
                for (int i = 0; i < m; ++i) {
                    for (int k = 0; k < m; ++k) {
                        work[i * m + k] -= l[i] * l[k];
                    }
                }
                ++rank;
            }
            for (int pass = 0; pass < 2; ++pass) {
                int kept = 0;
                for (int c = 0; c < rank; ++c) {
                    const T* src = basis + c * m;
                    T* q = basis + kept * m;
                    T initial_norm { };
                    for (int i = 0; i < m; ++i) {
                        q[i] = src[i];
                        initial_norm += q[i] * q[i];
                    }
                    for (int previous = 0; previous < kept; ++previous) {
                        const T* other = basis + previous * m;
                        T dot { };
                        for (int i = 0; i < m; ++i) {
                            dot += other[i] * q[i];
                        }
                        for (int i = 0; i < m; ++i) {
                            q[i] -= dot * other[i];
                        }
                    }
                    T norm { };
                    for (int i = 0; i < m; ++i) {
                        norm += q[i] * q[i];
                    }
                    const T min_norm = initial_norm * math::constants<T>::epsilon * T(100);
                    if (!(norm > min_norm)) {
                        continue;
                    }
                    const T inverse = T(1) / math::sqrt(norm);
                    for (int i = 0; i < m; ++i) {
                        q[i] *= inverse;
                    }
                    ++kept;
                }
                rank = kept;
            }
            // H = Q^T G Q, lower and row-major, then its Cholesky factor in place.
            for (int a = 0; a < rank; ++a) {
                for (int k = 0; k < m; ++k) {
                    T value { };
                    for (int i = 0; i < m; ++i) {
                        value += G_kept[k * m + i] * basis[a * m + i];
                    }
                    z[k] = value;
                }
                for (int b = 0; b <= a; ++b) {
                    T value { };
                    for (int k = 0; k < m; ++k) {
                        value += basis[b * m + k] * z[k];
                    }
                    work[a * rank + b] = value;
                }
            }
            for (int j = 0; j < rank; ++j) {
                T diagonal = work[j * rank + j];
                for (int k = 0; k < j; ++k) {
                    diagonal -= work[j * rank + k] * work[j * rank + k];
                }
                if (!(diagonal > T(0))) {
                    rank = j;
                    break;
                }
                diagonal = math::sqrt(diagonal);
                work[j * rank + j] = diagonal;
                for (int i = j + 1; i < rank; ++i) {
                    T value = work[i * rank + j];
                    for (int k = 0; k < j; ++k) {
                        value -= work[i * rank + k] * work[j * rank + k];
                    }
                    work[i * rank + j] = value / diagonal;
                }
            }
            decomposed = true;
        }

        // values (m x N, row-major) onto the range of G, Q Q^T values, or (`invert`)
        // G^+ values = Q H^-1 Q^T values.
        ARTICULUS_HD void range_apply(T* values, int N, bool invert)
        {
            decompose();
            T* c = coefficients;
            for (int column = 0; column < N; ++column) {
                for (int a = 0; a < rank; ++a) {
                    T value { };
                    for (int k = 0; k < m; ++k) {
                        value += basis[a * m + k] * values[k * N + column];
                    }
                    c[a] = value;
                }
                if (invert) {
                    for (int a = 0; a < rank; ++a) {
                        T value = c[a];
                        for (int k = 0; k < a; ++k) {
                            value -= work[a * rank + k] * c[k];
                        }
                        c[a] = value / work[a * rank + a];
                    }
                    for (int a = rank - 1; a >= 0; --a) {
                        T value = c[a];
                        for (int k = a + 1; k < rank; ++k) {
                            value -= work[k * rank + a] * c[k];
                        }
                        c[a] = value / work[a * rank + a];
                    }
                }
                for (int k = 0; k < m; ++k) {
                    T value { };
                    for (int a = 0; a < rank; ++a) {
                        value += basis[a * m + k] * c[a];
                    }
                    values[k * N + column] = value;
                }
            }
        }

        ARTICULUS_HD void project(T* values, int N) { range_apply(values, N, false); }

        ARTICULUS_HD void pseudo_solve(T* values, int N) { range_apply(values, N, true); }

        // Whether the last solve's frame-space Schur RHS `r` (column 0, length m) lies in
        // range(G_f) within `tol * sqrt(1 + ||r||^2)`. Only meaningful for scalar singular G_f
        // (`refine || pseudo`) after `solve(..., N = 1, ...)`.
        ARTICULUS_HD bool is_compatible(T tol)
        {
            if constexpr (lanes) {
                return true;
            } else {
                if (failed || m == 0 || (!refine && !pseudo)) {
                    return !failed;
                }
                decompose();
                T norm_sq { };
                for (int c = 0; c < m; ++c) {
                    z[c] = r[c];
                    norm_sq += r[c] * r[c];
                }
                project(z, 1);
                T null_sq { };
                for (int c = 0; c < m; ++c) {
                    const T diff = r[c] - z[c];
                    null_sq += diff * diff;
                }
                const T eps_floor = T(100) * T(m) * math::constants<T>::epsilon;
                const T eff_tol = tol > eps_floor ? tol : eps_floor;
                return null_sq <= eff_tol * eff_tol * (T(1) + norm_sq);
            }
        }

        ARTICULUS_HD static std::size_t scratch_size(int n, int m)
        {
            const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
            return N * K + 4 * K * K + K + 2 * N * N + 3 * K * N;
        }

        ARTICULUS_HD void attach(T* scratch)
        {
            const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
            Ut = scratch;
            G_kept = Ut + N * K;
            factor = G_kept + K * K;
            basis = factor + K * K;
            work = basis + K * K;
            coefficients = work + K * K;
            t = coefficients + K;
            Z = t + N * N;
            r = Z + N * N;
            y = r + K * N;
            z = y + K * N;
        }

        // In place, lower and row-major; false at a pivot that is not clearly positive.
        ARTICULUS_HD bool cholesky(T floor)
        {
            for (int j = 0; j < m; ++j) {
                T diagonal = factor[j * m + j];
                for (int k = 0; k < j; ++k) {
                    diagonal -= factor[j * m + k] * factor[j * m + k];
                }
                if (!dense_greater(diagonal, floor)) {
                    return false;
                }
                diagonal = dense_sqrt(diagonal);
                factor[j * m + j] = diagonal;
                for (int i = j + 1; i < m; ++i) {
                    T value = factor[i * m + j];
                    for (int k = 0; k < j; ++k) {
                        value -= factor[i * m + k] * factor[j * m + k];
                    }
                    factor[i * m + j] = value / diagonal;
                }
            }
            return true;
        }

        ARTICULUS_HD void factor_from_kept(T shift)
        {
            for (int i = 0; i < m * m; ++i) {
                factor[i] = G_kept[i];
            }
            for (int a = 0; a < m; ++a) {
                factor[a * m + a] += shift;
            }
        }

        // The factor of M, G = U D^-1 U^T, and the factor of G: exact, or with mu (`refine`), or
        // with mu = 0 its pseudo-inverse (`pseudo`); with `factorize` false only G. Returns G
        // itself through `G` when given.
        ARTICULUS_HD void prepare(T* G = nullptr, bool factorize = true)
        {
            decomposed = false;
            pseudo = false;
            refine = false;
            fallback = false;
            failed = !tree_factor(M, parent, n);
            if constexpr (lanes) {
                if (failed) {
                    fallback = true;
                    return;
                }
            } else if (failed) {
                if (G != nullptr) {
                    const T nan = std::numeric_limits<T>::quiet_NaN();
                    for (int i = 0; i < m * m; ++i) {
                        G[i] = nan;
                    }
                }
                return;
            }
            const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
            for (std::size_t i = 0; i < count; ++i) {
                Ut[i] = Jc[i];
            }
            tree_solve_lt(M, parent, n, Ut, m);
            for (int a = 0; a < m * m; ++a) {
                G_kept[a] = T(0);
            }
            for (int i = 0; i < n; ++i) {
                const T* row = Ut + i * m;
                const T inverse = T(1) / M[i * n + i];
                for (int a = 0; a < m; ++a) {
                    const T scaled = row[a] * inverse;
                    if (dense_zero(scaled)) {
                        continue;
                    }
                    T* target = G_kept + a * m;
                    for (int b = 0; b <= a; ++b) {
                        target[b] += scaled * row[b];
                    }
                }
            }
            T largest { };
            for (int a = 0; a < m; ++a) {
                for (int b = 0; b < a; ++b) {
                    G_kept[b * m + a] = G_kept[a * m + b];
                }
                largest = dense_max(G_kept[a * m + a], largest);
            }
            if (G != nullptr) {
                for (int i = 0; i < m * m; ++i) {
                    G[i] = G_kept[i];
                }
            }
            if (!factorize) {
                return;
            }
            // Singular is the numerical rank of decompose(): pivots below the roundoff of the
            // largest.
            factor_from_kept(T(0));
            refine = !cholesky(
                largest * T(scalar(m) * math::constants<scalar>::epsilon * scalar(100)));
            if constexpr (lanes) {
                fallback = refine;
                return;
            } else if (refine) {
                if (!(mu > T(0))) {
                    refine = false;
                    pseudo = true;
                    return;
                }
                factor_from_kept(mu);
                if (!cholesky(T(0))) {
                    refine = false;
                    pseudo = true;
                }
            }
        }

        // values (m x N, row-major) = factor^-1 values.
        ARTICULUS_HD void factor_solve(T* values, int N) const
        {
            for (int i = 0; i < m; ++i) {
                T* row = values + i * N;
                for (int k = 0; k < i; ++k) {
                    const T l = factor[i * m + k];
                    if (dense_zero(l)) {
                        continue;
                    }
                    const T* other = values + k * N;
                    for (int column = 0; column < N; ++column) {
                        row[column] -= l * other[column];
                    }
                }
                const T inverse = T(1) / factor[i * m + i];
                for (int column = 0; column < N; ++column) {
                    row[column] *= inverse;
                }
            }
            for (int i = m - 1; i >= 0; --i) {
                T* row = values + i * N;
                for (int k = i + 1; k < m; ++k) {
                    const T l = factor[k * m + i];
                    if (dense_zero(l)) {
                        continue;
                    }
                    const T* other = values + k * N;
                    for (int column = 0; column < N; ++column) {
                        row[column] -= l * other[column];
                    }
                }
                const T inverse = T(1) / factor[i * m + i];
                for (int column = 0; column < N; ++column) {
                    row[column] *= inverse;
                }
            }
        }

        // Y (m x N) = G^-1 R, R in r, by the factor, the pseudo-inverse or the refinements.
        ARTICULUS_HD void delassus_solve(int N, T* Y)
        {
            const int size = m * N;
            iterations = 0;
            if constexpr (lanes) {
                // A pack only solves with an exact factor (prepare sets fallback otherwise).
                for (int i = 0; i < size; ++i) {
                    Y[i] = r[i];
                }
                factor_solve(Y, N);
            } else {
                delassus_solve_scalar(N, Y);
            }
        }

        ARTICULUS_HD void delassus_solve_scalar(int N, T* Y)
        {
            const int size = m * N;
            if (pseudo) {
                for (int i = 0; i < size; ++i) {
                    Y[i] = r[i];
                }
                pseudo_solve(Y, N);
                return;
            }
            if (!refine) {
                for (int i = 0; i < size; ++i) {
                    Y[i] = r[i];
                }
                factor_solve(Y, N);
                return;
            }
            for (int i = 0; i < size; ++i) {
                Y[i] = T(0);
            }
            // The refinements stop on the residual R - G Y: once its range part has converged a
            // change-based test would follow the slow growth of the roundoff in the null space of
            // G, by about epsilon / mu per refinement.
            T scale { };
            for (int i = 0; i < size; ++i) {
                scale += r[i] * r[i];
            }
            for (int iteration = 0; iteration <= max_iterations; ++iteration) {
                for (int i = 0; i < size; ++i) {
                    z[i] = r[i] + mu * Y[i];
                }
                factor_solve(z, N);
                iterations = iteration;
                for (int i = 0; i < size; ++i) {
                    Y[i] = z[i];
                }
                T residual { };
                for (int c = 0; c < m; ++c) {
                    for (int column = 0; column < N; ++column) {
                        T value = r[c * N + column];
                        for (int k = 0; k < m; ++k) {
                            value -= G_kept[c * m + k] * Y[k * N + column];
                        }
                        residual += value * value;
                    }
                }
                if (residual <= tolerance * tolerance * (T(1) + scale)) {
                    break;
                }
            }
        }

        // X (n x N) and Y (m x N), both row-major, for B1 = s1 * (row-major n x N, or the
        // identity when null, N = n; zero when s1 is 0) and B2 = s2 * (column-major m x N, or zero
        // when null).
        ARTICULUS_HD void solve(const T* B1, T s1, const T* B2, T s2, int N, T* X, T* Y)
        {
            if (failed) {
                if constexpr (!lanes) {
                    const T nan = std::numeric_limits<T>::quiet_NaN();
                    for (int i = 0; i < n * N; ++i) {
                        X[i] = nan;
                    }
                    for (int i = 0; i < m * N; ++i) {
                        Y[i] = nan;
                    }
                }
                return;
            }
            const bool free = !dense_zero(s1);
            for (int i = 0; i < n; ++i) {
                T* row = t + i * N;
                for (int column = 0; column < N; ++column) {
                    row[column] = !free ? T(0)
                        : B1 != nullptr ? s1 * B1[i * N + column]
                                        : (column == i ? T(1) : T(0));
                }
            }
            if (free) {
                tree_solve(M, parent, n, t, N);
            }
            for (int c = 0; c < m; ++c) {
                T* row = r + c * N;
                for (int column = 0; column < N; ++column) {
                    row[column] = B2 != nullptr ? s2 * B2[column * m + c] : T(0);
                }
            }
            for (int i = 0; free && i < n; ++i) {
                const T* base = t + i * N;
                for (int c = 0; c < m; ++c) {
                    const T value = Jc[i * m + c];
                    if (dense_zero(value)) {
                        continue;
                    }
                    T* row = r + c * N;
                    for (int column = 0; column < N; ++column) {
                        row[column] -= value * base[column];
                    }
                }
            }
            delassus_solve(N, Y);
            for (int i = 0; i < n; ++i) {
                T* row = Z + i * N;
                for (int column = 0; column < N; ++column) {
                    row[column] = T(0);
                }
                for (int c = 0; c < m; ++c) {
                    const T value = Jc[i * m + c];
                    if (dense_zero(value)) {
                        continue;
                    }
                    const T* other = Y + c * N;
                    for (int column = 0; column < N; ++column) {
                        row[column] += value * other[column];
                    }
                }
            }
            tree_solve(M, parent, n, Z, N);
            for (int i = 0; i < n * N; ++i) {
                X[i] = t[i] + Z[i];
            }
        }
    };

    // The dense scratch of the direct solver and of the dense derivatives: four n x n matrices
    // (the RNEA derivatives, M and its factor, a solve's X), four m x n (J in the frames, the
    // residual's derivatives in the frames, a solve's Y), the frames' transforms, and the solve's.
    template <class T> struct ConstraintDenseScratch
    {
        T* Dq;
        T* Dv;
        T* M;
        T* X;
        T* Jc;
        T* R2q;
        T* R2v;
        T* Y;
        T* frames;
        ContactSetView<typename dense_scalar<T>::type> set;
        ConstraintDenseSolve<T> solve;
    };

    template <class T> ARTICULUS_HD std::size_t constraint_dense_size(int n, int m, int count)
    {
        const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
        return 4 * N * N + 4 * K * N + 12 * static_cast<std::size_t>(count)
            + ConstraintDenseSolve<T>::scratch_size(n, m);
    }

    // The scratch laid out in `data` (constraint_dense_size values).
    // T is the scalar or a SIMD pack of it (S), whose robots then share the model and the set.
    template <class T, class S, class Settings>
    ARTICULUS_HD ConstraintDenseScratch<T> constraint_dense_layout(
        T* data, const ModelView<S>& model, const ContactSetView<S>& set, const Settings& settings)
    {
        const int n = model.nv, m = set.force_dimension;
        const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
        ConstraintDenseScratch<T> scratch { };
        scratch.Dq = data;
        scratch.Dv = scratch.Dq + N * N;
        scratch.M = scratch.Dv + N * N;
        scratch.X = scratch.M + N * N;
        scratch.Jc = scratch.X + N * N;
        scratch.R2q = scratch.Jc + K * N;
        scratch.R2v = scratch.R2q + K * N;
        scratch.Y = scratch.R2v + K * N;
        scratch.frames = scratch.Y + K * N;
        scratch.set = set;
        auto& solve = scratch.solve;
        solve.n = n;
        solve.m = m;
        solve.parent = model.coordinate_parent;
        solve.M = scratch.M;
        solve.Jc = scratch.Jc;
        solve.mu = T(settings.mu);
        solve.max_iterations = settings.max_iterations;
        solve.tolerance = T(settings.tolerance);
        solve.attach(scratch.frames + 12 * static_cast<std::size_t>(set.count));
        return scratch;
    }

    // The direct solve: the Delassus system of the contacts at q.
    template <class T> struct ConstraintDirect
    {
        ConstraintDenseScratch<T> dense;
        int n, m;
    };

    // x and y of K (x, y) = (b1, b2) (b1 null is zero; b2 and y in the contacts'
    // coordinates), solved in the frames, and the solve's refinements.
    template <class T>
    ARTICULUS_HD int direct_solve(ConstraintDirect<T>& direct, const T* b1, const T* b2, T* x, T* y)
    {
        const std::size_t N = static_cast<std::size_t>(direct.n);
        auto& dense = direct.dense;
        T* zero = dense.Dq;
        if (b1 == nullptr) {
            for (std::size_t i = 0; i < N; ++i) {
                zero[i] = T(0);
            }
            b1 = zero;
        }
        T* frames = dense.R2q;
        for (int c = 0; c < direct.m; ++c) {
            frames[c] = b2[c];
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_from_coordinates, frames);
        dense.solve.solve(b1, T(1), frames, T(1), 1, dense.X, dense.Y);
        for (std::size_t i = 0; i < N; ++i) {
            x[i] = dense.X[i];
        }
        for (int c = 0; c < direct.m; ++c) {
            y[c] = dense.Y[c];
        }
        constraint_frame_map(dense.set, dense.frames, ConstraintMap::force_to_coordinates, y);
        return dense.solve.iterations;
    }

    // x and y of K (x, y) = (b1, b2) with b2 in the frames (y in the contacts' coordinates; b1
    // null is zero).
    template <class T>
    ARTICULUS_HD int direct_solve_frames(
        ConstraintDirect<T>& direct, const T* b1, const T* b2, T* x, T* y)
    {
        auto& dense = direct.dense;
        dense.solve.solve(b1, b1 != nullptr ? T(1) : T(0), b2, T(1), 1, x, y);
        constraint_frame_map(dense.set, dense.frames, ConstraintMap::force_to_coordinates, y);
        return dense.solve.iterations;
    }

    // The norm of J x + r in the contacts' coordinates, r in the frames.
    template <class T>
    ARTICULUS_HD T direct_residual_frames(const ConstraintDirect<T>& direct, const T* x, const T* r)
    {
        auto& dense = direct.dense;
        T* values = dense.R2q;
        for (int c = 0; c < direct.m; ++c) {
            values[c] = r[c];
        }
        for (int i = 0; i < direct.n; ++i) {
            for (int c = 0; c < direct.m; ++c) {
                values[c] += dense.Jc[i * direct.m + c] * x[i];
            }
        }
        constraint_frame_map(dense.set, dense.frames, ConstraintMap::motion_to_coordinates, values);
        T norm { };
        for (int c = 0; c < direct.m; ++c) {
            norm += values[c] * values[c];
        }
        return dense_sqrt(norm);
    }

    // The cotangent of forces that are least-norm in the frames, onto what can change them:
    // lambda_bar -> T P T^-1 lambda_bar, P the projection on the range of the frames' Delassus
    // matrix. Only redundant contacts change it.
    template <class T>
    ARTICULUS_HD void direct_project_cotangent(
        ConstraintDirect<T>& direct, const T* given, T* projected)
    {
        auto& dense = direct.dense;
        for (int c = 0; c < direct.m; ++c) {
            projected[c] = given[c];
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_from_coordinates, projected);
        dense.solve.project(projected, 1);
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_to_coordinates, projected);
    }

    // Split a force cotangent `given` (in the contacts' coordinates) into its range projection
    // `projected = T P_f T^-1 given` (coordinates; may alias `given`) and its frame-local
    // null-space residual `eta = (I - P_f) T^-1 given` (frames, length m; must not alias
    // `direct.dense.solve` scratch). Returns true iff `eta` is nonzero.
    template <class T>
    ARTICULUS_HD bool direct_split_cotangent(
        ConstraintDirect<T>& direct, const T* given, T* projected, T* eta)
    {
        auto& dense = direct.dense;
        if (dense.solve.failed || direct.m == 0) {
            for (int c = 0; c < direct.m; ++c) {
                projected[c] = given[c];
                if (eta != nullptr) {
                    eta[c] = T(0);
                }
            }
            return false;
        }
        for (int c = 0; c < direct.m; ++c) {
            projected[c] = given[c];
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_from_coordinates, projected);
        if (eta != nullptr) {
            for (int c = 0; c < direct.m; ++c) {
                eta[c] = projected[c];
            }
        }
        dense.solve.project(projected, 1);
        T norm_sq { };
        if (eta != nullptr) {
            for (int c = 0; c < direct.m; ++c) {
                eta[c] -= projected[c];
                norm_sq += eta[c] * eta[c];
            }
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_to_coordinates, projected);
        return eta != nullptr && norm_sq > T(0);
    }

    // u = M^-1 J_f^T G_f^+ (T^T lambda), length n (satisfies J_f u = P_f lambda_f = lambda_f for
    // frame-local minimum-norm forces). Uses `direct.dense.solve.r` as m-entry scratch.
    template <class T>
    ARTICULUS_HD void direct_multiplier_lift(ConstraintDirect<T>& direct, const T* lambda, T* u)
    {
        auto& dense = direct.dense;
        if (dense.solve.failed || direct.m == 0) {
            for (int i = 0; i < direct.n; ++i) {
                u[i] = T(0);
            }
            return;
        }
        T* alpha = dense.solve.r;
        for (int c = 0; c < direct.m; ++c) {
            alpha[c] = lambda[c];
        }
        constraint_frame_map(dense.set, dense.frames, ConstraintMap::force_from_coordinates, alpha);
        dense.solve.pseudo_solve(alpha, 1);
        for (int i = 0; i < direct.n; ++i) {
            T value { };
            for (int c = 0; c < direct.m; ++c) {
                value += dense.Jc[i * direct.m + c] * alpha[c];
            }
            u[i] = value;
        }
        tree_solve(dense.M, dense.solve.parent, direct.n, u, 1);
    }

    // Combine a minimum-norm multiplier tangent/derivative `dlambda` (in contact coordinates,
    // row-major m x N) with the frame-local null-space term `t_local` (in frames, row-major m x N):
    //   dlambda <- T_c^-T ( P_f (T_c^T dlambda) + (I - P_f) t_local )
    // Projecting `dlambda` onto range(G_f) before adding the null-space term also removes any
    // O(eps / mu) null-space leakage from proximal refinement. Uses `direct.dense.solve.y` as
    // m x N scratch and mutates `t_local`.
    template <class T>
    ARTICULUS_HD void direct_combine_range_and_nullspace(
        ConstraintDirect<T>& direct, T* dlambda, T* t_local, int N)
    {
        auto& dense = direct.dense;
        if (dense.solve.failed || direct.m == 0 || N == 0) {
            return;
        }
        const int size = direct.m * N;
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::force_from_coordinates, dlambda, N);
        dense.solve.project(dlambda, N);
        T* orig = dense.solve.y;
        for (int i = 0; i < size; ++i) {
            orig[i] = t_local[i];
        }
        dense.solve.project(t_local, N);
        for (int i = 0; i < size; ++i) {
            dlambda[i] += orig[i] - t_local[i];
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::force_to_coordinates, dlambda, N);
    }

    template <class T> ARTICULUS_HD bool direct_singular(const ConstraintDirect<T>& direct)
    {
        return direct.dense.solve.refine || direct.dense.solve.pseudo;
    }

    // The norm of J_c x + r (the contacts' coordinates), r = T rho with rho in the frames.
    template <class T>
    ARTICULUS_HD T direct_residual(const ConstraintDirect<T>& direct, const T* x, const T* r)
    {
        auto& dense = direct.dense;
        T* values = dense.R2q;
        for (int c = 0; c < direct.m; ++c) {
            values[c] = r[c];
        }
        constraint_frame_map(
            dense.set, dense.frames, ConstraintMap::motion_from_coordinates, values);
        for (int i = 0; i < direct.n; ++i) {
            for (int c = 0; c < direct.m; ++c) {
                values[c] += dense.Jc[i * direct.m + c] * x[i];
            }
        }
        constraint_frame_map(dense.set, dense.frames, ConstraintMap::motion_to_coordinates, values);
        T norm { };
        for (int c = 0; c < direct.m; ++c) {
            norm += values[c] * values[c];
        }
        return dense_sqrt(norm);
    }

    template <class T> ARTICULUS_HD void negate_values(T* values, int m)
    {
        for (int c = 0; c < m; ++c) {
            values[c] = -values[c];
        }
    }

    // A row-major m x n matrix of frame forces into the coordinates, in place.
    template <class T>
    ARTICULUS_HD void forces_rows_to_coordinates(
        const ConstraintDenseScratch<T>& scratch, int n, T* matrix)
    {
        constraint_frame_map(
            scratch.set, scratch.frames, ConstraintMap::force_to_coordinates, matrix, n);
    }

} // namespace articulus::detail
