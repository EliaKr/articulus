#pragma once

// Compact kept state of the Direct constraint solver (algorithm/detail/constraint_dense.hpp).
//
// After ConstraintDenseSolve::prepare(), direct_solve() and direct_project_cotangent() read only:
//   - M's L^T D L factor on its tree sparsity (tree_factor_entries(parent, n) values),
//   - J_c in the contacts' frames (n * m values),
//   - the contacts' frame transforms (12 * count values),
//   - the lower triangle of the Delassus Cholesky factor (m * (m + 1) / 2 values, when !pseudo),
//   - the lower triangle of the symmetric Delassus matrix G_kept (m * (m + 1) / 2 values, only
//     when refine || pseudo; never read or written for nonsingular contacts),
//   - the solver flags (failed, refine, pseudo).
//
// Nothing else from prepare() (Ut, basis, work, upper triangles, scratch vectors) is kept.
// On CUDA the per-robot factor entries are stored field-major (entry * batch + env) so warps
// coalesce, followed by the robot-major solution `a` (or velocity jump for impulses) at `a(kept)`.

#include <articulus/algorithm/detail/constraint_dense.hpp>

#include <cstddef>
#include <cstdint>

namespace articulus::detail
{

    // Number of tree-sparse entries in M's L^T D L factor: (i, i) and (i, j) for every ancestor j
    // of coordinate i. Equals n * (n + 1) / 2 for mimic models (whose coordinate_parent is the
    // chain i - 1).
    inline ARTICULUS_HD std::size_t tree_factor_entries(const std::int32_t* parent, int n)
    {
        std::size_t count = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = i; j >= 0; j = parent[j]) {
                ++count;
            }
        }
        return count;
    }

    // Layout of the kept dense factors and primal solution (`a` or velocity jump) for a batch of
    // robots, matching AbaFactorLayout's convention (`a(kept)` at the end, robot-major).
    template <class T> struct DirectFactorLayout
    {
        int n { };
        int m { };
        int count { };
        int batch { };
        std::size_t m_entries { };
        std::size_t jc_entries { };
        std::size_t tri_entries { };
        std::size_t frame_entries { };

        ARTICULUS_HD std::size_t per_robot_factors() const
        {
            return 1 + m_entries + jc_entries + frame_entries + 2 * tri_entries;
        }

        ARTICULUS_HD std::size_t per_robot_entries() const
        {
            return per_robot_factors() + static_cast<std::size_t>(n);
        }

        ARTICULUS_HD std::size_t entries() const
        {
            return per_robot_entries() * static_cast<std::size_t>(batch);
        }

        ARTICULUS_HD T* a(T* kept) const
        {
            return kept + per_robot_factors() * static_cast<std::size_t>(batch);
        }

        ARTICULUS_HD const T* a(const T* kept) const
        {
            return kept + per_robot_factors() * static_cast<std::size_t>(batch);
        }
    };

    template <class T>
    inline ARTICULUS_HD DirectFactorLayout<T> make_direct_factor_layout(
        const std::int32_t* parent, int n, int m, int count, int batch)
    {
        const std::size_t N = static_cast<std::size_t>(n);
        const std::size_t K = static_cast<std::size_t>(m);
        DirectFactorLayout<T> layout { };
        layout.n = n;
        layout.m = m;
        layout.count = count;
        layout.batch = batch;
        layout.m_entries = tree_factor_entries(parent, n);
        layout.jc_entries = N * K;
        layout.tri_entries = K * (K + 1) / 2;
        layout.frame_entries = 12 * static_cast<std::size_t>(count);
        return layout;
    }

    // Store (Store == true) or load (Store == false) robot `env`'s prepared dense factors between
    // `scratch` and the field-major (SoA) `kept` array. On load, `scratch` has already been laid
    // out by constraint_dense_layout().
    template <bool Store, class T>
    inline ARTICULUS_HD void copy_direct_factors_soa(
        ConstraintDenseScratch<T>& scratch, const DirectFactorLayout<T>& layout, T* kept, int env)
    {
        const std::size_t B = static_cast<std::size_t>(layout.batch);
        const auto at = [&](std::size_t index) -> T& { return kept[index * B + env]; };
        auto& solve = scratch.solve;

        if constexpr (Store) {
            const int flags
                = (solve.failed ? 1 : 0) | (solve.refine ? 2 : 0) | (solve.pseudo ? 4 : 0);
            at(0) = T(flags);
            if (solve.failed) {
                return;
            }
        } else {
            const int flags = static_cast<int>(at(0));
            solve.failed = (flags & 1) != 0;
            solve.refine = (flags & 2) != 0;
            solve.pseudo = (flags & 4) != 0;
            solve.decomposed = false;
            solve.fallback = false;
            if (solve.failed) {
                return;
            }
        }

        std::size_t offset = 1;
        const int n = layout.n;
        const int m = layout.m;
        const std::int32_t* parent = solve.parent;

        // M factor (tree-sparse lower triangle + diagonal).
        for (int i = 0; i < n; ++i) {
            for (int j = i; j >= 0; j = parent[j]) {
                if constexpr (Store) {
                    at(offset++) = scratch.M[i * n + j];
                } else {
                    scratch.M[i * n + j] = at(offset++);
                }
            }
        }

        // Jc (n x m, frame coordinates).
        for (std::size_t i = 0; i < layout.jc_entries; ++i) {
            if constexpr (Store) {
                at(offset++) = scratch.Jc[i];
            } else {
                scratch.Jc[i] = at(offset++);
            }
        }

        // Contact frame transforms (12 * count).
        for (std::size_t i = 0; i < layout.frame_entries; ++i) {
            if constexpr (Store) {
                at(offset++) = scratch.frames[i];
            } else {
                scratch.frames[i] = at(offset++);
            }
        }

        // Cholesky factor of G (or G + mu I), lower triangle; unused when pseudo.
        if (!solve.pseudo) {
            std::size_t k = offset;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= i; ++j) {
                    if constexpr (Store) {
                        at(k++) = solve.factor[i * m + j];
                    } else {
                        solve.factor[i * m + j] = at(k++);
                    }
                }
            }
        }
        offset += layout.tri_entries;

        // Symmetric G_kept (lower triangle), touched only when refine || pseudo.
        if (solve.refine || solve.pseudo) {
            std::size_t k = offset;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= i; ++j) {
                    if constexpr (Store) {
                        at(k++) = solve.G_kept[i * m + j];
                    } else {
                        const T value = at(k++);
                        solve.G_kept[i * m + j] = value;
                        solve.G_kept[j * m + i] = value;
                    }
                }
            }
        }
    }

} // namespace articulus::detail
