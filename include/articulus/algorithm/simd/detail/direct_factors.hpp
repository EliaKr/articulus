#pragma once

// Compact kept dense factors of every SIMD group for the direct constraint solver: tree-sparse M
// factor, Jc, frames, Cholesky factor (or pivoted/pseudo G_kept in a separate tail region touched
// only by fallback packs). Shared between the kept-factor VJP path (constrained_factors.hpp) and
// the single-factorization direct JVP path (constrained_dynamics_jvp.hpp).

#include <articulus/algorithm/detail/direct_kept.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace articulus::simd::detail
{

    // Compact kept dense factors of every SIMD group for the direct solver, in caller-owned
    // Pack<T, Width>-aligned storage. The active region holds [flags, M_factor, Jc, frames,
    // factor] per group; a separate G_kept tail region is touched only by fallback (singular)
    // packs so nonsingular packs never fault or pollute caches with unused G_kept entries.
    template <class T, int Width> struct DirectFactors
    {
        using pack_type = Pack<T, Width>;

        int n { };
        int m { };
        int count { };
        int groups { };
        std::size_t m_entries { };
        std::size_t jc_entries { };
        std::size_t tri_entries { };
        std::size_t frame_entries { };
        std::size_t active_packs { };
        pack_type* storage { nullptr };

        DirectFactors(const Model<T>& model, const ContactSet<T>& set,
            const Workspace<T, Width>& workspace, pack_type* data) :
            n(model.nv()),
            m(set.force_dimension()),
            count(set.size()),
            groups(workspace.packed_batch_size()),
            m_entries(articulus::detail::tree_factor_entries(model.coordinate_parent().data(), n)),
            jc_entries(static_cast<std::size_t>(n) * static_cast<std::size_t>(m)),
            tri_entries(static_cast<std::size_t>(m) * (static_cast<std::size_t>(m) + 1) / 2),
            frame_entries(12 * static_cast<std::size_t>(count)),
            active_packs(1 + m_entries + jc_entries + frame_entries + tri_entries),
            storage(data)
        { }

        static std::size_t packs_per_group(const Model<T>& model, const ContactSet<T>& set)
        {
            const int n = model.nv();
            const std::size_t m = static_cast<std::size_t>(set.force_dimension());
            const std::size_t m_entries
                = articulus::detail::tree_factor_entries(model.coordinate_parent().data(), n);
            const std::size_t jc_entries = static_cast<std::size_t>(n) * m;
            const std::size_t tri_entries = m * (m + 1) / 2;
            const std::size_t frame_entries = 12 * static_cast<std::size_t>(set.size());
            return 1 + m_entries + jc_entries + frame_entries + 2 * tri_entries;
        }

        static std::size_t packs(
            const Model<T>& model, const ContactSet<T>& set, const Workspace<T, Width>& workspace)
        {
            return static_cast<std::size_t>(workspace.packed_batch_size())
                * packs_per_group(model, set);
        }

        pack_type* active_group(int pack) const
        {
            return storage + static_cast<std::size_t>(pack) * active_packs;
        }

        T* g_tail_group(int pack) const
        {
            return reinterpret_cast<T*>(storage + static_cast<std::size_t>(groups) * active_packs
                + static_cast<std::size_t>(pack) * tri_entries);
        }
    };

    template <class T, int Width>
    void store_direct_pack_factors(
        const articulus::detail::ConstraintDenseScratch<Pack<T, Width>>& scratch,
        const DirectFactors<T, Width>& kept, int pack)
    {
        using P = Pack<T, Width>;
        P* dst = kept.active_group(pack);
        dst[0] = P(T(0));
        std::size_t off = 1;
        const int n = kept.n, m = kept.m;
        const std::int32_t* parent = scratch.solve.parent;
        for (int i = 0; i < n; ++i) {
            for (int j = i; j >= 0; j = parent[j]) {
                dst[off++] = scratch.M[i * n + j];
            }
        }
        for (std::size_t i = 0; i < kept.jc_entries; ++i) {
            dst[off++] = scratch.Jc[i];
        }
        for (std::size_t i = 0; i < kept.frame_entries; ++i) {
            dst[off++] = scratch.frames[i];
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                dst[off++] = scratch.solve.factor[i * m + j];
            }
        }
    }

    template <class T, int Width>
    void store_direct_robot_factors(const articulus::detail::ConstraintDenseScratch<T>& scratch,
        const DirectFactors<T, Width>& kept, int pack, int lane)
    {
        T* base = reinterpret_cast<T*>(kept.active_group(pack));
        const auto& s = scratch.solve;
        const int flags = 1 | (s.failed ? 2 : 0) | (s.refine ? 4 : 0) | (s.pseudo ? 8 : 0);
        base[lane] = T(flags);
        if (s.failed) {
            return;
        }
        const std::size_t per_lane = kept.active_packs - 1;
        T* dst = base + Width + static_cast<std::size_t>(lane) * per_lane;
        std::size_t off = 0;
        const int n = kept.n, m = kept.m;
        const std::int32_t* parent = s.parent;
        for (int i = 0; i < n; ++i) {
            for (int j = i; j >= 0; j = parent[j]) {
                dst[off++] = scratch.M[i * n + j];
            }
        }
        for (std::size_t i = 0; i < kept.jc_entries; ++i) {
            dst[off++] = scratch.Jc[i];
        }
        for (std::size_t i = 0; i < kept.frame_entries; ++i) {
            dst[off++] = scratch.frames[i];
        }
        if (!s.pseudo) {
            std::size_t k = off;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= i; ++j) {
                    dst[k++] = s.factor[i * m + j];
                }
            }
        }
        if (s.refine || s.pseudo) {
            T* g_dst = kept.g_tail_group(pack) + static_cast<std::size_t>(lane) * kept.tri_entries;
            std::size_t k = 0;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= i; ++j) {
                    g_dst[k++] = s.G_kept[i * m + j];
                }
            }
        }
    }

    // Whether any SIMD group in `kept` fell back to per-robot scalar factors (singular M or G).
    template <class T, int Width>
    bool direct_factors_have_fallback(const DirectFactors<T, Width>& kept)
    {
        for (int pack = 0; pack < kept.groups; ++pack) {
            const T* flag_scalars = reinterpret_cast<const T*>(kept.active_group(pack));
            if (static_cast<int>(flag_scalars[0]) & 1) {
                return true;
            }
        }
        return false;
    }

    // Load robot `(pack, lane)` from a fallback group of `kept` into per-worker scalar scratch
    // `own` (`constraint_dense_size<T>` values).
    template <class T, int Width>
    articulus::detail::ConstraintDirect<T> load_direct_robot_from_factors(
        const DirectFactors<T, Width>& kept, const ModelView<T>& mview,
        const ContactSetView<T>& cview, const ConstraintSettings<T>& settings, int pack, int lane,
        T* own)
    {
        const int nv = kept.n, m = kept.m;
        const std::int32_t* parent = mview.coordinate_parent;
        const T* flag_scalars = reinterpret_cast<const T*>(kept.active_group(pack));
        const int flags = static_cast<int>(flag_scalars[lane]);
        auto scratch = articulus::detail::constraint_dense_layout(own, mview, cview, settings);
        scratch.solve.failed = (flags & 2) != 0;
        scratch.solve.refine = (flags & 4) != 0;
        scratch.solve.pseudo = (flags & 8) != 0;
        scratch.solve.decomposed = false;
        scratch.solve.fallback = false;
        if (!scratch.solve.failed) {
            const std::size_t per_lane = kept.active_packs - 1;
            const T* rsrc = flag_scalars + Width + static_cast<std::size_t>(lane) * per_lane;
            std::size_t off = 0;
            for (int i = 0; i < nv; ++i) {
                for (int j = i; j >= 0; j = parent[j]) {
                    scratch.M[i * nv + j] = rsrc[off++];
                }
            }
            scratch.Jc = const_cast<T*>(rsrc + off);
            scratch.solve.Jc = scratch.Jc;
            off += kept.jc_entries;
            scratch.frames = const_cast<T*>(rsrc + off);
            off += kept.frame_entries;
            if (!scratch.solve.pseudo) {
                std::size_t k = off;
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        scratch.solve.factor[i * m + j] = rsrc[k++];
                    }
                }
            }
            if (scratch.solve.refine || scratch.solve.pseudo) {
                const T* g_src = kept.g_tail_group(pack)
                    + static_cast<std::size_t>(lane) * kept.tri_entries;
                std::size_t k = 0;
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        const T value = g_src[k++];
                        scratch.solve.G_kept[i * m + j] = value;
                        scratch.solve.G_kept[j * m + i] = value;
                    }
                }
            }
        }
        return { scratch, nv, m };
    }

    // Solve K (x, y) = (b1, scale_b2 * b2) from kept dense factors (no CRBA, no frames/J pass, no
    // factorization; `kept` is never mutated). When `scalar_scratch` is provided (e.g., `d.workers`
    // while `kept` itself lives inside `d.extra`), `workspace.constraint_dense` is not resized.
    template <class T, int Width>
    void direct_solve_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const ConstraintSettings<T>& settings,
        const DirectFactors<T, Width>& kept, const T* b1, const T* b2, T scale_b2, bool project,
        T* x_out, bool add_x, T* y_out, T scale_y, T* scalar_scratch = nullptr)
    {
        using P = Pack<T, Width>;
        const int nv = model.nv(), m = set.force_dimension(), count = set.size();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t N = static_cast<std::size_t>(nv), K = static_cast<std::size_t>(m);
        const std::size_t dense_size = articulus::detail::constraint_dense_size<T>(nv, m, count);
        const std::size_t stride = dense_size + 2 * N + 2 * K;
        const std::size_t workers = static_cast<std::size_t>(workspace.thread_count());
        if (scalar_scratch == nullptr) {
            scalar_scratch = workspace.constraint_dense(workers * stride).data();
        }
        const std::size_t p_dense = articulus::detail::constraint_dense_size<P>(nv, m, count);
        const std::size_t p_stride = p_dense + 2 * N + 2 * K;
        P* packs = workspace.constraint_packs(workers * p_stride);
        const ModelView<T> mview = model.view();
        const ContactSetView<T> cview = set.view();
        const std::int32_t* parent = mview.coordinate_parent;

        workspace.parallel_for_dynamic(workspace.packed_batch_size(), [&](int pack, int worker) {
            const int base = pack * Width;
            const P* src = kept.active_group(pack);
            const T* flag_scalars = reinterpret_cast<const T*>(src);
            if (static_cast<int>(flag_scalars[0]) & 1) {
                const std::size_t per_lane = kept.active_packs - 1;
                for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                    const std::size_t robot = static_cast<std::size_t>(base + lane);
                    const int flags = static_cast<int>(flag_scalars[lane]);
                    T* own = scalar_scratch + static_cast<std::size_t>(worker) * stride;
                    auto scratch
                        = articulus::detail::constraint_dense_layout(own, mview, cview, settings);
                    scratch.solve.failed = (flags & 2) != 0;
                    scratch.solve.refine = (flags & 4) != 0;
                    scratch.solve.pseudo = (flags & 8) != 0;
                    scratch.solve.decomposed = false;
                    scratch.solve.fallback = false;
                    if (!scratch.solve.failed) {
                        const T* rsrc
                            = flag_scalars + Width + static_cast<std::size_t>(lane) * per_lane;
                        std::size_t off = 0;
                        for (int i = 0; i < nv; ++i) {
                            for (int j = i; j >= 0; j = parent[j]) {
                                scratch.M[i * nv + j] = rsrc[off++];
                            }
                        }
                        scratch.Jc = const_cast<T*>(rsrc + off);
                        scratch.solve.Jc = scratch.Jc;
                        off += kept.jc_entries;
                        scratch.frames = const_cast<T*>(rsrc + off);
                        off += kept.frame_entries;
                        if (!scratch.solve.pseudo) {
                            std::size_t k = off;
                            for (int i = 0; i < m; ++i) {
                                for (int j = 0; j <= i; ++j) {
                                    scratch.solve.factor[i * m + j] = rsrc[k++];
                                }
                            }
                        }
                        if (scratch.solve.refine || scratch.solve.pseudo) {
                            const T* g_src = kept.g_tail_group(pack)
                                + static_cast<std::size_t>(lane) * kept.tri_entries;
                            std::size_t k = 0;
                            for (int i = 0; i < m; ++i) {
                                for (int j = 0; j <= i; ++j) {
                                    const T value = g_src[k++];
                                    scratch.solve.G_kept[i * m + j] = value;
                                    scratch.solve.G_kept[j * m + i] = value;
                                }
                            }
                        }
                    }
                    articulus::detail::ConstraintDirect<T> direct { scratch, nv, m };
                    T* vectors = own + dense_size;
                    T* v1 = vectors;
                    T* v2 = v1 + N;
                    T* x = v2 + K;
                    T* y = x + N;
                    gather(b1, N, robot, v1);
                    gather(b2, K, robot, v2, scale_b2);
                    if (project && articulus::detail::direct_singular(direct)) {
                        articulus::detail::direct_project_cotangent(direct, v2, v2);
                    }
                    articulus::detail::direct_solve(direct, b1 != nullptr ? v1 : nullptr, v2, x, y);
                    if (scale_y != T(1)) {
                        for (std::size_t c = 0; c < K; ++c) {
                            y[c] *= scale_y;
                        }
                    }
                    scatter(x_out, N, robot, x, add_x);
                    scatter(y_out, K, robot, y);
                }
                return;
            }
            P* own = packs + static_cast<std::size_t>(worker) * p_stride;
            auto scratch = articulus::detail::constraint_dense_layout(own, mview, cview, settings);
            std::size_t off = 1;
            for (int i = 0; i < nv; ++i) {
                for (int j = i; j >= 0; j = parent[j]) {
                    scratch.M[i * nv + j] = src[off++];
                }
            }
            scratch.Jc = const_cast<P*>(src + off);
            scratch.solve.Jc = scratch.Jc;
            off += kept.jc_entries;
            scratch.frames = const_cast<P*>(src + off);
            off += kept.frame_entries;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= i; ++j) {
                    scratch.solve.factor[i * m + j] = src[off++];
                }
            }
            articulus::detail::ConstraintDirect<P> direct { scratch, nv, m };
            P* vectors = own + p_dense;
            P* v1 = vectors;
            P* v2 = v1 + N;
            P* x = v2 + K;
            P* y = x + N;
            for (std::size_t i = 0; i < N; ++i) {
                v1[i] = gather_pack<T, Width>(b1, i, N, B, base);
            }
            for (std::size_t c = 0; c < K; ++c) {
                v2[c] = gather_pack<T, Width>(b2, c, K, B, base, scale_b2);
            }
            articulus::detail::direct_solve(direct, b1 != nullptr ? v1 : nullptr, v2, x, y);
            for (std::size_t i = 0; i < N; ++i) {
                scatter_pack(x_out, i, N, B, base, x[i], add_x);
            }
            const P sy(scale_y);
            for (std::size_t c = 0; c < K; ++c) {
                scatter_pack(y_out, c, K, B, base, scale_y == T(1) ? y[c] : y[c] * sy);
            }
        });
    }

    template <class T, int Width, class Free>
    ConstraintResult<T> direct_run_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set,
        const ConstraintSettings<T>& settings, const T* q, const T* references,
        const ConstraintExternal<T>& external, ConstraintBatch<T>& d, DirectFactors<T, Width>& kept,
        T* out_x, bool add_x, T* kept_x, T* forces, Free&& free)
    {
        const std::size_t B = d.B, N = d.N, K = d.K;
        T* r = workspace.constraint_values(2, set.force_dimension());
        begin_frame_pass(d);
        constraint_run(model, workspace, set, settings, q, references, false, external,
            [&](auto& context, auto& block, int packed_robot) {
                free(context, block, packed_robot, r);
                constraint_frame_pass(context, d);
            });
        T* status = d.extra;
        Pack<T, Width>* packs = reserve_constraint_packs(d, workspace);
        workspace.parallel_for_dynamic(workspace.packed_batch_size(), [&](int pack, int worker) {
            using P = Pack<T, Width>;
            const int base = pack * Width;
            P* vectors = nullptr;
            auto direct = constraint_pack(d, settings, packs, worker, base, vectors);
            if (direct.dense.solve.fallback) {
                for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                    const std::size_t robot = static_cast<std::size_t>(base + lane);
                    T* svec = nullptr;
                    auto rdir = constraint_robot(d, settings, worker, robot, false, svec);
                    store_direct_robot_factors(rdir.dense, kept, pack, lane);
                    T* b2 = svec;
                    T* x = b2 + K;
                    T* y = x + N;
                    gather(r, K, robot, b2, T(-1));
                    status[2 * robot] = T(articulus::detail::direct_solve(
                        rdir, static_cast<const T*>(nullptr), b2, x, y));
                    for (std::size_t c = 0; c < K; ++c) {
                        b2[c] = -b2[c];
                    }
                    status[2 * robot + 1] = articulus::detail::direct_residual(rdir, x, b2);
                    if (kept_x != nullptr) {
                        scatter(kept_x, N, robot, x, false);
                    }
                    scatter(out_x, N, robot, x, add_x);
                    scatter(forces, K, robot, y);
                }
                return;
            }
            store_direct_pack_factors(direct.dense, kept, pack);
            P* b2 = vectors;
            P* x = b2 + K;
            P* y = x + N;
            for (std::size_t c = 0; c < K; ++c) {
                b2[c] = gather_pack<T, Width>(r, c, K, B, base, T(-1));
            }
            const int iterations
                = articulus::detail::direct_solve(direct, static_cast<const P*>(nullptr), b2, x, y);
            articulus::detail::negate_values(b2, static_cast<int>(K));
            const P residual = articulus::detail::direct_residual(direct, x, b2);
            if (kept_x != nullptr) {
                for (std::size_t i = 0; i < N; ++i) {
                    scatter_pack(kept_x, i, N, B, base, x[i], false);
                }
            }
            for (std::size_t i = 0; i < N; ++i) {
                scatter_pack(out_x, i, N, B, base, x[i], add_x);
            }
            for (std::size_t c = 0; c < K; ++c) {
                scatter_pack(forces, c, K, B, base, y[c]);
            }
            for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                status[2 * (base + lane)] = T(iterations);
                status[2 * (base + lane) + 1] = residual.lane(lane);
            }
        });
        ConstraintResult<T> result { };
        for (std::size_t robot = 0; robot < B; ++robot) {
            result.iterations = std::max(result.iterations, int(status[2 * robot]));
            result.residual = worst_residual(result.residual, status[2 * robot + 1]);
        }
        return result;
    }

} // namespace articulus::simd::detail
