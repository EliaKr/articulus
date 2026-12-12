#pragma once

// clang-format off
/**
 * @file constrained_dynamics_derivatives.hpp
 * @brief Packed CPU SIMD dense derivatives of the constrained dynamics and of the impulses: see
 * `articulus::constrained_aba_derivatives` and `articulus::impulse_dynamics_derivatives`.
 *
 * Robot-major arrays, as the other dense derivatives: `da_dq[(robot * nv + row) * nv + column]`
 * and `dlambda_dq[(robot * force_dimension() + row) * nv + column]`. The derivatives of the
 * equations come packed (`simd::rnea_derivatives`, `simd::crba`, the residual's walk with the contacts' frames'
 * Jacobian); each robot's mass matrix is then factored on the tree's sparsity and the closed-form solve runs robot by
 * robot on the worker threads.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/detail/constraint_dense.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/detail/pack_dense.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace articulus::simd
{

    namespace detail
    {

        // dR2/dq and, when wanted, dR2/dv of every robot at (v, a) in the contacts' frames, batch
        // layout like Jc, with J in the frames and the frames' transforms.
        template <class T, int Width>
        void constraint_residual_batch(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q, const T* v,
            const T* a, const T* references, ConstraintBatch<T>& d, bool velocity)
        {
            const int nv = model.nv();
            std::fill(d.R2q, d.R2q + d.B * d.K * d.N, T(0));
            std::fill(d.R2v, d.R2v + d.B * d.K * d.N, T(0));
            begin_frame_pass(d);
            constraint_run(model, workspace, set, settings, q, references, false,
                ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                    context.v_input = block.input(v, nv);
                    context.a_input = block.input(a, nv);
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::forward_accelerations(
                        context, SpatialMotion<Pack<T, Width>> { });
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    articulus::detail::algorithm_core::constraint_residual_derivatives(
                        context, settings, d.R2q, velocity ? d.R2v : nullptr, d.Jc);
                    articulus::detail::algorithm_core::store_constraint_frames(context, d.frames);
                });
        }

        // The closed-form solves in the frames, a pack of robots at a time: `pack_solve(scratch,
        // base)` with the pack's matrices gathered from the robot-major batch arrays and
        // factored. A pack whose factors are not exact in every lane (a singular M or G:
        // redundant contacts) goes robot by robot through `robot_solve(scratch, robot)`.
        template <class T, int Width, class PackSolve, class RobotSolve>
        void constraint_dense_packs(Workspace<T, Width>& workspace,
            const ConstraintSettings<T>& settings, ConstraintBatch<T>& d, PackSolve&& pack_solve,
            RobotSolve&& robot_solve)
        {
            using P = Pack<T, Width>;
            const int B = static_cast<int>(d.B);
            const std::size_t N = d.N, K = d.K;
            const std::size_t size = articulus::detail::constraint_dense_size<P>(
                static_cast<int>(N), static_cast<int>(K), static_cast<int>(d.count));
            P* packs = workspace.constraint_packs(
                size * static_cast<std::size_t>(workspace.thread_count()));
            workspace.parallel_for_dynamic(
                workspace.packed_batch_size(), [&](int pack, int worker) {
                    const int base = pack * Width;
                    auto scratch = articulus::detail::constraint_dense_layout(
                        packs + static_cast<std::size_t>(worker) * size, d.model, d.set, settings);
                    // The dense arrays robot-major, the frames lane-wise.
                    const auto gather = [&](const T* batch, std::size_t count, P* values) {
                        for (std::size_t i = 0; i < count; ++i) {
                            values[i] = load_dense_robots<T, Width>(batch, i, count, B, base);
                        }
                    };
                    gather(d.M, N * N, scratch.M);
                    gather(d.Jc, K * N, scratch.Jc);
                    for (std::size_t i = 0; i < 12 * d.count; ++i) {
                        scratch.frames[i] = load_dense_lanes<T, Width>(d.frames, i, B, base);
                    }
                    gather(d.Dq, N * N, scratch.Dq);
                    gather(d.Dv, N * N, scratch.Dv);
                    gather(d.R2q, K * N, scratch.R2q);
                    gather(d.R2v, K * N, scratch.R2v);
                    scratch.solve.prepare();
                    if (!scratch.solve.fallback) {
                        pack_solve(scratch, base);
                        return;
                    }
                    for (int lane = 0; lane < Width && base + lane < B; ++lane) {
                        const std::size_t robot = static_cast<std::size_t>(base + lane);
                        T* vectors = nullptr;
                        auto direct = constraint_robot(d, settings, worker, robot, true, vectors);
                        robot_solve(direct.dense, robot);
                    }
                });
        }

        // A pack's rows of a solve (count each) into a robot-major batch output when given.
        template <class T, int Width>
        void store_pack_rows(
            T* output, const Pack<T, Width>* values, std::size_t count, int B, int base)
        {
            if (output == nullptr) {
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                store_dense_robots<T, Width>(values[i], output, i, count, B, base);
            }
        }

        template <class T>
        void scatter_rows(T* output, const T* values, std::size_t count, std::size_t robot)
        {
            if (output == nullptr) {
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                output[robot * count + i] = values[i];
            }
        }

        // For any robot in `d` whose Delassus matrix is rank-deficient, add the null-space
        // derivative T_c^-T (I - P_f) (d(J_f u)/dq - (d T_c^T / dq) lambda*) into `dlambda_dq`.
        template <class T, int Width>
        void add_redundant_derivatives_batch(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            ConstraintBatch<T>& d, const T* lambda, T* dlambda_dq)
        {
            if (dlambda_dq == nullptr || d.B == 0 || d.K == 0) {
                return;
            }
            const int nv = model.nv();
            const std::size_t B = d.B, N = d.N, K = d.K;
            T* u_buf = d.Dq;
            std::fill_n(u_buf, B * N, T(0));
            workspace.parallel_for_dynamic(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                if (!articulus::detail::direct_singular(direct)) {
                    return;
                }
                gather(lambda, K, robot, vectors);
                articulus::detail::direct_multiplier_lift(direct, vectors, vectors + K);
                scatter(u_buf, N, robot, vectors + K);
            });
            std::fill(d.R2q, d.R2q + B * K * N, T(0));
            constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                false, ConstraintExternal<T> { }, [&](auto& context, auto& block, int) {
                    const T* pack_u = block.input(u_buf, nv);
                    articulus::detail::algorithm_core::redundant_multiplier_local_derivatives(
                        context, pack_u, lambda, d.R2q);
                });
            workspace.parallel_for_dynamic(static_cast<int>(B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                if (!articulus::detail::direct_singular(direct)) {
                    return;
                }
                const T* col_major = d.R2q + robot * K * N;
                T* row_major = direct.dense.solve.r;
                for (std::size_t row = 0; row < K; ++row) {
                    for (std::size_t col = 0; col < N; ++col) {
                        row_major[row * N + col] = col_major[col * K + row];
                    }
                }
                T* dst = dlambda_dq + robot * K * N;
                articulus::detail::direct_combine_range_and_nullspace(direct, dst, row_major, nv);
            });
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_derivatives`, for every robot; any output may be null. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_derivatives(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da_dq, T* da_dv,
        T* da_dtau, T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr,
        const T* external_forces = nullptr)
    {
        const detail::ConstraintExternal<T> external { external_forces };
        // With the direct solver the primal runs on the same batch: one CRBA for both.
        auto d = detail::constraint_batch(
            model, workspace, set, q, 2 * static_cast<std::size_t>(workspace.batch_size()));
        const std::size_t bm = d.B * d.K;
        const bool recursive_warm
            = settings.solver == ConstraintSolver::Recursive && settings.warm_start;
        T* guess_buf = workspace.constraint_values(3, static_cast<int>(d.K));
        T* delta_buf = workspace.constraint_values(4, static_cast<int>(d.K));
        if (recursive_warm) {
            std::copy(lambda, lambda + bm, guess_buf);
        }
        ConstraintResult<T> result { };
        if (settings.solver == ConstraintSolver::Direct) {
            result = detail::direct_constrained_aba(
                model, workspace, set, q, v, tau, settings, a, lambda, references, external, d);
        } else {
            result = constrained_aba(
                model, workspace, set, q, v, tau, settings, a, lambda, references, external_forces);
        }
        rnea_derivatives(model, workspace, q, v, a, external_forces,
            ContactForces<T> { &set, lambda }, d.Dq, d.Dv);
        detail::constraint_residual_batch(
            model, workspace, set, settings, q, v, a, references, d, true);
        const std::size_t B = d.B, N = d.N, K = d.K;
        const int n = static_cast<int>(N);
        // The three inputs' solves on one scratch (a pack's or a robot's); `store(kind, X, Y)`.
        const auto solves = [&](auto& scratch, auto&& store) {
            using V = std::remove_pointer_t<decltype(scratch.X)>;
            for (int kind = 0; kind < 3; ++kind) {
                T* da = kind == 0 ? da_dq : kind == 1 ? da_dv : da_dtau;
                T* dl = kind == 0 ? dlambda_dq : kind == 1 ? dlambda_dv : dlambda_dtau;
                if (da == nullptr && dl == nullptr) {
                    continue;
                }
                if (kind == 2) {
                    scratch.solve.solve(
                        nullptr, V(T(1)), nullptr, V(T(0)), n, scratch.X, scratch.Y);
                } else {
                    scratch.solve.solve(kind == 0 ? scratch.Dq : scratch.Dv, V(T(-1)),
                        kind == 0 ? scratch.R2q : scratch.R2v, V(T(-1)), n, scratch.X, scratch.Y);
                }
                articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                store(da, dl, scratch.X, scratch.Y);
            }
        };
        std::atomic<bool> any_singular { false };
        detail::constraint_dense_packs(
            workspace, settings, d,
            [&](auto& scratch, int base) {
                solves(scratch, [&](T* da, T* dl, const auto* X, const auto* Y) {
                    detail::store_pack_rows<T, Width>(da, X, N * N, int(B), base);
                    detail::store_pack_rows<T, Width>(dl, Y, K * N, int(B), base);
                });
            },
            [&](auto& scratch, std::size_t robot) {
                if (dlambda_dq != nullptr && (scratch.solve.refine || scratch.solve.pseudo)) {
                    any_singular.store(true, std::memory_order_relaxed);
                }
                solves(scratch, [&](T* da, T* dl, const T* X, const T* Y) {
                    detail::scatter_rows(da, X, N * N, robot);
                    detail::scatter_rows(dl, Y, K * N, robot);
                });
            });
        if (any_singular.load(std::memory_order_relaxed)) {
            const T* delta_lambda = lambda;
            if (recursive_warm) {
                for (std::size_t i = 0; i < bm; ++i) {
                    delta_buf[i] = lambda[i] - guess_buf[i];
                }
                delta_lambda = delta_buf;
            }
            detail::add_redundant_derivatives_batch(
                model, workspace, set, settings, q, d, delta_lambda, dlambda_dq);
        }
        return result;
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics_derivatives`, for every robot; any output may be null. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics_derivatives(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        T restitution, const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus_dq,
        T* dv_plus_dv, T* dimpulse_dq, T* dimpulse_dv)
    {
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t N = static_cast<std::size_t>(model.nv());
        const std::size_t K = static_cast<std::size_t>(set.force_dimension());
        workspace.reserve_constraints(set.size(), static_cast<int>(K));
        const bool recursive_warm
            = settings.solver == ConstraintSolver::Recursive && settings.warm_start;
        T* guess_buf = workspace.constraint_values(3, static_cast<int>(K));
        T* delta_buf = workspace.constraint_values(4, static_cast<int>(K));
        if (recursive_warm) {
            std::copy(impulse, impulse + B * K, guess_buf);
        }
        const ConstraintResult<T> result
            = impulse_dynamics(model, workspace, set, q, v, restitution, settings, v_plus, impulse);
        auto d = detail::constraint_batch(model, workspace, set, q, 3 * B * N);
        // R1 = M dv_jump - J_c^T Lambda: RNEA at rest without gravity, with the jump and the
        // impulses.
        T* jump = d.extra;
        T* w = jump + B * N;
        T* zero = w + B * N;
        for (std::size_t i = 0; i < B * N; ++i) {
            jump[i] = v_plus[i] - v[i];
            w[i] = v_plus[i] + restitution * v[i];
            zero[i] = T(0);
        }
        const ContactForces<T> impulses { &set, impulse };
        detail::rnea_derivatives_impl<false, true>(model, workspace, q, zero, jump,
            static_cast<const T*>(nullptr), d.Dq, static_cast<T*>(nullptr), &impulses);
        // R2 = J_c (dv_jump + (1 + e) v): the contact accelerations at rest with a = w.
        const ConstraintSettings<T> plain { };
        detail::constraint_residual_batch(
            model, workspace, set, plain, q, zero, w, static_cast<const T*>(nullptr), d, false);
        const int n = static_cast<int>(N);
        const T scale = T(1) + restitution;
        // Both inputs' solves on one scratch (a pack's or a robot's); `store(X_out, Y_out, X, Y)`.
        const auto solves = [&](auto& scratch, auto&& store) {
            using V = std::remove_pointer_t<decltype(scratch.X)>;
            if (dv_plus_dq != nullptr || dimpulse_dq != nullptr) {
                scratch.solve.solve(
                    scratch.Dq, V(T(-1)), scratch.R2q, V(T(-1)), n, scratch.X, scratch.Y);
                articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                store(dv_plus_dq, dimpulse_dq, scratch.X, scratch.Y);
            }
            if (dv_plus_dv != nullptr || dimpulse_dv != nullptr) {
                // R1 does not depend on v: B1 is zero.
                scratch.solve.solve(
                    nullptr, V(T(0)), scratch.Jc, V(-scale), n, scratch.X, scratch.Y);
                for (std::size_t i = 0; i < N; ++i) {
                    scratch.X[i * N + i] += V(T(1));
                }
                articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                store(dv_plus_dv, dimpulse_dv, scratch.X, scratch.Y);
            }
        };
        std::atomic<bool> any_singular { false };
        detail::constraint_dense_packs(
            workspace, settings, d,
            [&](auto& scratch, int base) {
                solves(scratch, [&](T* dx, T* dy, const auto* X, const auto* Y) {
                    detail::store_pack_rows<T, Width>(dx, X, N * N, int(B), base);
                    detail::store_pack_rows<T, Width>(dy, Y, K * N, int(B), base);
                });
            },
            [&](auto& scratch, std::size_t robot) {
                if (dimpulse_dq != nullptr && (scratch.solve.refine || scratch.solve.pseudo)) {
                    any_singular.store(true, std::memory_order_relaxed);
                }
                solves(scratch, [&](T* dx, T* dy, const T* X, const T* Y) {
                    detail::scatter_rows(dx, X, N * N, robot);
                    detail::scatter_rows(dy, Y, K * N, robot);
                });
            });
        if (any_singular.load(std::memory_order_relaxed)) {
            const T* delta_impulse = impulse;
            if (recursive_warm) {
                for (std::size_t i = 0; i < B * K; ++i) {
                    delta_buf[i] = impulse[i] - guess_buf[i];
                }
                delta_impulse = delta_buf;
            }
            detail::add_redundant_derivatives_batch(
                model, workspace, set, settings, q, d, delta_impulse, dimpulse_dq);
        }
        return result;
    }

} // namespace articulus::simd
