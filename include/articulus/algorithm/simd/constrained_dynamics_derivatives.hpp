#pragma once

// clang-format off
/**
 * @file constrained_dynamics_derivatives.hpp
 * @brief Packed CPU SIMD dense derivatives of the constrained dynamics and of the impulses: see
 * `articulus::constrained_aba_derivatives` and `articulus::impulse_dynamics_derivatives`.
 *
 * Coordinate-major arrays only, as the other dense derivatives: `da_dq[(row * nv + column) * batch_size + robot]`
 * and `dlambda_dq[(row * nv + column) * batch_size + robot]` with `force_dimension()` rows. The derivatives of the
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
            constraint_run<ArrayLayout::coordinate_major>(model, workspace, set, settings, q,
                references, false, [&](auto& context, auto& block, int) {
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
        // base)` with the pack's matrices gathered (contiguous loads of the coordinate-major batch
        // arrays) and factored. A pack whose factors are not exact in every lane (a singular M or
        // G: redundant contacts) goes robot by robot through `robot_solve(scratch, robot)`.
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
            workspace.parallel_for(workspace.packed_batch_size(), [&](int pack, int worker) {
                const int base = pack * Width;
                auto scratch = articulus::detail::constraint_dense_layout(
                    packs + static_cast<std::size_t>(worker) * size, d.model, d.set, settings);
                const auto gather = [&](const T* batch, std::size_t count, P* values) {
                    for (std::size_t i = 0; i < count; ++i) {
                        values[i] = load_dense_lanes<T, Width>(batch, i, B, base);
                    }
                };
                gather(d.M, N * N, scratch.M);
                gather(d.Jc, K * N, scratch.Jc);
                gather(d.frames, 12 * d.count, scratch.frames);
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

        // A pack's rows of a solve (count each) into a coordinate-major batch output when given.
        template <class T, int Width>
        void store_pack_rows(
            T* output, const Pack<T, Width>* values, std::size_t count, int B, int base)
        {
            if (output == nullptr) {
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                store_dense_lanes<T, Width>(values[i], output, i, B, base);
            }
        }

        template <class T>
        void scatter_rows(
            T* output, const T* values, std::size_t count, std::size_t batch, std::size_t robot)
        {
            if (output == nullptr) {
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                output[i * batch + robot] = values[i];
            }
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba_derivatives`, for every robot; any output may be null. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba_derivatives(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
        const T* tau, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da_dq, T* da_dv,
        T* da_dtau, T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr)
    {
        // With the direct solver the primal runs on the same batch: one CRBA for both.
        auto d = detail::constraint_batch(
            model, workspace, set, q, 2 * static_cast<std::size_t>(workspace.batch_size()));
        ConstraintResult<T> result { };
        if (settings.solver == ConstraintSolver::Direct) {
            const int nv = model.nv();
            result = detail::direct_run<ArrayLayout::coordinate_major>(model, workspace, set,
                settings, q, references, d, a, lambda,
                [&](auto& context, auto& block, int packed_robot, T* r) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    context.acceleration_output = pack_a;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::constraint_free_dynamics(
                        context, workspace.root_acceleration(packed_robot), settings, r);
                    block.store(pack_a, a, nv);
                });
        } else {
            result = constrained_aba(
                model, workspace, set, q, v, tau, settings, a, lambda, references);
        }
        rnea_derivatives(model, workspace, q, v, a, static_cast<const T*>(nullptr),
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
        detail::constraint_dense_packs(
            workspace, settings, d,
            [&](auto& scratch, int base) {
                solves(scratch, [&](T* da, T* dl, const auto* X, const auto* Y) {
                    detail::store_pack_rows<T, Width>(da, X, N * N, int(B), base);
                    detail::store_pack_rows<T, Width>(dl, Y, K * N, int(B), base);
                });
            },
            [&](auto& scratch, std::size_t robot) {
                solves(scratch, [&](T* da, T* dl, const T* X, const T* Y) {
                    detail::scatter_rows(da, X, N * N, B, robot);
                    detail::scatter_rows(dl, Y, K * N, B, robot);
                });
            });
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
        const ConstraintResult<T> result
            = impulse_dynamics(model, workspace, set, q, v, restitution, settings, v_plus, impulse);
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        const std::size_t N = static_cast<std::size_t>(model.nv());
        const std::size_t K = static_cast<std::size_t>(set.force_dimension());
        auto d = detail::constraint_batch(model, workspace, set, q, 3 * B * N + B * N * N);
        // R1 = M dv_jump - J_c^T Lambda: RNEA at rest with the jump and the impulses, less RNEA
        // at rest alone (its gravity); the velocity derivatives go to Dv as scratch.
        T* jump = d.extra;
        T* w = jump + B * N;
        T* zero = w + B * N;
        T* rest = zero + B * N;
        for (std::size_t i = 0; i < B * N; ++i) {
            jump[i] = v_plus[i] - v[i];
            w[i] = v_plus[i] + restitution * v[i];
            zero[i] = T(0);
        }
        rnea_derivatives(model, workspace, q, zero, jump, static_cast<const T*>(nullptr),
            ContactForces<T> { &set, impulse }, d.Dq, d.Dv);
        rnea_derivatives(model, workspace, q, zero, zero, rest, d.Dv);
        for (std::size_t i = 0; i < B * N * N; ++i) {
            d.Dq[i] -= rest[i];
        }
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
        detail::constraint_dense_packs(
            workspace, settings, d,
            [&](auto& scratch, int base) {
                solves(scratch, [&](T* dx, T* dy, const auto* X, const auto* Y) {
                    detail::store_pack_rows<T, Width>(dx, X, N * N, int(B), base);
                    detail::store_pack_rows<T, Width>(dy, Y, K * N, int(B), base);
                });
            },
            [&](auto& scratch, std::size_t robot) {
                solves(scratch, [&](T* dx, T* dy, const T* X, const T* Y) {
                    detail::scatter_rows(dx, X, N * N, B, robot);
                    detail::scatter_rows(dy, Y, K * N, B, robot);
                });
            });
        return result;
    }

} // namespace articulus::simd
