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
#include <articulus/algorithm/simd/rnea_derivatives.hpp>

#include <algorithm>
#include <cstddef>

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

        // Each robot's closed-form solves in its frames: `solve(scratch, robot)` with its matrices
        // gathered.
        template <class T, int Width, class Solve>
        void constraint_dense_robots(Workspace<T, Width>& workspace,
            const ConstraintSettings<T>& settings, ConstraintBatch<T>& d, bool velocity,
            Solve&& solve)
        {
            (void)velocity;
            workspace.parallel_for(static_cast<int>(d.B), [&](int index, int worker) {
                const std::size_t robot = static_cast<std::size_t>(index);
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, true, vectors);
                solve(direct.dense, robot);
            });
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
        const ConstraintResult<T> result
            = constrained_aba(model, workspace, set, q, v, tau, settings, a, lambda, references);
        auto d = detail::constraint_batch(model, workspace, set, q);
        rnea_derivatives(model, workspace, q, v, a, static_cast<const T*>(nullptr),
            ContactForces<T> { &set, lambda }, d.Dq, d.Dv);
        detail::constraint_residual_batch(
            model, workspace, set, settings, q, v, a, references, d, true);
        const std::size_t B = d.B, N = d.N, K = d.K;
        const int n = static_cast<int>(N);
        detail::constraint_dense_robots(
            workspace, settings, d, true, [&](auto& scratch, std::size_t robot) {
                for (int kind = 0; kind < 3; ++kind) {
                    T* da = kind == 0 ? da_dq : kind == 1 ? da_dv : da_dtau;
                    T* dl = kind == 0 ? dlambda_dq : kind == 1 ? dlambda_dv : dlambda_dtau;
                    if (da == nullptr && dl == nullptr) {
                        continue;
                    }
                    if (kind == 2) {
                        scratch.solve.solve(nullptr, T(1), nullptr, T(0), n, scratch.X, scratch.Y);
                    } else {
                        scratch.solve.solve(kind == 0 ? scratch.Dq : scratch.Dv, T(-1),
                            kind == 0 ? scratch.R2q : scratch.R2v, T(-1), n, scratch.X, scratch.Y);
                    }
                    articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                    detail::scatter_rows(da, scratch.X, N * N, B, robot);
                    detail::scatter_rows(dl, scratch.Y, K * N, B, robot);
                }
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
        detail::constraint_dense_robots(
            workspace, settings, d, false, [&](auto& scratch, std::size_t robot) {
                if (dv_plus_dq != nullptr || dimpulse_dq != nullptr) {
                    scratch.solve.solve(
                        scratch.Dq, T(-1), scratch.R2q, T(-1), n, scratch.X, scratch.Y);
                    articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                    detail::scatter_rows(dv_plus_dq, scratch.X, N * N, B, robot);
                    detail::scatter_rows(dimpulse_dq, scratch.Y, K * N, B, robot);
                }
                if (dv_plus_dv != nullptr || dimpulse_dv != nullptr) {
                    std::fill(scratch.Dv, scratch.Dv + N * N, T(0));
                    scratch.solve.solve(
                        scratch.Dv, T(1), scratch.Jc, -scale, n, scratch.X, scratch.Y);
                    for (std::size_t i = 0; i < N; ++i) {
                        scratch.X[i * N + i] += T(1);
                    }
                    articulus::detail::forces_rows_to_coordinates(scratch, n, scratch.Y);
                    detail::scatter_rows(dv_plus_dv, scratch.X, N * N, B, robot);
                    detail::scatter_rows(dimpulse_dv, scratch.Y, K * N, B, robot);
                }
            });
        return result;
    }

} // namespace articulus::simd
