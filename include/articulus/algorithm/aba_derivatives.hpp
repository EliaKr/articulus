#pragma once

// clang-format off
/**
 * @file aba_derivatives.hpp
 * @brief Fused analytical derivatives of articulated-body forward dynamics.
 *
 * @guide{math,Part "Analytical derivatives" and Section "Direct inverse mass matrix"}
 */
// clang-format on

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/aba_derivatives.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace articulus
{

    namespace detail
    {

        // out_q = -Minv * dtau_q and out_v = -Minv * dtau_v, exploiting two
        // structural facts: column c of dtau is nonzero only on the rows of
        // the ancestor and subtree coordinates of the body owning c (~27% of
        // entries on the humanoids), and Minv is symmetric, so its column k is
        // its (contiguous) row k. Each output column c is
        //   -sum_k dtau[k][c] * Minv[k][:]
        // over those rows k.
        // This accumulation is hand-vectorized independently on all three backends (here, and
        // in algorithm/simd/aba_derivatives.hpp and src/cuda/derivatives.cu's own
        // negated_sparse_products), not shared through algorithm/detail/core the way the rest
        // of the library's recursions are. That is deliberate, not drift: each backend spends
        // its available vector width on a different axis. Scalar has a genuinely free axis
        // across one robot's nv row dimension and uses it below with raw AVX2/FMA intrinsics.
        // SIMD's Pack<T, Width> has already spent that width covering Width robots, so its
        // "blocking" is register budgeting for scalar accumulators of packed values, not SIMD
        // width; CUDA has neither axis (one robot per thread) and instead unrolls with
        // #pragma unroll over a batch-strided accessor. None of the three forms generalizes to
        // the others without losing the optimization it exists for.
        template <class T>
        void negated_sparse_products(const ModelView<T>& model, const Workspace<T>& workspace,
            const T* Minv, const T* dtau_q, const T* dtau_v, T* out_q, T* out_v)
        {
            const int nv = model.nv;
            const int* ancestor_offset = model.ancestor_column_offset;
            const int* ancestor_columns = model.ancestor_columns;
            const int* subtree_offset = workspace.crba_subtree_column_offset_data();
            const int* subtree_columns = workspace.crba_subtree_columns_data();
            for (int body = 0; body < model.njoints; ++body) {
                const int dimension = model.joint_nv[body];
                const int ancestor_begin = ancestor_offset[body];
                const int ancestor_end = ancestor_offset[body + 1];
                const int subtree_begin = subtree_offset[body] + dimension;
                const int subtree_end = subtree_offset[body + 1];
                for (int c = 0; c < dimension; ++c) {
                    const int column = model.v_index[body] + c;
#if defined(__AVX2__) && defined(__FMA__)
                    if constexpr (std::is_same_v<T, double>) {
                        // 16 result rows at a time, held in 4 vector
                        // accumulators per matrix: each Minv row chunk is
                        // loaded once for both outputs, results stay in
                        // registers over the whole k loop and are stored once.
                        for (int start = 0; start < nv; start += 16) {
                            __m256i mask[4];
                            for (int i = 0; i < 4; ++i) {
                                const int valid = nv - (start + 4 * i);
                                const int lanes = valid < 0 ? 0 : (valid > 4 ? 4 : valid);
                                mask[i] = _mm256_setr_epi64x(lanes > 0 ? -1 : 0, lanes > 1 ? -1 : 0,
                                    lanes > 2 ? -1 : 0, lanes > 3 ? -1 : 0);
                            }
                            __m256d acc_q[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(),
                                _mm256_setzero_pd(), _mm256_setzero_pd() };
                            __m256d acc_v[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(),
                                _mm256_setzero_pd(), _mm256_setzero_pd() };
                            const auto accumulate = [&](int k) {
                                const __m256d value_q
                                    = _mm256_broadcast_sd(dtau_q + k * nv + column);
                                const __m256d value_v
                                    = _mm256_broadcast_sd(dtau_v + k * nv + column);
                                const double* row = Minv + k * nv + start;
                                for (int i = 0; i < 4; ++i) {
                                    const __m256d m = _mm256_maskload_pd(row + 4 * i, mask[i]);
                                    acc_q[i] = _mm256_fmadd_pd(value_q, m, acc_q[i]);
                                    acc_v[i] = _mm256_fmadd_pd(value_v, m, acc_v[i]);
                                }
                            };
                            for (int idx = ancestor_begin; idx < ancestor_end; ++idx) {
                                accumulate(ancestor_columns[idx]);
                            }
                            for (int idx = subtree_begin; idx < subtree_end; ++idx) {
                                accumulate(subtree_columns[idx]);
                            }
                            alignas(32) double result_q[16];
                            alignas(32) double result_v[16];
                            for (int i = 0; i < 4; ++i) {
                                _mm256_store_pd(result_q + 4 * i, acc_q[i]);
                                _mm256_store_pd(result_v + 4 * i, acc_v[i]);
                            }
                            const int count = nv - start < 16 ? nv - start : 16;
                            for (int w = 0; w < count; ++w) {
                                out_q[(start + w) * nv + column] = -result_q[w];
                                out_v[(start + w) * nv + column] = -result_v[w];
                            }
                        }
                        continue;
                    } else if constexpr (std::is_same_v<T, float>) {
                        // Same structure as the double path above, at float width: 32 result
                        // rows at a time (still 4 vector accumulators per matrix, each now
                        // holding 8 floats instead of 4 doubles).
                        for (int start = 0; start < nv; start += 32) {
                            __m256i mask[4];
                            for (int i = 0; i < 4; ++i) {
                                const int valid = nv - (start + 8 * i);
                                const int lanes = valid < 0 ? 0 : (valid > 8 ? 8 : valid);
                                mask[i] = _mm256_setr_epi32(lanes > 0 ? -1 : 0, lanes > 1 ? -1 : 0,
                                    lanes > 2 ? -1 : 0, lanes > 3 ? -1 : 0, lanes > 4 ? -1 : 0,
                                    lanes > 5 ? -1 : 0, lanes > 6 ? -1 : 0, lanes > 7 ? -1 : 0);
                            }
                            __m256 acc_q[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                                _mm256_setzero_ps(), _mm256_setzero_ps() };
                            __m256 acc_v[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                                _mm256_setzero_ps(), _mm256_setzero_ps() };
                            const auto accumulate = [&](int k) {
                                const __m256 value_q
                                    = _mm256_broadcast_ss(dtau_q + k * nv + column);
                                const __m256 value_v
                                    = _mm256_broadcast_ss(dtau_v + k * nv + column);
                                const float* row = Minv + k * nv + start;
                                for (int i = 0; i < 4; ++i) {
                                    const __m256 m = _mm256_maskload_ps(row + 8 * i, mask[i]);
                                    acc_q[i] = _mm256_fmadd_ps(value_q, m, acc_q[i]);
                                    acc_v[i] = _mm256_fmadd_ps(value_v, m, acc_v[i]);
                                }
                            };
                            for (int idx = ancestor_begin; idx < ancestor_end; ++idx) {
                                accumulate(ancestor_columns[idx]);
                            }
                            for (int idx = subtree_begin; idx < subtree_end; ++idx) {
                                accumulate(subtree_columns[idx]);
                            }
                            alignas(32) float result_q[32];
                            alignas(32) float result_v[32];
                            for (int i = 0; i < 4; ++i) {
                                _mm256_store_ps(result_q + 8 * i, acc_q[i]);
                                _mm256_store_ps(result_v + 8 * i, acc_v[i]);
                            }
                            const int count = nv - start < 32 ? nv - start : 32;
                            for (int w = 0; w < count; ++w) {
                                out_q[(start + w) * nv + column] = -result_q[w];
                                out_v[(start + w) * nv + column] = -result_v[w];
                            }
                        }
                        continue;
                    }
#endif
                    for (int r = 0; r < nv; ++r) {
                        out_q[r * nv + column] = T(0);
                        out_v[r * nv + column] = T(0);
                    }
                    const auto accumulate = [&](int k) {
                        const T value_q = dtau_q[k * nv + column];
                        const T value_v = dtau_v[k * nv + column];
                        const T* row = Minv + k * nv;
                        for (int r = 0; r < nv; ++r) {
                            out_q[r * nv + column] -= value_q * row[r];
                            out_v[r * nv + column] -= value_v * row[r];
                        }
                    };
                    for (int idx = ancestor_begin; idx < ancestor_end; ++idx) {
                        accumulate(ancestor_columns[idx]);
                    }
                    for (int idx = subtree_begin; idx < subtree_end; ++idx) {
                        accumulate(subtree_columns[idx]);
                    }
                }
            }
        }

        // ABA derivatives of a model with mimic joints, from the reduced pieces: the
        // constraint-embedding ABA and Minv, and the tree RNEA derivatives projected onto
        // the independent coordinates (d tau_r / dx = G^T (d tau / dx_tree) G at the
        // ABA-consistent acceleration). da/dx = -Minv_r d tau_r / dx. Kinematics are
        // computed once and the cluster ABA's articulated-body quantities are reused by Minv.
        template <class T>
        void aba_derivatives_mimic(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
            const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a_output,
            const ContactForces<T>* contacts = nullptr)
        {
            const int n = model.nv;
            auto& tree = workspace.mimic_tree;
            try {
                workspace.invalidate_body_state();
                compute_dynamics_kinematics(model, q, workspace);
                compute_velocities(model, workspace, v);
                run_aba_mimic(model, workspace, v, tau, external_forces, a_output, contacts);
                // Already known to be the mimic path here, so dispatch to it directly rather
                // than through inverse_mass_matrix_entry's runtime model.nmimic check.
                inverse_mass_matrix_impl<true>(model, workspace, q, ddq_dtau, true);
                rnea_derivatives_mimic(model, workspace, derivatives, q, v, a_output,
                    external_forces, tree.reduced_a.data(), tree.reduced_b.data(), true, contacts);
            } catch (...) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                const std::size_t nv2 = static_cast<std::size_t>(n) * n;
                if (a_output != nullptr) {
                    std::fill(a_output, a_output + n, nan);
                }
                std::fill(ddq_dq, ddq_dq + nv2, nan);
                std::fill(ddq_dv, ddq_dv + nv2, nan);
                std::fill(ddq_dtau, ddq_dtau + nv2, nan);
                throw;
            }
            // Column c of da/dx is -sum_k Minv[.][k] D[k][c]; Minv is symmetric, so
            // Minv[.][k] is row k, and the zero D entries are skipped.
            T* accumulate_q = tree.accumulator.data();
            T* accumulate_v = accumulate_q + n;
            for (int column = 0; column < n; ++column) {
                for (int r = 0; r < n; ++r) {
                    accumulate_q[r] = T(0);
                    accumulate_v[r] = T(0);
                }
                for (int k = 0; k < n; ++k) {
                    const T value_q = tree.reduced_a[static_cast<std::size_t>(k) * n + column];
                    const T value_v = tree.reduced_b[static_cast<std::size_t>(k) * n + column];
                    if (value_q == T(0) && value_v == T(0)) {
                        continue;
                    }
                    const T* row = ddq_dtau + static_cast<std::size_t>(k) * n;
                    for (int r = 0; r < n; ++r) {
                        accumulate_q[r] += value_q * row[r];
                        accumulate_v[r] += value_v * row[r];
                    }
                }
                for (int r = 0; r < n; ++r) {
                    ddq_dq[r * n + column] = -accumulate_q[r];
                    ddq_dv[r * n + column] = -accumulate_v[r];
                }
            }
        }

        // ABA derivatives are not a separate closed-form recursion: they
        // reuse RNEA's derivatives plus Minv (Carpentier & Mansard, RSS
        // 2018 - the same relationship Pinocchio's own computeABADerivatives
        // implements). Since a = Minv * (tau - h(q,v)) and dtau/da = M by
        // RNEA's own linearity in a:
        //
        //   da/dtau = Minv
        //   da/dq   = -Minv * dtau/dq   (dtau/dq evaluated at this a)
        //   da/dv   = -Minv * dtau/dv   (same a)
        //
        // "this a" matters: dtau/dq and dtau/dv must be evaluated at the
        // ABA-consistent acceleration for the given (q, v, tau), not at an
        // arbitrary a, or the implicit-function-theorem step above is wrong.
        //
        // The traversal itself is fused (algorithm_core::aba_derivatives,
        // detail/core/aba_derivatives.hpp): one kinematics/velocity pass, one
        // articulated-inertia backward pass, one forward-acceleration solve,
        // one RNEA-derivative pass, one Minv pass - not aba() followed by two
        // more independent algorithms that would otherwise redo the same
        // kinematics and (most expensively) the same articulated-inertia
        // backward pass a second time.
        template <class T>
        bool aba_derivatives_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
            const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a_output,
            const ContactForces<T>* contacts = nullptr)
        {
            const int nv = model.nv;
            if (model.nmimic > 0) {
                aba_derivatives_mimic(model, workspace, derivatives, q, v, tau, external_forces,
                    ddq_dq, ddq_dv, ddq_dtau, a_output, contacts);
                return true;
            }
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);

            DynamicsContext<T> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr };
            context.tau_input = tau;
            context.acceleration_output = a_output;
            context.articulated_inertia_data = workspace.articulated_inertia.data();
            context.articulated_U_data = workspace.articulated_U.data();
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.articulated_D_factor_data = workspace.articulated_D_factor.data();
            context.articulated_D_inverse_scalar_data
                = workspace.articulated_D_inverse_scalar.data();
            context.articulated_u_data = workspace.articulated_u.data();
            context.crba_subtree_force_data = workspace.crba_subtree_force_data();
            context.crba_subtree_column_offset_data = workspace.crba_subtree_column_offset_data();
            context.crba_subtree_columns_data = workspace.crba_subtree_columns_data();
            context.crba_subtree_child_offset_data = workspace.crba_subtree_child_offset_data();
            context.inverse_mass_matrix_fcrb_data = workspace.inverse_mass_matrix_fcrb_data();
            context.inverse_mass_matrix_carry_slot_data
                = workspace.inverse_mass_matrix_carry_slot_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.world_subspace_data = workspace.world_subspace_data();
            context.minv_world_u_data = workspace.minv_world_u_data();
            context.minv_world_udinv_data = workspace.minv_world_udinv_data();
            context.world_v_data = derivatives.world_v_data();
            context.world_a_data = derivatives.world_a_data();
            context.inertia6_data = derivatives.inertia6_data();
            context.coriolis6_data = derivatives.coriolis6_data();
            context.coord_c0_data = derivatives.coord_c0_data();
            context.coord_dv_data = derivatives.coord_dv_data();
            context.coord_e_data = derivatives.coord_e_data();
            context.ancestor_column_offset_data = model.ancestor_column_offset;
            context.ancestor_columns_data = model.ancestor_columns;
            // rnea_derivatives_backward writes every structurally nonzero
            // (ancestor/descendant) dtau entry, and the sparse products below
            // read only those, so the scratch needs no clearing.
            T* dtau_dq = derivatives.dtau_dq_scratch.data();
            T* dtau_dv = derivatives.dtau_dv_scratch.data();
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);

            try {
                if (!algorithm_core::aba_derivatives(
                        context, SpatialMotion<T> { Vec3<T> { }, -model.gravity }, ddq_dtau)) {
                    context.handle_aba_failure(0);
                    return false;
                }
            } catch (...) {
                // Same policy as ABA: a failed call never leaves a partly written or
                // stale result. (The failure handler throws from inside the core.)
                const T nan = std::numeric_limits<T>::quiet_NaN();
                const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
                if (a_output != nullptr) {
                    std::fill(a_output, a_output + nv, nan);
                }
                std::fill(ddq_dq, ddq_dq + nv2, nan);
                std::fill(ddq_dv, ddq_dv + nv2, nan);
                std::fill(ddq_dtau, ddq_dtau + nv2, nan);
                throw;
            }

            negated_sparse_products(model, workspace, ddq_dtau, dtau_dq, dtau_dv, ddq_dq, ddq_dv);
            return true;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute analytical @f$\partial a/\partial q@f$, @f$\partial a/\partial v@f$, and
     * @f$\partial a/\partial\tau@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param tau Applied generalized forces, length `nv`.
     * @param external_forces Optional body-frame wrench per body (constant in body frames), or `nullptr`.
     * @param ddq_dq Output @f$\partial a/\partial q@f$, @f$n_v\times n_v@f$ row-major.
     * @param ddq_dv Output @f$\partial a/\partial v@f$, @f$n_v\times n_v@f$ row-major.
     * @param ddq_dtau Output @f$\partial a/\partial\tau=M^{-1}@f$, @f$n_v\times n_v@f$ row-major.
     * @param a Optional output for the primal acceleration (as `aba` would return).
     *
     * Outputs are dense row-major @f$n_v\times n_v@f$ matrices and @f$\partial a/\partial
     * \tau=M^{-1}@f$. If `a` is non-null it receives the same acceleration as ABA, from the same
     * fused traversal.
     *
     * @math
     * Forward dynamics is defined implicitly by @f$\mathrm{RNEA}(q,v,a)=\tau@f$; differentiating
     * (the implicit function theorem, @f$M@f$ invertible) gives
     * @f[
     *   \frac{\partial a}{\partial\tau}=M^{-1},\qquad
     *   \frac{\partial a}{\partial q}=-M^{-1}\frac{\partial\tau}{\partial q}\Big|_{a=a^{*}},\qquad
     *   \frac{\partial a}{\partial v}=-M^{-1}\frac{\partial\tau}{\partial v}\Big|_{a=a^{*}} .
     * @f]
     * The evaluation point matters: @f$\partial\tau/\partial q@f$ depends on the acceleration,
     * so it is evaluated at the ABA-consistent @f$a^{*}(q,v,\tau)@f$ that this call computes.
     *
     * @impl
     * Fusion: one velocity pass and ABA initialization; ABA backward (keeping
     * @f$I^A,U,D@f$); ABA forward (keeping @f$v_i,a_i@f$ = @f$a^{*}@f$); the RNEA-derivative
     * world sweeps with no second velocity/acceleration recursion; the inverse-mass-matrix
     * passes *consuming* the kept @f$U,D@f$ (no second backward pass); then the chain
     * rule. Column @f$c@f$ of @f$\partial\tau/\partial x@f$ is nonzero only on the ancestor and
     * subtree rows of its body, and @f$M^{-1}@f$ is symmetric (its column is its
     * contiguous row), so the product is a sum of a few scaled rows,
     * @f$-\sum_{k\in\mathrm{anc}(c)\cup\mathrm{sub}(c)}(\partial\tau/\partial x)_{kc}(M^{-1})_{k,:}@f$,
     * evaluated for both @f$x=q,v@f$ with shared row loads and register-resident accumulators.
     * The `dtau` scratch is never zero-filled (only structural entries are read).
     *
     * @complexity The RNEA-derivative and inverse costs plus
     * @f$n_v\sum_c(|\mathrm{anc}(c)|+|\mathrm{sub}(c)|)@f$ fused multiply-adds for the chain rule.
     *
     * @failure
     * Same positivity requirement as `aba`; with `ARTICULUS_ENABLE_RUNTIME_VALIDATION` a
     * violating model sets `a` and all three matrices to NaN and throws `std::domain_error`
     * (batched backends do not throw).
     *
     * @hint
     * Calling `aba`, `rnea_derivatives`, and `inverse_mass_matrix` separately is correct but
     * repeats the kinematics and the articulated backward pass. Check the result with the
     * exact relation @f$(\partial a/\partial\tau)\,M=\mathbf 1@f$ and finite differences of
     * `aba` on the manifold.
     *
     * @see rnea_derivatives, inverse_mass_matrix, aba
     */
    // clang-format on
    template <class T>
    void aba_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv);
        detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
        detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
        detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
#endif
        detail::aba_derivatives_unchecked(model, workspace, derivatives, q, v, tau, external_forces,
            ddq_dq, ddq_dv, ddq_dtau, a != nullptr ? a : derivatives.discard_a.data());
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv());
        detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
        detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
        detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
#endif
        detail::aba_derivatives_unchecked(model.view(), workspace, derivatives, q, v, tau,
            external_forces, ddq_dq, ddq_dv, ddq_dtau,
            a != nullptr ? a : derivatives.discard_a.data());
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void aba_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T* ddq_dq,
        T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
        aba_derivatives(model, workspace, derivatives, q, v, tau,
            static_cast<const SpatialForce<T>*>(nullptr), ddq_dq, ddq_dv, ddq_dtau, a);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `aba_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void aba_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau, T* ddq_dq,
        T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
        aba_derivatives(model, workspace, derivatives, q, v, tau,
            static_cast<const SpatialForce<T>*>(nullptr), ddq_dq, ddq_dv, ddq_dtau, a);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: the forces given in world coordinates turn with their bodies, which adds to
     * @f$\partial a/\partial q@f$; @f$\partial a/\partial\lambda=M^{-1}J_c^{\mathsf T}@f$ is not formed (see
     * `contact_jacobian`).
     */
    // clang-format on
    template <class T>
    void aba_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* ddq_dq,
        T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        const std::size_t nv2 = static_cast<std::size_t>(model.nv) * model.nv;
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
        detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
        detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
        detail::validate_contacts(model, contacts);
#endif
        detail::aba_derivatives_unchecked(model, workspace, derivatives, q, v, tau, external_forces,
            ddq_dq, ddq_dv, ddq_dtau, a != nullptr ? a : derivatives.discard_a.data(), &contacts);
    }

    /** @overload */
    template <class T>
    void aba_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* ddq_dq,
        T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        aba_derivatives(model.view(), workspace, derivatives, q, v, tau, external_forces, contacts,
            ddq_dq, ddq_dv, ddq_dtau, a);
    }

} // namespace articulus
