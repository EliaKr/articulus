#pragma once

// clang-format off
/**
 * @file mass_matrix_inverse.hpp
 * @brief Dense inverse of the joint-space mass matrix without a dense solve.
 *
 * @guide{Section "Direct inverse mass matrix"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/mass_matrix_inverse.hpp>
#include <articulus/algorithm/detail/mimic_reduction.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <limits>

namespace articulus
{

    namespace detail
    {

        // Minv(q) is position-only, like crba()'s M(q): velocity, tau, and
        // external forces never enter Featherstone's Table 6.5 recursion, so
        // they are held at zero here rather than exposed as parameters.
        template <class T>
        void mass_matrix_inverse_tree(
            const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
        {
            detail::require_no_mimic(model, "mass_matrix_inverse");
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            // tau_input stays nullptr (reads as zero - see DynamicsContext::tau()):
            // Minv is position-only, so no per-call allocation is needed here.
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
            context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
            context.mass_matrix_inverse_fcrb_data = workspace.mass_matrix_inverse_fcrb_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.world_subspace_data = workspace.world_subspace_data();
            context.minv_world_u_data = workspace.minv_world_u_data();
            context.minv_world_udinv_data = workspace.minv_world_udinv_data();
            try {
                if (!algorithm_core::mass_matrix_inverse(context, Minv)) {
                    context.handle_aba_failure(0);
                }
            } catch (...) {
                // Same policy as ABA: a failed call never leaves a partly written or
                // stale result. (The failure handler throws from inside the core.)
                std::fill(Minv, Minv + static_cast<std::size_t>(model.nv) * model.nv,
                    std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

        // Minv of a model with mimic joints. With F the inverse mass matrix of
        // the tree (mimic joints as coordinates) and K the mimic constraint
        // rows, the constrained inverse is
        //
        //   M_r^{-1} = P F P^T - B Lambda^{-1} B^T,
        //   B = P F K^T,  Lambda = K F K^T,
        //
        // where P selects the independent coordinates (equivalently
        // (G^T M G)^{-1}). F is computed by the ordinary algorithm.
        template <class T>
        void mass_matrix_inverse_mimic(
            const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
        {
            auto& s = workspace.mimic;
            const ModelView<T> tree = tree_view(model);
            const int n = model.nv;
            const int nt = model.tree_nv;
            const int nm = model.nmimic;
            mimic_expand_positions(model, q, s.q.data());
            try {
                mass_matrix_inverse_tree(tree, workspace, s.q.data(), s.dense.data());
            } catch (...) {
                fill_nan(Minv, static_cast<std::size_t>(n) * n);
                throw;
            }
            const T* F = s.dense.data();
            const auto* pt = model.public_to_tree_v;
            for (int i = 0; i < n; ++i) {
                for (int l = 0; l < nm; ++l) {
                    const MimicPair<T> col = mimic_pair(model, l);
                    s.coupling[i * nm + l]
                        = F[pt[i] * nt + col.mimic] - col.multiplier * F[pt[i] * nt + col.source];
                }
            }
            for (int j = 0; j < nm; ++j) {
                const MimicPair<T> row = mimic_pair(model, j);
                for (int l = 0; l < nm; ++l) {
                    const MimicPair<T> col = mimic_pair(model, l);
                    const T a = F[row.mimic * nt + col.mimic]
                        - col.multiplier * F[row.mimic * nt + col.source];
                    const T b = F[row.source * nt + col.mimic]
                        - col.multiplier * F[row.source * nt + col.source];
                    s.lambda[j * nm + l] = a - row.multiplier * b;
                }
            }
            const bool positive = small_cholesky(s.lambda.data(), nm);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!positive) {
                fill_nan(Minv, static_cast<std::size_t>(n) * n);
                throw std::domain_error(
                    "Minv constraint matrix of the mimic joints is not positive definite");
            }
#else
            (void)positive;
#endif
            for (int k = 0; k < n; ++k) {
                for (int l = 0; l < nm; ++l) {
                    s.rhs[l] = s.coupling[k * nm + l];
                }
                small_cholesky_solve(s.lambda.data(), nm, s.rhs.data());
                for (int l = 0; l < nm; ++l) {
                    s.solved[l * n + k] = s.rhs[l];
                }
            }
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < n; ++k) {
                    T value = F[pt[i] * nt + pt[k]];
                    for (int l = 0; l < nm; ++l) {
                        value -= s.coupling[i * nm + l] * s.solved[l * n + k];
                    }
                    Minv[i * n + k] = value;
                }
            }
        }

        template <class T>
        void mass_matrix_inverse_unchecked(
            const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
        {
            if (model.nmimic > 0) {
                mass_matrix_inverse_mimic(model, workspace, q, Minv);
            } else {
                mass_matrix_inverse_tree(model, workspace, q, Minv);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute the dense row-major inverse mass matrix @f$M(q)^{-1}@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (Minv scratch is preallocated by the workspace).
     * @param q Configuration, length `nq`.
     * @param Minv Output, `nv * nv` entries, row-major, symmetric, fully written.
     *
     * The result has `model.nv()` rows and columns and uses a dedicated
     * articulated-body recursion rather than factoring a separately formed
     * CRBA matrix.
     *
     * @math
     * Applying @f$M^{-1}@f$ to a unit vector @f$e_c@f$ is one ABA run with velocity,
     * gravity, and external terms set to zero. With body @f$i@f$'s ABA products
     * @f$U_i,D_i@f$ this gives, per column @f$c@f$,
     * @f[
     *   (M^{-1})_{ic}=\underbrace{D_i^{-1}\bigl(\delta_{c\in i}e_c-S_i^{\mathsf T}G_i^{(c)}\bigr)}_{\text{backward}}
     *   -\underbrace{D_i^{-1}U_i^{\mathsf T}\,{}^{i}X_{p(i)}A^{(c)}_{p(i)}}_{\text{forward correction}},
     * @f]
     * where @f$G_i^{(c)}@f$ is the bias force accumulated from the subtree containing
     * @f$c@f$ and @f$A^{(c)}_{p(i)}=\;{}^{p}X A^{(c)}_{p(p)}+S_p(M^{-1})_{pc}@f$ the
     * acceleration of the parent due to @f$e_c@f$. The backward part is a
     * leaves-to-root pass; the forward correction couples bodies that merely share
     * an ancestor joint. Consequently, unlike @f$M@f$ (nonzero only between
     * ancestor/descendant pairs), @f$M^{-1}@f$ has fill-in between sibling subtrees; only
     * bodies in different subtrees of the fixed universe are exactly decoupled.
     *
     * @impl
     * Position-only ABA backward pass (no velocity, bias, or @f$\tau@f$ work), then
     * three passes in world axes so no per-(body, column) frame transform is
     * needed: (1) world transforms and world @f$U,\,UD^{-1}@f$; (2) leaves to root:
     * own block plus subtree columns, child blocks added contiguously into the
     * parent's block; (3) root to leaves: the ancestor correction using a dense
     * `njoints x nv` scratch. Only the upper triangle is computed; the lower triangle
     * is mirrored at the end. Zero-DoF (fixed) bodies pass their parent's state
     * through unchanged.
     *
     * @complexity @f$O(\sum_i|\mathrm{subcols}(i)|+N_bn_v)@f$, the same order as writing
     * the @f$n_v^2@f$ output; there is no dense factorization.
     *
     * @failure
     * Shares ABA's positivity requirement on @f$D@f$; with
     * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` a violating model sets the whole output
     * to NaN and throws `std::domain_error` (batched backends do not throw).
     *
     * @hint
     * Accuracy is @f$\kappa(M)\,\epsilon@f$; for an ill-conditioned model (very light
     * distal links) prefer double precision. `M * Minv` should equal the identity to
     * roughly @f$10^{-13}@f$ in double on the bundled robots.
     *
     * @see crba, aba, aba_derivatives
     */
    // clang-format on
    template <class T>
    void mass_matrix_inverse(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(Minv,
            static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv), "Minv output");
#endif
        detail::mass_matrix_inverse_unchecked(model, workspace, q, Minv);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `mass_matrix_inverse(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void mass_matrix_inverse(const Model<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(Minv,
            static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv()),
            "Minv output");
#endif
        detail::mass_matrix_inverse_unchecked(model.view(), workspace, q, Minv);
    }

} // namespace articulus
