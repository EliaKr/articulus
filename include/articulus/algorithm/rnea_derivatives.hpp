#pragma once

// clang-format off
/**
 * @file rnea_derivatives.hpp
 * @brief Analytical derivatives of recursive Newton--Euler inverse dynamics.
 *
 * @details
 * Closed-form (not finite-difference, not autodiff) derivatives of
 * @f$\tau=\mathrm{RNEA}(q,v,a)@f$ with respect to configuration and velocity.
 *
 * @guide{math,Part "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/rnea_derivatives.hpp>
#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        // Analytical (closed-form) derivatives, not finite differences or
        // autodiff. See detail/core/rnea_derivatives.hpp for the derivation.
        // Runs the plain algorithm on `model`. With `tree_layout`, `model` is a tree_view()
        // of a mimic model, `q`, `v`, `a` are the expanded (tree) state, the workspace's
        // mimic_tree tables are used, and the entries of the tree derivatives are
        // accumulated onto the public coordinates: the outputs are then n x n with
        // n = `public_nv` (see mimic_tree.hpp). With `AtRest`, `v` must be zero, gravity is
        // left out and only `dtau_dq` is written (`dtau_dv` may be null; see
        // core/rnea_derivatives.hpp).
        template <bool TreeLayout, bool AtRest = false, class T>
        void rnea_derivatives_run(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv, int public_nv,
            bool kinematics_ready = false, const ContactForces<T>* contacts = nullptr,
            T* mass_matrix = nullptr)
        {
            if (!kinematics_ready) {
                workspace.invalidate_body_state();
                detail::compute_dynamics_kinematics(model, q, workspace);
            }
            DynamicsContext<T, TreeLayout> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr };
            context.world_v_data = derivatives.world_v_data();
            context.world_a_data = derivatives.world_a_data();
            context.inertia6_data = derivatives.inertia6_data();
            context.coriolis6_data = derivatives.coriolis6_data();
            context.coord_c0_data = derivatives.coord_c0_data();
            context.coord_dv_data = derivatives.coord_dv_data();
            context.coord_e_data = derivatives.coord_e_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            int output_nv = model.nv;
            if constexpr (TreeLayout) {
                auto& tree = workspace.mimic_tree;
                context.world_subspace_data = tree.world_subspace.data();
                context.ancestor_column_offset_data = model.ancestor_column_offset;
                context.ancestor_columns_data = model.ancestor_columns;
                context.crba_map_data = tree.map.data();
                context.crba_weight_data = tree.weight.data();
                context.crba_public_nv = public_nv;
                output_nv = public_nv;
            } else {
                context.world_subspace_data = workspace.world_subspace_data();
                context.ancestor_column_offset_data = model.ancestor_column_offset;
                context.ancestor_columns_data = model.ancestor_columns;
            }
            // The backward pass only writes the structurally nonzero entries
            // (ancestor/subtree pairs); the outputs are documented dense, so
            // the rest must be zeroed here.
            const std::size_t nv2
                = static_cast<std::size_t>(output_nv) * static_cast<std::size_t>(output_nv);
            std::fill(dtau_dq, dtau_dq + nv2, T(0));
            if constexpr (!AtRest) {
                std::fill(dtau_dv, dtau_dv + nv2, T(0));
            }
            if (mass_matrix != nullptr) {
                std::fill(mass_matrix, mass_matrix + nv2, T(0));
            }
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            context.mass_matrix_output = mass_matrix;
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            const SpatialMotion<T> root
                = AtRest ? SpatialMotion<T> { } : SpatialMotion<T> { Vec3<T> { }, -model.gravity };
            if (!AtRest && mass_matrix != nullptr) {
                algorithm_core::rnea_derivatives<false, true>(context, root);
            } else {
                algorithm_core::rnea_derivatives<AtRest, false>(context, root);
            }
        }

        template <class T>
        void rnea_derivatives_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv,
            const ContactForces<T>* contacts = nullptr, T* mass_matrix = nullptr)
        {
            rnea_derivatives_run<false>(model, workspace, derivatives, q, v, a, external_forces,
                dtau_dq, dtau_dv, 0, false, contacts, mass_matrix);
        }

        // RNEA derivatives of a model with mimic joints:
        // d tau_r / d(q, v) = G^T (d tau / d(q_tree, v_tree)) G at (G y + b, G yd, G ydd).
        template <bool AtRest = false, class T>
        void rnea_derivatives_mimic(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv,
            bool kinematics_ready = false, const ContactForces<T>* contacts = nullptr,
            T* mass_matrix = nullptr)
        {
            auto& tree = workspace.mimic_tree;
            mimic_expand_positions(model, q, tree.q.data());
            mimic_expand_rates(model, v, tree.v.data());
            mimic_expand_rates(model, a, tree.a.data());
            rnea_derivatives_run<true, AtRest>(tree_view(model), workspace, derivatives,
                tree.q.data(), tree.v.data(), tree.a.data(), external_forces, dtau_dq, dtau_dv,
                model.nv, kinematics_ready, contacts, mass_matrix);
            if (!AtRest && (model.damping != nullptr || model.friction != nullptr)) {
                for (int i = 0; i < model.nv; ++i) {
                    dtau_dv[i * model.nv + i] += model.joint_passive_slope(i, 0, v[i]);
                }
            }
            if (!AtRest && mass_matrix != nullptr && model.armature != nullptr) {
                for (int i = 0; i < model.nv; ++i) {
                    mass_matrix[i * model.nv + i] += model.armature[i];
                }
            }
        }

        template <class T>
        void rnea_derivatives_entry(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv,
            const ContactForces<T>* contacts = nullptr, T* mass_matrix = nullptr)
        {
            if (model.nmimic > 0) {
                rnea_derivatives_mimic(model, workspace, derivatives, q, v, a, external_forces,
                    dtau_dq, dtau_dv, false, contacts, mass_matrix);
            } else {
                rnea_derivatives_unchecked(model, workspace, derivatives, q, v, a, external_forces,
                    dtau_dq, dtau_dv, contacts, mass_matrix);
            }
        }

        // dtau/dq alone at v = 0 (`zero` holds nv zeros) and without gravity, as in
        // M a - J_c^T lambda: the velocity terms and dtau/dv are skipped.
        template <class T>
        void rnea_derivatives_at_rest(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* zero, const T* a,
            const ContactForces<T>* contacts, T* dtau_dq)
        {
            if (model.nmimic > 0) {
                rnea_derivatives_mimic<true>(model, workspace, derivatives, q, zero, a,
                    static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, static_cast<T*>(nullptr),
                    false, contacts);
            } else {
                rnea_derivatives_run<false, true>(model, workspace, derivatives, q, zero, a,
                    static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, static_cast<T*>(nullptr),
                    0, false, contacts);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute analytical @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param external_forces Optional body-frame wrench per body (root included), constant in
     *        each body's frame; `nullptr` for none.
     * @param dtau_dq Output @f$n_v\times n_v@f$, row-major: `dtau_dq[row * nv + col]`.
     * @param dtau_dv Output @f$n_v\times n_v@f$, row-major.
     * @param mass_matrix Optional output: the joint-space inertia @f$M(q)=\partial\tau/\partial a@f$
     *        (armature included), @f$n_v\times n_v@f$ row-major, from the same pass; `nullptr` to
     *        skip it.
     *
     * Outputs are dense row-major @f$n_v\times n_v@f$ matrices. Configuration columns
     * use the same local tangent layout as `v`; @f$\partial \tau/\partial a=M(q)@f$ from
     * CRBA and is not recomputed here. External wrenches are held constant in
     * their body frames.
     *
     * @math
     * The derivative is taken with respect to the *tangent* coordinate under the right
     * (body-local) trivialization, @f$q\oplus\varepsilon e_k=q\,\mathrm{Exp}(\varepsilon e_k)@f$,
     * so the matrix is @f$n_v\times n_v@f$ even when @f$n_q>n_v@f$.
     *
     * Work in world axes: @f$s_k@f$ the world column of coordinate @f$k@f$ (body
     * @f$b(k)@f$, parent body velocity @f$v_{p_k}@f$), @f$f_i@f$ the Newton--Euler force,
     * @f$F_j@f$ the subtree force sum. A perturbation of @f$q_k@f$ rigidly rotates the subtree
     * of @f$b(k)@f$; for rigidly attached motions, forces, and inertias
     * @f$\partial m=s_k\times m@f$, @f$\partial f=s_k\times^{*}f@f$,
     * @f$\partial I=[s_k]_{\times^{*}}I-I[s_k]_\times@f$. Velocities and accelerations do *not*
     * rotate rigidly; their defect is
     * @f[
     *   \delta v_k=-s_k\times v_{p_k},\quad
     *   c_{0,k}=-s_k\times a_{p_k}-\delta v_k\times v_{p_k},\quad
     *   e_k=s_k\times(v_{p_k}+v_{b(k)}) .
     * @f]
     * Newton--Euler is equivariant under rigid motions, so
     * @f$\partial f_i/\partial q_k=s_k\times^{*}f_i+I_ic_{0,k}+C_i\delta v_k@f$ with
     * @f$C_i=B_i-I_i[v_i]_\times@f$, @f$B_ix=x\times^{*}(I_iv_i)+v_i\times^{*}(I_ix)@f$.
     * In @f$\partial\tau_j=s_j^{\mathsf T}\partial F_j@f$ the rigid term cancels exactly against
     * @f$\partial s_j@f$ (because @f$(x\times y)^{\mathsf T} F=-y^{\mathsf T}(x\times^{*}F)@f$). With
     * composite (subtree-summed) matrices @f$I^c_j,\,C^c_j@f$ and
     * @f$F^I_j=I^c_js_j@f$, @f$G_j=(C^c_j)^{\mathsf T}s_j@f$, for @f$k@f$ at or above @f$j@f$:
     * @f[
     *   \frac{\partial\tau_j}{\partial q_k}=(F^I_j)^{\mathsf T} c_{0,k}+G_j^{\mathsf T}\delta v_k,
     *   \qquad
     *   \frac{\partial\tau_j}{\partial v_k}=G_j^{\mathsf T} s_k-(F^I_j)^{\mathsf T} e_k ,
     * @f]
     * and for @f$k@f$ strictly below @f$j@f$:
     * @f$\partial\tau_j/\partial q_k=s_j^{\mathsf T}(I^c_{b(k)}c_{0,k}+C^c_{b(k)}\delta v_k+s_k\times^{*}F_{b(k)})@f$,
     * @f$\partial\tau_j/\partial v_k=s_j^{\mathsf T}(C^c_{b(k)}s_k-I^c_{b(k)}e_k)@f$.
     * Entries between coordinates that are not on a common root path are exactly zero.
     *
     * @impl
     * Two sweeps after the ordinary velocity/acceleration recursions: a forward sweep builds the
     * world @f$I_i@f$, @f$C_i^{\mathsf T}@f$ and the per-coordinate vectors; a backward
     * sweep accumulates the composites and writes each structural nonzero with a six-term
     * dot product (four per "at or above" pair). Nothing is differentiated per (body, column)
     * pair and the cancelling term is never formed, so there is neither the
     * @f$O(N_bn_v)@f$ cost nor the round-off of a naive derivation. The public wrapper
     * zero-fills the outputs first (they are documented dense).
     *
     * @complexity @f$O(N_b)@f$ plus one dot product per structurally nonzero entry
     * (about a quarter of the matrix on fixed-base quadrupeds and humanoids, nearly all of it
     * on a serial chain).
     *
     * @hint
     * Exact test without finite differences: @f$(\partial\tau/\partial v)\,v=
     * 2(\mathrm{RNEA}(q,v,a)-\mathrm{RNEA}(q,0,a))@f$ (the bias force is quadratic in @f$v@f$).
     * For finite-difference checks use central differences on the manifold with
     * step @f$\approx\epsilon^{1/3}@f$. For forward-dynamics derivatives use
     * `aba_derivatives`, which is cheaper than combining this call with `inverse_mass_matrix`.
     *
     * @see aba_derivatives, inverse_mass_matrix, crba
     * @guide{math,Part "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv, T* mass_matrix = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv);
        detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
#endif
        detail::rnea_derivatives_entry(model, workspace, derivatives, q, v, a, external_forces,
            dtau_dq, dtau_dv, static_cast<const ContactForces<T>*>(nullptr), mass_matrix);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv, T* mass_matrix = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv());
        detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
#endif
        detail::rnea_derivatives_entry(model.view(), workspace, derivatives, q, v, a,
            external_forces, dtau_dq, dtau_dv, static_cast<const ContactForces<T>*>(nullptr),
            mass_matrix);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a, T* dtau_dq,
        T* dtau_dv, T* mass_matrix = nullptr)
    {
        rnea_derivatives(model, workspace, derivatives, q, v, a,
            static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, dtau_dv, mass_matrix);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `rnea_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a, T* dtau_dq,
        T* dtau_dv, T* mass_matrix = nullptr)
    {
        rnea_derivatives(model, workspace, derivatives, q, v, a,
            static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, dtau_dv, mass_matrix);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: the forces given in world coordinates turn with their bodies, which adds to
     * @f$\partial\tau/\partial q@f$; @f$\partial\tau/\partial\lambda=-J_c^{\mathsf T}@f$ is not formed (see
     * `contact_jacobian`).
     */
    // clang-format on
    template <class T>
    void rnea_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* dtau_dq,
        T* dtau_dv, T* mass_matrix = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        const std::size_t nv2 = static_cast<std::size_t>(model.nv) * model.nv;
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
        detail::validate_contacts(model, contacts);
#endif
        detail::rnea_derivatives_entry(model, workspace, derivatives, q, v, a, external_forces,
            dtau_dq, dtau_dv, &contacts, mass_matrix);
    }

    /** @overload */
    template <class T>
    void rnea_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, const ContactForces<T>& contacts, T* dtau_dq,
        T* dtau_dv, T* mass_matrix = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        rnea_derivatives(model.view(), workspace, derivatives, q, v, a, external_forces, contacts,
            dtau_dq, dtau_dv, mass_matrix);
    }

} // namespace articulus
