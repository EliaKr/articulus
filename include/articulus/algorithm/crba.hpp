#pragma once

// clang-format off
/**
 * @file crba.hpp
 * @brief Composite rigid-body computation of the dense mass matrix.
 *
 * @guide{math,Section "CRBA: the joint-space mass matrix"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <cstddef>

namespace articulus
{

    namespace detail
    {

        // Dispatch on whether the model has mimic joints, matching the `_impl<HasMimic>`
        // pattern used by rnea_impl/kinematics/jacobian: HasMimic = true runs the plain
        // world-frame recursion on the tree-expanded model and writes each tree-coordinate
        // pair straight into the public matrix (M_r = G^T M_tree G, via the context's
        // crba_map_data/crba_weight_data/crba_public_nv, mimic_tree.hpp), HasMimic = false
        // runs it directly on the public model.
        template <bool HasMimic, class T>
        void crba_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* M)
        {
            if constexpr (HasMimic) {
                auto& tree = workspace.mimic_tree;
                const ModelView<T> tree_model = tree_view(model);
                mimic_expand_positions(model, q, tree.q.data());
                workspace.invalidate_body_state();
                detail::compute_dynamics_kinematics(tree_model, tree.q.data(), workspace);
                DynamicsContext<T, true> context { tree_model, nullptr, nullptr,
                    workspace.Xup.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, workspace.articulated_inertia.data() };
                context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.world_subspace_data = tree.world_subspace.data();
                context.ancestor_column_offset_data = tree.ancestor_column_offset.data();
                context.ancestor_columns_data = tree.ancestor_columns.data();
                context.crba_map_data = tree.map.data();
                context.crba_weight_data = tree.weight.data();
                context.crba_public_nv = model.nv;
                algorithm_core::crba_world(context, M);
                if (model.armature != nullptr) {
                    for (int i = 0; i < model.nv; ++i) {
                        M[i * model.nv + i] += model.joint_armature(i, 0);
                    }
                }
            } else {
                workspace.invalidate_body_state();
                detail::compute_dynamics_kinematics(model, q, workspace);
                // Only the fields CRBA actually touches (model, Xup, and the
                // composite-inertia scratch it shares with ABA) are supplied;
                // every other DynamicsContext pointer defaults to null and is
                // never dereferenced by the crba() core recursion.
                DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(), nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    workspace.articulated_inertia.data() };
                context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.world_subspace_data = workspace.world_subspace_data();
                context.ancestor_column_offset_data = workspace.ancestor_column_offset_data();
                context.ancestor_columns_data = workspace.ancestor_columns_data();
                algorithm_core::crba_world(context, M);
            }
        }

        template <class T>
        void crba_entry(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* M)
        {
            if (model.nmimic > 0) {
                crba_impl<true>(model, workspace, q, M);
            } else {
                crba_impl<false>(model, workspace, q, M);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute the dense row-major joint-space mass matrix @f$M(q)@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param M Output, `nv * nv` entries, row-major (`M[row * nv + col]`), fully
     *        written (structural zeros included).
     *
     * CRBA is position-only; unlike RNEA and ABA it does not read `v`, `a`,
     * `tau`, or external forces. `M` is the acceleration slope of RNEA and is
     * the mass matrix used by ABA, although ABA normally avoids materializing it.
     *
     * @math
     * From the kinetic energy @f$T=\tfrac12\sum_iv_i^{\mathsf T}I_iv_i@f$ with
     * @f$v_i=\sum_{k\in\mathrm{path}(i)}s_k\dot q_k@f$ (world-frame subspace columns
     * @f$s_k@f$),
     * @f[
     *   M_{kl}=s_k^{\mathsf T}\,I^c_{b(l)}\,s_l\quad\text{for }b(k)\text{ an ancestor of, or equal to, }b(l),
     *   \qquad M_{kl}=0\ \text{otherwise},
     * @f]
     * where @f$I^c_i=\sum_{j\in\mathrm{sub}(i)}I_j@f$ is the composite inertia of the
     * subtree of @f$i@f$ (always the *descendant's* composite). The matrix is symmetric
     * positive definite for a valid model, and zero between bodies that are not on a
     * common root path.
     *
     * @frames
     * The scalar and SIMD paths work in world axes at the world origin. A rigid
     * body referred to the origin is described by @f$(m,\,h=mc,\,I_o)@f$, which is
     * *additive* over bodies, so merging a child into its parent is 13 additions;
     * its action on @f$V=(\omega,v)@f$ is
     * @f[ I^cV=\begin{bmatrix}I_o\omega+h\times v\\ m\,v-h\times\omega\end{bmatrix}. @f]
     *
     * @impl
     * (1) world transforms and world joint columns; (2) each body inertia
     * converted to origin form; (3) one decreasing loop that adds a body's triple
     * into its parent and, once the body's own composite is final, writes
     * @f$M_{kl}@f$ and its mirror for every ancestor coordinate @f$k@f$ from a
     * precomputed ancestor list. The CUDA backend keeps the classical local-frame
     * ancestor walk (it measured faster on the GPU); both give the same matrix.
     *
     * @complexity @f$O(N_b)+\sum_l|\mathrm{anc}(l)|@f$ six-term dot products, i.e.
     * @f$O(N_b\bar d)@f$ for average depth @f$\bar d@f$ (quadratic on a serial chain,
     * near linear on shallow trees).
     *
     * @hint
     * Test against RNEA: @f$M e_j=\mathrm{RNEA}(q,v,e_j)-\mathrm{RNEA}(q,v,0)@f$ for any
     * @f$v@f$. If you only need @f$M^{-1}@f$ (or @f$M^{-1}b@f$ through ABA) do not
     * invert this matrix: use `inverse_mass_matrix`, which never forms a dense
     * factorization.
     *
     * @see inverse_mass_matrix, rnea
     */
    // clang-format on
    template <class T>
    void crba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* M)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            M, static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv), "M output");
#endif
        detail::crba_entry(model, workspace, q, M);
    }

    // clang-format off
    /**
     * @overload
     * @brief Overload taking an owning `Model`; equivalent to `crba(model.view(), ...)`.
     */
    // clang-format on
    template <class T> void crba(const Model<T>& model, Workspace<T>& workspace, const T* q, T* M)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(M,
            static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv()),
            "M output");
#endif
        detail::crba_entry(model.view(), workspace, q, M);
    }

} // namespace articulus
