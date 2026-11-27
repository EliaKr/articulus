#pragma once

// clang-format off
/**
 * @file crba.hpp
 * @brief Packed CPU SIMD dense joint-space mass matrices.
 *
 * @details
 * Uses the same world-frame formulation as the scalar CPU (`articulus::crba`): origin-referenced
 * composite inertias (@f$13@f$ additions per body) and
 * @f$M_{kl}=s_k^{\mathsf T}I^c_{b(l)}s_l@f$ over the ancestor list, evaluated on packed robots. It
 * measured about 15--20% faster than the previous ancestor walk on the deepest models; on the
 * deepest tree it can still trail the scalar CPU, whose hand-vectorized @f$6\times6@f$ kernels are
 * hard to beat by lane packing (the CUDA backend keeps the ancestor walk).
 *
 * @see articulus::crba
 */
// clang-format on

#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

namespace articulus::simd
{

    namespace detail
    {

        // Position-only, like the scalar backend: CRBA does not need v. Dispatch on whether
        // the model has mimic joints, matching the `_impl<HasMimic>` pattern used by
        // rnea_impl/kinematics/jacobian: HasMimic = true runs the plain algorithm on the
        // tree-expanded model (CRBA of a model with mimic joints: M_r = G^T M_tree G) and
        // projects the result onto the public coordinates; HasMimic = false runs it directly.
        template <bool HasMimic, class T, int Width>
        void crba_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* M)
        {
            if constexpr (HasMimic) {
                auto& tree = workspace.tree_state();
                mimic_expand_positions(model, workspace, q, tree.q.data());
                crba_pass<false>(workspace.tree_model(), workspace.tree_workspace(), tree.q.data(),
                    tree.dense_a.data());
                mimic_project_matrix(model, workspace, tree.dense_a.data(), M);
                mimic_add_armature(model, workspace, M);
            } else {
                workspace.invalidate_body_state();
                const std::array<TileOutput<T>, 1> outputs { { { M,
                    static_cast<std::size_t>(model.nv()) * model.nv(), TileStart::overwrite } } };
                for_each_block_tile<false>(model, workspace, q, outputs,
                    [&](int packed_robot, int worker, PackBlock<T, Width>&,
                        const OutputTile<T, 1>& tile) {
                        detail::DynamicsPassContext<T, Width> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.slot = worker;
                        tile.attach(context);
                        articulus::detail::algorithm_core::crba_world(context, tile.output(0));
                    });
            }
        }

        // Position-only, like the scalar backend: CRBA does not need v.
        template <bool Validate, class T, int Width>
        void crba_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* M)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                articulus::detail::require_buffer(
                    q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
                articulus::detail::require_buffer(M,
                    static_cast<std::size_t>(workspace.batch_size()) * model.nv() * model.nv(),
                    "M output");
            }
#else
            (void)Validate;
#endif
            if (model.num_mimic_joints() > 0) {
                crba_pass<true>(model, workspace, q, M);
            } else {
                crba_pass<false>(model, workspace, q, M);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute one dense row-major @f$n_v\times n_v@f$ mass matrix per environment.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace for `model` and the batch size.
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param M Output, `nv * nv * batch_size` entries, fully written (structural zeros included).
     *
     * @layout The output is robot-major, each robot's matrix contiguous and row-major:
     * `M[(environment * nv + row) * nv + column]`.
     * @math @f$M_{kl}=s_k^{\mathsf T}I^c_{b(l)}s_l@f$ for @f$b(k)@f$ an ancestor of or equal to
     * @f$b(l)@f$, else 0.
     * @hint Position-only (no `v`, `a`, `tau`, or external forces).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void crba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* M)
    {
        detail::crba_impl<true>(model, workspace, q, M);
    }

    // Batch and BatchView overloads: q comes from the batch's own packed storage (a Batch's own
    // copy, or a BatchView's caller-owned state; no copy).
    template <class T, class BatchType> void crba(const Model<T>& model, BatchType& batch, T* M)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, batch.workspace());
        articulus::detail::require_buffer(
            M, static_cast<std::size_t>(batch.batch_size()) * model.nv() * model.nv(), "M output");
#endif
        detail::crba_impl<false>(model, batch.workspace(), batch.q_data(), M);
    }

} // namespace articulus::simd
