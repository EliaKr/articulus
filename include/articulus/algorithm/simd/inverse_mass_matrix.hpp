#pragma once

// clang-format off
/**
 * @file inverse_mass_matrix.hpp
 * @brief Packed CPU SIMD inverse mass matrices.
 *
 * @details
 * The scalar three-pass recursion of `articulus::inverse_mass_matrix` evaluated per lane. The
 * working matrix is kept packed in the workspace (`nv * nv` packs per worker) and written out
 * once in the batch layout at the end; the scratch is allocated on the first call.
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; failed lanes' outputs become NaN, other lanes
 * are unaffected, and nothing throws.
 * @see articulus::inverse_mass_matrix
 */
// clang-format on

#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix_mimic.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

        // Dispatch on whether the model has mimic joints, matching the `_impl<HasMimic>`
        // pattern used by rnea_pass/kinematics/jacobian: HasMimic = true runs the
        // constraint-embedding recursion of algorithm/detail/core/inverse_mass_matrix_mimic.hpp,
        // HasMimic = false the plain one.
        template <bool HasMimic, class T, int Width, class Storage>
        void inverse_mass_matrix_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, T* Minv, Storage& storage)
        {
            const std::array<TileOutput<T>, 1> outputs { { { Minv,
                static_cast<std::size_t>(model.nv()) * model.nv(), TileStart::overwrite } } };
            if constexpr (HasMimic) {
                auto& clusters = workspace.mimic_storage();
                for_each_block_tile<HasMimic>(model, workspace, q, outputs,
                    [&](int packed_robot, int worker, PackBlock<T, Width>&,
                        const OutputTile<T, 1>& tile) {
                        DynamicsPassContext<T, Width> context { model, workspace, nullptr, nullptr,
                            packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.slot = worker;
                        context.storage = &storage;
                        context.mimic_storage = &clusters;
                        tile.attach(context);
                        articulus::detail::algorithm_core::inverse_mass_matrix_clustered(
                            context, tile.output(0));
                        context.poison_matrix(tile.output(0));
                    });
            } else {
                for_each_block_tile<HasMimic>(model, workspace, q, outputs,
                    [&](int packed_robot, int worker, PackBlock<T, Width>&,
                        const OutputTile<T, 1>& tile) {
                        DynamicsPassContext<T, Width> context { model, workspace, nullptr, nullptr,
                            packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.slot = worker;
                        context.storage = &storage;
                        tile.attach(context);
                        articulus::detail::algorithm_core::inverse_mass_matrix(
                            context, tile.output(0));
                        context.poison_matrix(tile.output(0));
                    });
            }
        }

    } // namespace detail

    // Position-only, like the scalar backend: velocity, tau and external
    // forces never enter Minv.
    template <bool Validate, class T, int Width>
    void inverse_mass_matrix_impl(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(Minv,
                static_cast<std::size_t>(workspace.batch_size()) * model.nv() * model.nv(),
                "Minv output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        auto& storage = workspace.minv_storage();

        if (model.num_mimic_joints() > 0) {
            detail::inverse_mass_matrix_pass<true>(model, workspace, q, Minv, storage);
        } else {
            detail::inverse_mass_matrix_pass<false>(model, workspace, q, Minv, storage);
        }
    }

    // clang-format off
    /**
     * @brief Compute one dense row-major @f$n_v\times n_v@f$ inverse mass matrix per environment.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (its Minv scratch is allocated on first use).
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param Minv Output, `Minv[(env * nv + row) * nv + column]`, symmetric, fully written.
     *
     * The output is robot-major (each robot's matrix contiguous) and derivative scratch is
     * allocated lazily by the SIMD workspace.
     *
     * @math @f$(M^{-1})_{ic}=D_i^{-1}u_i^{(c)}-D_i^{-1}U_i^{\mathsf
     * T}\,{}^{i}X_{p(i)}A^{(c)}_{p(i)}@f$ per column
     * @f$c@f$: a leaves-to-root pass for the subtree part and a root-to-leaves pass for the
     * ancestor correction; only the upper triangle is computed and mirrored (see
     * `articulus::inverse_mass_matrix`).
     * @impl The scratch is indexed by *worker thread* (one slot each), not by packed robot, so a
     * large batch does not stream megabytes of scratch through the caches.
     * @hint The first call allocates the scratch; later calls do not allocate.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void inverse_mass_matrix(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* Minv)
    {
        inverse_mass_matrix_impl<true>(model, workspace, q, Minv);
    }

    // Batch and BatchView overloads: q comes from the batch's own packed storage (a Batch's own
    // copy, or a BatchView's caller-owned state; no copy).
    template <class T, class BatchType>
    void inverse_mass_matrix(const Model<T>& model, BatchType& batch, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, batch.workspace());
        articulus::detail::require_buffer(Minv,
            static_cast<std::size_t>(batch.batch_size()) * model.nv() * model.nv(), "Minv output");
#endif
        inverse_mass_matrix_impl<false>(model, batch.workspace(), batch.q_data(), Minv);
    }

} // namespace articulus::simd
