#pragma once

// clang-format off
/**
 * @file mass_matrix_inverse.hpp
 * @brief Packed CPU SIMD inverse mass matrices.
 *
 * @details
 * The scalar three-pass recursion of `articulus::mass_matrix_inverse` evaluated per lane. The
 * working matrix is kept packed in the workspace (`nv * nv` packs per worker) and written out
 * once in the batch layout at the end; the scratch is allocated on the first call.
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; failed lanes' outputs become NaN, other lanes
 * are unaffected, and nothing throws.
 * @see articulus::mass_matrix_inverse
 */
// clang-format on

#include <articulus/algorithm/detail/core/mass_matrix_inverse.hpp>
#include <articulus/algorithm/detail/core/mass_matrix_inverse_mimic.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

        // Dispatch on whether the model has mimic joints, matching the `_impl<HasMimic>`
        // pattern used by rnea_pass/kinematics/jacobian: HasMimic = true runs the
        // constraint-embedding recursion of algorithm/detail/core/mass_matrix_inverse_mimic.hpp,
        // HasMimic = false the plain one.
        template <bool HasMimic, class T, int Width, class Storage>
        void mass_matrix_inverse_pass(
            const Model<T>& model, Workspace<T, Width>& workspace, T* Minv, Storage& storage)
        {
            if constexpr (HasMimic) {
                auto& clusters = workspace.mimic_storage();
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                            packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.storage = &storage;
                        context.mimic_storage = &clusters;
                        context.slot = worker;
                        articulus::detail::algorithm_core::mass_matrix_inverse_clustered(
                            context, Minv);
                        context.poison_matrix(Minv);
                    });
            } else {
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                            packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.storage = &storage;
                        context.slot = worker;
                        articulus::detail::algorithm_core::mass_matrix_inverse(context, Minv);
                        context.poison_matrix(Minv);
                    });
            }
        }

    } // namespace detail

    // Position-only, like the scalar backend: velocity, tau and external
    // forces never enter Minv.
    template <bool Validate, class T, int Width>
    void mass_matrix_inverse_impl(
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
        detail::compute_dynamics_kinematics(model, workspace, q);
        auto& storage = workspace.minv_storage();

        if (model.num_mimic_joints() > 0) {
            detail::mass_matrix_inverse_pass<true>(model, workspace, Minv, storage);
        } else {
            detail::mass_matrix_inverse_pass<false>(model, workspace, Minv, storage);
        }
    }

    // clang-format off
    /**
     * @brief Compute one dense row-major @f$n_v\times n_v@f$ inverse mass matrix per environment.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (its Minv scratch is allocated on first use).
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param Minv Output, `Minv[(row * nv + column) * batch_size + env]`, symmetric, fully written.
     *
     * The output uses entry-major/environment-fastest storage and derivative
     * scratch is allocated lazily by the SIMD workspace.
     *
     * @math @f$(M^{-1})_{ic}=D_i^{-1}u_i^{(c)}-D_i^{-1}U_i^{\mathsf
     * T}\,{}^{i}X_{p(i)}A^{(c)}_{p(i)}@f$ per column
     * @f$c@f$: a leaves-to-root pass for the subtree part and a root-to-leaves pass for the
     * ancestor correction; only the upper triangle is computed and mirrored (see
     * `articulus::mass_matrix_inverse`).
     * @impl The scratch is indexed by *worker thread* (one slot each), not by packed robot, so a
     * large batch does not stream megabytes of scratch through the caches.
     * @hint The first call allocates the scratch; later calls do not allocate.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* Minv)
    {
        mass_matrix_inverse_impl<true>(model, workspace, q, Minv);
    }

    // clang-format off
    /**
     * @overload
     * @brief `mass_matrix_inverse` on a `Batch`: reads `q` from the batch's own packed storage.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(const Model<T>& model, Batch<T, Width>& batch, T* Minv)
    {
        mass_matrix_inverse_impl<false>(model, batch.workspace(), batch.q_data(), Minv);
    }

    // clang-format off
    /**
     * @overload
     * @brief `mass_matrix_inverse` on a `BatchView` over caller-owned state (no copy; `q`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(const Model<T>& model, BatchView<T, Width>& batch, T* Minv)
    {
        mass_matrix_inverse_impl<false>(model, batch.workspace(), batch.q_data(), Minv);
    }

} // namespace articulus::simd
