#pragma once

/** @file mass_matrix_inverse.hpp @brief Packed CPU SIMD inverse mass matrices. */

#include <articulus/algorithm/detail/core/mass_matrix_inverse.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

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

        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                packed_robot, nullptr, nullptr, nullptr, nullptr };
            context.storage = &storage;
            context.slot = worker;
            articulus::detail::algorithm_core::mass_matrix_inverse(context, Minv);
            context.poison_matrix(Minv);
        });
    }

    // Dense nv x nv inverse of the joint-space mass matrix for every robot,
    // in the same batch layout as crba(): Minv[(row * nv + column) *
    // batch_size + environment]. The first call allocates the Minv scratch.
    /**
     * @brief Compute one dense row-major \f$n_v\times n_v\f$ inverse mass matrix per environment.
     *
     * The output uses entry-major/environment-fastest storage and derivative
     * scratch is allocated lazily by the SIMD workspace.
     */
    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* Minv)
    {
        mass_matrix_inverse_impl<true>(model, workspace, q, Minv);
    }

    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(const Model<T>& model, Batch<T, Width>& batch, T* Minv)
    {
        mass_matrix_inverse_impl<false>(model, batch.workspace(), batch.q_data(), Minv);
    }

    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse(const Model<T>& model, BatchView<T, Width>& batch, T* Minv)
    {
        mass_matrix_inverse_impl<false>(model, batch.workspace(), batch.q_data(), Minv);
    }

} // namespace articulus::simd
