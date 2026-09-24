#pragma once

/** @file crba.hpp @brief Packed CPU SIMD dense joint-space mass matrices. */

#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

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
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, workspace, q);

            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot, nullptr, nullptr, nullptr, nullptr };
                articulus::detail::algorithm_core::crba_world(context, M);
            });
        }

    } // namespace detail

    // Dense nv x nv joint-space mass matrix M(q) for every robot in the
    // batch. Row-major per robot, entry-major with a batch-fastest dimension
    // across robots: M[(row * nv + column) * batch_size + environment].
    /**
     * @brief Compute one dense row-major \f$n_v\times n_v\f$ mass matrix per environment.
     *
     * The output is entry-major/environment-fastest:
     * `M[(row * nv + column) * batch_size + environment]`.
     */
    template <class T, int Width = native_width_v<T>>
    void crba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* M)
    {
        detail::crba_impl<true>(model, workspace, q, M);
    }

    template <class T, int Width = native_width_v<T>>
    void crba(const Model<T>& model, Batch<T, Width>& batch, T* M)
    {
        detail::crba_impl<false>(model, batch.workspace(), batch.q_data(), M);
    }

    template <class T, int Width = native_width_v<T>>
    void crba(const Model<T>& model, BatchView<T, Width>& batch, T* M)
    {
        detail::crba_impl<false>(model, batch.workspace(), batch.q_data(), M);
    }

} // namespace articulus::simd
