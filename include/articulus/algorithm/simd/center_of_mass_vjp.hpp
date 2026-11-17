#pragma once

// clang-format off
/**
 * @file center_of_mass_vjp.hpp
 * @brief Packed CPU SIMD cotangents: see `algorithm/center_of_mass_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void center_of_mass_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* com_bar, T* q_bar)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = 1;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::center_of_mass_vjp(context, com_bar);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <bool HasMimic, class T, int Width>
        void center_of_mass_jacobian_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* jacobian_bar, T* q_bar)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::center_of_mass_jacobian_vjp(
                        context, jacobian_bar);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <class T, int Width>
        void center_of_mass_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* jacobian_bar, T* q_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                center_of_mass_jacobian_vjp_pass<true>(
                    model, workspace, q, jacobian_bar, q_bar);
            } else {
                center_of_mass_jacobian_vjp_pass<false>(
                    model, workspace, q, jacobian_bar, q_bar);
            }
        }

        template <class T, int Width>
        void center_of_mass_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* com_bar, T* q_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                center_of_mass_vjp_pass<true>(model, workspace, q, com_bar, q_bar);
            } else {
                center_of_mass_vjp_pass<false>(model, workspace, q, com_bar, q_bar);
            }
        }

    } // namespace detail

    /**
     * @brief See `articulus::center_of_mass_vjp`: `com_bar[robot * force_dimension + entry]`, and
     * `q_bar` in the layout of `v`.
     */
    // clang-format on
    template <class T, int Width>
    void center_of_mass_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* com_bar, T* q_bar)
    {
        detail::center_of_mass_vjp_impl(
            model, workspace, q, com_bar, q_bar);
    }

    /** @brief See `articulus::center_of_mass_jacobian_vjp`, with the same layout. */
    template <class T, int Width>
    void center_of_mass_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* jacobian_bar, T* q_bar)
    {
        detail::center_of_mass_jacobian_vjp_impl(
            model, workspace, q, jacobian_bar, q_bar);
    }


} // namespace articulus::simd
