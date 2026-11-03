#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/center_of_mass_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void center_of_mass_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? nv : 0;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                        context, jacobian, jacobian_tangent);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        void center_of_mass_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(model.nv()) * 3 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(jacobian_tangent, entries, T(0));
            }
            if (model.num_mimic_joints() > 0) {
                center_of_mass_jacobian_jvp_pass<true, Layout>(
                    model, workspace, q, dq, jacobian, jacobian_tangent);
            } else {
                center_of_mass_jacobian_jvp_pass<false, Layout>(
                    model, workspace, q, dq, jacobian, jacobian_tangent);
            }
        }

    } // namespace detail

    /** @brief See `articulus::center_of_mass_jacobian_jvp`: `array[(column * 3 + component) * batch
     * + robot]`. */
    template <class T, int Width>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* dq, T* jacobian, T* jacobian_tangent)
    {
        detail::center_of_mass_jacobian_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, dq, jacobian, jacobian_tangent);
    }

    namespace robot_major
    {

        /** @brief `array[robot * nv * 3 + column * 3 + component]`. */
        template <class T, int Width>
        void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent)
        {
            detail::center_of_mass_jacobian_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q, dq, jacobian, jacobian_tangent);
        }

    } // namespace robot_major

} // namespace articulus::simd
