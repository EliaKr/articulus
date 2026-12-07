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

        template <bool HasMimic, class T, int Width>
        void center_of_mass_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
        {
            const int nv = model.nv();
            if (tangent_group <= 1) {
                for_each_block_pack<HasMimic>(model, workspace, q,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                        const T* pack_dq = block.input(dq, nv);
                        DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr };
                        context.slot = worker;
                        block.attach(context);
                        context.frame_blocks = nv;
                        context.dq_input = pack_dq;
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, jacobian, jacobian_tangent);
                    });
                return;
            }
            const std::size_t stride = static_cast<std::size_t>(nv) * 3;
            const int robots = workspace.batch_size();
            std::vector<T> dj_tmp(
                jacobian_tangent != nullptr ? static_cast<std::size_t>(robots) * stride : 0);
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    if (jacobian != nullptr) {
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, jacobian, static_cast<T*>(nullptr));
                    }
                    if (jacobian_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        for (int lane = 0; lane < lanes; ++lane) {
                            std::fill_n(
                                dj_tmp.data() + static_cast<std::size_t>(base + lane) * stride,
                                stride, T(0));
                        }
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, static_cast<T*>(nullptr), dj_tmp.data());
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            std::copy_n(dj_tmp.data() + static_cast<std::size_t>(robot) * stride,
                                stride,
                                jacobian_tangent
                                    + (static_cast<std::size_t>(robot) * tangent_group + j)
                                        * stride);
                        }
                    }
                });
        }

        template <class T, int Width>
        void center_of_mass_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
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
                std::fill_n(
                    jacobian_tangent, entries * static_cast<std::size_t>(tangent_group), T(0));
            }
            if (model.num_mimic_joints() > 0) {
                center_of_mass_jacobian_jvp_pass<true>(
                    model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
            } else {
                center_of_mass_jacobian_jvp_pass<false>(
                    model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
            }
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::center_of_mass_jacobian_jvp`: `array[(column * 3 + component) * batch + robot]`. */
    // clang-format on
    template <class T, int Width>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
    {
        detail::center_of_mass_jacobian_jvp_impl(
            model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
    }

} // namespace articulus::simd
