#pragma once

// clang-format off
/**
 * @file centroidal_derivatives.hpp
 * @brief Packed CPU SIMD dense derivatives: see `algorithm/centroidal_derivatives.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void centroidal_derivatives_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? 1 : 0;
                    articulus::detail::algorithm_core::centroidal_dynamics_derivatives(
                        context, pack_v, pack_a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        void centroidal_derivatives_run(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            require_coordinate_arrays(model, workspace, v, a);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                centroidal_derivatives_pass<true, Layout>(
                    model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
            } else {
                centroidal_derivatives_pass<false, Layout>(
                    model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief See `articulus::centroidal_dynamics_derivatives`, each
     * `array[(column * 6 + entry) * batch + robot]`.
     */
    // clang-format on
    template <class T, int Width>
    void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
    {
        detail::centroidal_derivatives_run<ArrayLayout::coordinate_major>(
            model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void centroidal_dynamics_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, T* dh_dq, T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            detail::centroidal_derivatives_run<ArrayLayout::robot_major>(
                model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        }

    } // namespace robot_major

} // namespace articulus::simd
