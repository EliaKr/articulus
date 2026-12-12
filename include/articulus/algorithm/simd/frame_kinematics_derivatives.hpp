#pragma once

// clang-format off
/**
 * @file frame_kinematics_derivatives.hpp
 * @brief Packed CPU SIMD closed-form single-walk dense derivatives of frame velocity and acceleration.
 *
 * @see articulus::frame_velocity_derivatives, articulus::frame_acceleration_derivatives
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_derivatives_pass(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, T* dv_dq, T* dv_dv, T* da_dq, T* da_dv, T* da_da, T* velocity,
            T* acceleration, ReferenceFrame reference)
        {
            const int nv = model.nv();
            const std::size_t entries = static_cast<std::size_t>(workspace.batch_size())
                * static_cast<std::size_t>(frame_count) * static_cast<std::size_t>(nv) * 6;
            for (T* matrix : { dv_dq, dv_dv, da_dq, da_dv, da_da }) {
                if (matrix != nullptr) {
                    std::fill(matrix, matrix + entries, T(0));
                }
            }
            const bool need_accel = (da_dq != nullptr) || (da_dv != nullptr) || (da_da != nullptr)
                || (acceleration != nullptr);
            const bool need_vel
                = (dv_dq != nullptr) || (dv_dv != nullptr) || (velocity != nullptr) || need_accel;
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    articulus::detail::algorithm_core::frame_kinematics_derivatives_forward(
                        context, support, support_count, need_vel, need_accel);
                    context.frame_blocks = frame_count;
                    articulus::detail::algorithm_core::frame_kinematics_derivatives_primals(
                        context, frames, frame_count, velocity, acceleration, reference);
                    context.frame_blocks = frame_count * nv;
                    articulus::detail::algorithm_core::frame_kinematics_derivatives_columns(context,
                        frames, frame_count, nv, dv_dq, dv_dv, da_dq, da_dv, da_da, reference);
                });
        }

        template <class T, int Width>
        void frame_kinematics_derivatives_dispatch(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, T* dv_dq, T* dv_dv, T* da_dq, T* da_dv, T* da_da, T* velocity,
            T* acceleration, ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
#endif
            if (frame_count == 0 || workspace.batch_size() == 0) {
                return;
            }
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_derivatives_pass<true>(model, workspace, q, v, a, frames,
                    frame_count, dv_dq, dv_dv, da_dq, da_dv, da_da, velocity, acceleration,
                    reference);
            } else {
                frame_kinematics_derivatives_pass<false>(model, workspace, q, v, a, frames,
                    frame_count, dv_dq, dv_dv, da_dq, da_dv, da_da, velocity, acceleration,
                    reference);
            }
        }

    } // namespace detail

    /** @brief Packed SIMD dense derivatives of frame spatial velocity in `(q, v)`. */
    template <class T, int Width = native_width_v<T>>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const int* frames, int frame_count, T* dv_dq, T* dv_dv,
        T* velocity = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_derivatives_dispatch(model, workspace, q, v,
            static_cast<const T*>(nullptr), frames, frame_count, dv_dq, dv_dv,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), static_cast<T*>(nullptr), velocity,
            static_cast<T*>(nullptr), reference);
    }

    /** @overload @brief Single frame overload. */
    template <class T, int Width = native_width_v<T>>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, int frame, T* dv_dq, T* dv_dv, T* velocity = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity_derivatives(
            model, workspace, q, v, &frame, 1, dv_dq, dv_dv, velocity, reference);
    }

    /** @brief Packed SIMD dense derivatives of frame spatial acceleration in `(q, v, a)`. */
    template <class T, int Width = native_width_v<T>>
    void frame_acceleration_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, const int* frames, int frame_count, T* da_dq, T* da_dv,
        T* da_da, T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_derivatives_dispatch(model, workspace, q, v, a, frames,
            frame_count, static_cast<T*>(nullptr), static_cast<T*>(nullptr), da_dq, da_dv, da_da,
            static_cast<T*>(nullptr), acceleration, reference);
    }

    /** @overload @brief Single frame overload. */
    template <class T, int Width = native_width_v<T>>
    void frame_acceleration_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, int frame, T* da_dq, T* da_dv, T* da_da,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration_derivatives(
            model, workspace, q, v, a, &frame, 1, da_dq, da_dv, da_da, acceleration, reference);
    }

} // namespace articulus::simd
