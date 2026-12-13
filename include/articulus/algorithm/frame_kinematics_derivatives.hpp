#pragma once

// clang-format off
/**
 * @file frame_kinematics_derivatives.hpp
 * @brief Closed-form single-walk dense derivatives of frame spatial velocity and acceleration.
 *
 * @details
 * Computes the @f$6\times n_v@f$ Jacobians (column-major per frame: `out[(f * nv + col) * 6 + row]`,
 * matching `frame_jacobian`) of frame spatial velocity @f$\partial v_f/\partial(q, v)@f$ and
 * gravity-free spatial acceleration @f$\partial a_f/\partial(q, v, a)@f$ for one or more frames
 * in a single ancestor-only traversal (`O(depth)` per frame).
 *
 * @see frame_kinematics.hpp, frame_kinematics_jvp.hpp, frame_kinematics_vjp.hpp, jacobian.hpp
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void frame_kinematics_derivatives_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count, T* dv_dq,
            T* dv_dv, T* da_dq, T* da_dv, T* da_da, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
            const std::size_t entries
                = static_cast<std::size_t>(frame_count) * static_cast<std::size_t>(model.nv) * 6;
            for (T* matrix : { dv_dq, dv_dv, da_dq, da_dv, da_da }) {
                if (matrix != nullptr) {
                    std::fill(matrix, matrix + entries, T(0));
                }
            }
            const bool need_accel = (da_dq != nullptr) || (da_dv != nullptr) || (da_da != nullptr)
                || (acceleration != nullptr);
            const bool need_vel
                = (dv_dq != nullptr) || (dv_dv != nullptr) || (velocity != nullptr) || need_accel;
            const int support
                = compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = frame_kinematics_context<HasMimic>(model, workspace, v, a);
            algorithm_core::frame_kinematics_derivatives_forward(
                context, workspace.frame_support.data(), support, need_vel, need_accel);
            algorithm_core::frame_kinematics_derivatives_primals(
                context, frames, frame_count, velocity, acceleration, reference);
            algorithm_core::frame_kinematics_derivatives_columns(context, frames, frame_count,
                model.nv, dv_dq, dv_dv, da_dq, da_dv, da_da, reference);
        }

        template <class T>
        void frame_kinematics_derivatives_dispatch(const ModelView<T>& model,
            Workspace<T>& workspace, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, T* dv_dq, T* dv_dv, T* da_dq, T* da_dv, T* da_da, T* velocity,
            T* acceleration, ReferenceFrame reference)
        {
            check_frame_list(model, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
            if (frame_count == 0) {
                return;
            }
            if (model.nmimic > 0) {
                frame_kinematics_derivatives_impl<true>(model, workspace, q, v, a, frames,
                    frame_count, dv_dq, dv_dv, da_dq, da_dv, da_da, velocity, acceleration,
                    reference);
            } else {
                frame_kinematics_derivatives_impl<false>(model, workspace, q, v, a, frames,
                    frame_count, dv_dq, dv_dv, da_dq, da_dv, da_da, velocity, acceleration,
                    reference);
            }
        }

    } // namespace detail

    /** @brief Dense derivatives of frame spatial velocity in `(q, v)` for `frame_count` frames. */
    template <class T>
    void frame_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const int* frames, int frame_count, T* dv_dq, T* dv_dv, T* velocity = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_derivatives_dispatch(model, workspace, q, v,
            static_cast<const T*>(nullptr), frames, frame_count, dv_dq, dv_dv,
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), static_cast<T*>(nullptr), velocity,
            static_cast<T*>(nullptr), reference);
    }

    /** @overload */
    template <class T>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const int* frames, int frame_count, T* dv_dq, T* dv_dv, T* velocity = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_velocity_derivatives(
            model.view(), workspace, q, v, frames, frame_count, dv_dq, dv_dv, velocity, reference);
    }

    /** @brief Single frame overload. @overload */
    template <class T>
    void frame_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int frame, T* dv_dq, T* dv_dv, T* velocity = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity_derivatives(
            model, workspace, q, v, &frame, 1, dv_dq, dv_dv, velocity, reference);
    }

    /** @overload */
    template <class T>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int frame, T* dv_dq, T* dv_dv, T* velocity = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity_derivatives(
            model, workspace, q, v, &frame, 1, dv_dq, dv_dv, velocity, reference);
    }

    /** @brief Dense derivatives of frame spatial acceleration in `(q, v, a)` for `frame_count`
     * frames. */
    template <class T>
    void frame_acceleration_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, const int* frames, int frame_count, T* da_dq, T* da_dv,
        T* da_da, T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_derivatives_dispatch(model, workspace, q, v, a, frames,
            frame_count, static_cast<T*>(nullptr), static_cast<T*>(nullptr), da_dq, da_dv, da_da,
            static_cast<T*>(nullptr), acceleration, reference);
    }

    /** @overload */
    template <class T>
    void frame_acceleration_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, T* da_dq, T* da_dv, T* da_da,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_acceleration_derivatives(model.view(), workspace, q, v, a, frames, frame_count, da_dq,
            da_dv, da_da, acceleration, reference);
    }

    /** @brief Single frame overload. @overload */
    template <class T>
    void frame_acceleration_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* a, int frame, T* da_dq, T* da_dv, T* da_da,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration_derivatives(
            model, workspace, q, v, a, &frame, 1, da_dq, da_dv, da_da, acceleration, reference);
    }

    /** @overload */
    template <class T>
    void frame_acceleration_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, int frame, T* da_dq, T* da_dv, T* da_da, T* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration_derivatives(
            model, workspace, q, v, a, &frame, 1, da_dq, da_dv, da_da, acceleration, reference);
    }

} // namespace articulus
