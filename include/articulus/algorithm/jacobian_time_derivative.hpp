#pragma once

// clang-format off
/**
 * @file jacobian_time_derivative.hpp
 * @brief Time derivatives of the body and frame geometric Jacobians.
 *
 * Same layout and reference conventions as `body_jacobian` / `frame_jacobian`
 * (@f$6\times n_v@f$, column-major, angular rows first; `output[6 * k + r]`). The result
 * @f$\dot J@f$ is the total time derivative of the matrix @f$J(q(t))@f$ along the motion with
 * velocity @f$v@f$, so that for the velocity @f$V=Jv@f$ expressed in the same convention
 * @f[ \frac{dV}{dt}=J\,a+\dot J\,v . @f]
 * For `Local` this is the body-frame spatial acceleration of `forward_accelerations`.
 *
 * @details
 * @math
 * A joint column in world axes and at the world origin, @f$s={}^{W}X_j\,{}^{j}S_k@f$, changes
 * only because its body moves: @f$\dot s=V_j\times s@f$, with @f$V_j@f$ the world-origin
 * velocity of the joint's body and @f$\times@f$ the spatial motion cross product. The reference
 * conventions differ in how the target enters:
 * - `World`: @f$\dot J_k=\dot s@f$.
 * - `LocalWorldAligned`: @f$J_k=(\omega,\,v_0+\omega\times p_T)@f$ with the target origin
 *   @f$p_T@f$, so @f$\dot J_k=(\dot\omega,\,\dot v_0+\dot\omega\times p_T+\omega\times\dot p_T)@f$
 *   and @f$\dot p_T=v_{0,T}+\omega_T\times p_T@f$.
 * - `Local`: @f$J_k={}^{T}X_W\,s@f$, and since @f${}^{T}\dot X_W\,s=-V_T\times({}^{T}X_Ws)@f$,
 *   @f$\dot J_k={}^{T}X_W\dot s-{}^{T}V_T\times J_k@f$.
 * A mimic joint adds its column, scaled by the multiplier, to its source's column, exactly as
 * in the Jacobian itself.
 *
 * @impl Only the support path of the target is visited. Requires the body poses and velocities.
 * `compute_jacobians_time_derivative` caches the rate @f$\dot s=V_j\times s@f$ of every joint column
 * (the counterpart of `compute_jacobians`, which it builds if needed); every derivative that reads
 * the workspace (these functions without `(q, v)`, and the COM Jacobian derivative) then reuses it
 * and only applies the target-dependent part.
 * @complexity @f$O(L)@f$ for support-path depth @f$L@f$ (plus @f$O(N_b)@f$ for the `(q, v)`
 * overloads, which compute all poses and velocities).
 * @hint Check against central differences of the Jacobian along
 * @f$q(t)=\mathrm{integrate}(q,tv)@f$, or against `forward_accelerations` with `a = 0`.
 *
 * @guide{math,Section "Center of mass and Jacobian time derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/jacobian_time_derivative_context.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void joint_jacobian_rates_impl(const ModelView<T>& model, Workspace<T>& workspace)
        {
            JacobianDerivativeContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(), false };
            algorithm_core::compute_joint_jacobian_rates(context);
        }

        template <class T>
        void compute_joint_jacobian_rates(const ModelView<T>& model, Workspace<T>& workspace)
        {
            if (model.nmimic > 0) {
                joint_jacobian_rates_impl<true>(model, workspace);
            } else {
                joint_jacobian_rates_impl<false>(model, workspace);
            }
        }

        template <bool HasMimic, class T>
        void target_jacobian_derivative_impl(const ModelView<T>& model, Workspace<T>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            JacobianDerivativeContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(),
                workspace.has_jacobian_rates() };
            algorithm_core::compute_target_jacobian_derivative(
                context, target_body, target_frame, output, reference);
        }

        template <class T>
        void compute_target_jacobian_derivative(const ModelView<T>& model, Workspace<T>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            if (model.nmimic > 0) {
                target_jacobian_derivative_impl<true>(
                    model, workspace, target_body, target_frame, output, reference);
            } else {
                target_jacobian_derivative_impl<false>(
                    model, workspace, target_body, target_frame, output, reference);
            }
        }

        template <bool HasMimic, class T>
        void bodies_jacobian_derivative_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const int* bodies, int body_count, T* output, ReferenceFrame reference)
        {
            JacobianDerivativeContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(),
                workspace.has_jacobian_rates() };
            algorithm_core::compute_bodies_jacobian_derivative(
                context, bodies, body_count, output, reference);
        }

        template <class T>
        void compute_bodies_jacobian_derivative(const ModelView<T>& model, Workspace<T>& workspace,
            const int* bodies, int body_count, T* output, ReferenceFrame reference)
        {
            if (model.nmimic > 0) {
                bodies_jacobian_derivative_impl<true>(
                    model, workspace, bodies, body_count, output, reference);
            } else {
                bodies_jacobian_derivative_impl<false>(
                    model, workspace, bodies, body_count, output, reference);
            }
        }

        template <bool HasMimic, class T>
        void frames_jacobian_derivative_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const int* frames, int frame_count, T* output, ReferenceFrame reference)
        {
            JacobianDerivativeContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(),
                workspace.has_jacobian_rates() };
            algorithm_core::compute_frames_jacobian_derivative(
                context, frames, frame_count, output, reference);
        }

        template <class T>
        void compute_frames_jacobian_derivative(const ModelView<T>& model, Workspace<T>& workspace,
            const int* frames, int frame_count, T* output, ReferenceFrame reference)
        {
            if (model.nmimic > 0) {
                frames_jacobian_derivative_impl<true>(
                    model, workspace, frames, frame_count, output, reference);
            } else {
                frames_jacobian_derivative_impl<false>(
                    model, workspace, frames, frame_count, output, reference);
            }
        }

        template <bool HasMimic, class T>
        void target_velocity_derivatives_impl(const ModelView<T>& model, Workspace<T>& workspace,
            int target_body, int target_frame, T* dv_dq, T* dv_dv, ReferenceFrame reference)
        {
            JacobianDerivativeContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(), false };
            algorithm_core::compute_target_velocity_derivatives(
                context, target_body, target_frame, dv_dq, dv_dv, reference);
        }

        template <class T>
        void compute_target_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
            int target_body, int target_frame, T* dv_dq, T* dv_dv, ReferenceFrame reference)
        {
            if (model.nmimic > 0) {
                target_velocity_derivatives_impl<true>(
                    model, workspace, target_body, target_frame, dv_dq, dv_dv, reference);
            } else {
                target_velocity_derivatives_impl<false>(
                    model, workspace, target_body, target_frame, dv_dq, dv_dv, reference);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute and cache the time derivative of every joint's world-expressed column.
     *
     * The counterpart of `compute_jacobians`: it stores @f$\dot s=V_j\times s@f$ for every joint
     * column @f$s@f$ (equation of Section "Center of mass and Jacobian time derivatives"), building
     * the joint Jacobian cache first if it is not valid. Later derivative queries that read the
     * workspace (`body_jacobian_time_derivative`, `frame_jacobian_time_derivative` and
     * `center_of_mass_jacobian_time_derivative` without `(q, v)`) reuse both caches and only apply
     * the target-dependent part, so the cost of each is the same as a Jacobian query.
     * Requires valid body poses and velocities; a repeated call with a valid cache returns
     * immediately. Recomputing the poses, velocities or accelerations invalidates the cache.
     *
     * @complexity @f$O(N_b)@f$.
     * @hint Worth it when many targets are queried for the same `(q, v)`.
     */
    // clang-format on
    template <class T>
    void compute_jacobians_time_derivative(const ModelView<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_velocities(workspace, 1);
#endif
        if (workspace.has_jacobian_rates()) {
            return;
        }
        compute_jacobians(model, workspace);
        detail::compute_joint_jacobian_rates(model, workspace);
        workspace.mark_jacobian_rates();
    }

    // clang-format off
    /**
     * @overload
     * @brief Compute the poses and velocities for `(q, v)`, then the joint Jacobian and
     * Jacobian-rate caches.
     */
    // clang-format on
    template <class T>
    void compute_jacobians_time_derivative(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        compute_jacobians_time_derivative(model, workspace);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `compute_jacobians_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void compute_jacobians_time_derivative(const Model<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians_time_derivative(model.view(), workspace);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `compute_jacobians_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void compute_jacobians_time_derivative(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians_time_derivative(model.view(), workspace, q, v);
    }

    // clang-format off
    /**
     * @brief Time derivative of a body's geometric Jacobian from cached poses and velocities.
     *
     * @param model Articulated model.
     * @param workspace Scratch holding valid body poses and velocities (`forward_velocities`).
     * @param body Target body index.
     * @param output Dense @f$6\times n_v@f$ column-major output.
     * @param reference `Local`, `LocalWorldAligned` (target origin) or `World` (world origin).
     * @math @f$dV/dt=J a+\dot J v@f$; see the file documentation.
     * @complexity @f$O(L)@f$ for support-path depth @f$L@f$.
     */
    // clang-format on
    template <class T>
    void body_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_target_jacobian_derivative(model, workspace, body, -1, output, reference);
    }

    // clang-format off
    /**
     * @overload
     * @brief Body Jacobian time derivative for `(q, v)`; computes all poses and velocities.
     */
    // clang-format on
    template <class T>
    void body_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_target_jacobian_derivative(model, workspace, body, -1, output, reference);
    }

    // clang-format off
    /**
     * @brief Time derivative of a registered frame's Jacobian from cached poses and velocities.
     *
     * The frame moves with its parent body; `Local` and `LocalWorldAligned` refer to the frame
     * origin, as in `frame_jacobian`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_target_jacobian_derivative(model, workspace, -1, frame, output, reference);
    }

    // clang-format off
    /**
     * @overload
     * @brief Frame Jacobian time derivative for `(q, v)`; computes all poses and velocities.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_target_jacobian_derivative(model, workspace, -1, frame, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `body_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_time_derivative(model.view(), workspace, body, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `body_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int body, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_time_derivative(model.view(), workspace, q, v, body, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_time_derivative(model.view(), workspace, frame, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_time_derivative(model.view(), workspace, q, v, frame, output, reference);
    }

    /** @brief Time derivatives of several bodies' Jacobians from cached poses and velocities;
     * layout `output[(body_index * nv + column) * 6 + row]`. */
    template <class T>
    void body_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (body_count < 0) {
            throw std::invalid_argument("Articulus body count must be non-negative");
        }
        for (int index = 0; index < body_count; ++index) {
            if (bodies == nullptr || bodies[index] < 0 || bodies[index] >= model.njoints) {
                throw std::out_of_range("Articulus body Jacobian index is out of range");
            }
        }
        detail::require_body_velocities(workspace, 1);
        detail::require_buffer(output,
            static_cast<std::size_t>(body_count) * 6 * static_cast<std::size_t>(model.nv),
            "Jacobian output");
#endif
        if (body_count == 0) {
            return;
        }
        if (body_count > 1 && !workspace.has_jacobian_rates()) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::compute_bodies_jacobian_derivative(
            model, workspace, bodies, body_count, output, reference);
    }

    /** @overload Computes poses and velocities for `(q, v)` once, then sweeps all bodies. */
    template <class T>
    void body_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (body_count < 0) {
            throw std::invalid_argument("Articulus body count must be non-negative");
        }
        for (int index = 0; index < body_count; ++index) {
            if (bodies == nullptr || bodies[index] < 0 || bodies[index] >= model.njoints) {
                throw std::out_of_range("Articulus body Jacobian index is out of range");
            }
        }
        detail::require_buffer(output,
            static_cast<std::size_t>(body_count) * 6 * static_cast<std::size_t>(model.nv),
            "Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        if (body_count == 0) {
            return;
        }
        if (body_count > 1) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::compute_bodies_jacobian_derivative(
            model, workspace, bodies, body_count, output, reference);
    }

    /** @brief Time derivatives of several frames' Jacobians from cached poses and velocities;
     * layout `output[(frame_index * nv + column) * 6 + row]`. */
    template <class T>
    void frame_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame_count < 0) {
            throw std::invalid_argument("Articulus frame count must be non-negative");
        }
        for (int index = 0; index < frame_count; ++index) {
            if (frames == nullptr || frames[index] < 0 || frames[index] >= model.nframes) {
                throw std::out_of_range("Articulus frame Jacobian index is out of range");
            }
        }
        detail::require_body_velocities(workspace, 1);
        detail::require_buffer(output,
            static_cast<std::size_t>(frame_count) * 6 * static_cast<std::size_t>(model.nv),
            "Jacobian output");
#endif
        if (frame_count == 0) {
            return;
        }
        if (frame_count > 1 && !workspace.has_jacobian_rates()) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::compute_frames_jacobian_derivative(
            model, workspace, frames, frame_count, output, reference);
    }

    /** @overload Computes poses and velocities for `(q, v)` once, then sweeps all frames. */
    template <class T>
    void frame_jacobian_time_derivative(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (frame_count < 0) {
            throw std::invalid_argument("Articulus frame count must be non-negative");
        }
        for (int index = 0; index < frame_count; ++index) {
            if (frames == nullptr || frames[index] < 0 || frames[index] >= model.nframes) {
                throw std::out_of_range("Articulus frame Jacobian index is out of range");
            }
        }
        detail::require_buffer(output,
            static_cast<std::size_t>(frame_count) * 6 * static_cast<std::size_t>(model.nv),
            "Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        if (frame_count == 0) {
            return;
        }
        if (frame_count > 1) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::compute_frames_jacobian_derivative(
            model, workspace, frames, frame_count, output, reference);
    }

    /** @overload */
    template <class T>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace,
        const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_time_derivative(
            model.view(), workspace, bodies, body_count, output, reference);
    }

    /** @overload */
    template <class T>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_time_derivative(
            model.view(), workspace, q, v, bodies, body_count, output, reference);
    }

    /** @overload */
    template <class T>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace,
        const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_time_derivative(
            model.view(), workspace, frames, frame_count, output, reference);
    }

    /** @overload */
    template <class T>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_time_derivative(
            model.view(), workspace, q, v, frames, frame_count, output, reference);
    }

    // clang-format off
    /**
     * @brief Dense velocity derivatives @f$\partial V/\partial q@f$ and @f$\partial V/\partial v@f$
     * of a body from cached poses and velocities.
     *
     * Both outputs are @f$6\times n_v@f$ column-major with angular rows first (`output[6 * k + r]`);
     * either may be `nullptr`. Configuration derivatives use the right-trivialized tangent.
     */
    // clang-format on
    template <class T>
    void body_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, int body,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
        if (dv_dq != nullptr) {
            detail::require_buffer(dv_dq, static_cast<std::size_t>(6) * model.nv, "dv_dq output");
        }
        if (dv_dv != nullptr) {
            detail::require_buffer(dv_dv, static_cast<std::size_t>(6) * model.nv, "dv_dv output");
        }
#endif
        detail::compute_target_velocity_derivatives(
            model, workspace, body, -1, dv_dq, dv_dv, reference);
    }

    /** @overload Computes poses and velocities for `(q, v)` first. */
    template <class T>
    void body_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int body, T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body index is out of range");
        }
        if (dv_dq != nullptr) {
            detail::require_buffer(dv_dq, static_cast<std::size_t>(6) * model.nv, "dv_dq output");
        }
        if (dv_dv != nullptr) {
            detail::require_buffer(dv_dv, static_cast<std::size_t>(6) * model.nv, "dv_dv output");
        }
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_target_velocity_derivatives(
            model, workspace, body, -1, dv_dq, dv_dv, reference);
    }

    // clang-format off
    /**
     * @brief Dense velocity derivatives @f$\partial V/\partial q@f$ and @f$\partial V/\partial v@f$
     * of a registered frame from cached poses and velocities.
     *
     * Both outputs are @f$6\times n_v@f$ column-major with angular rows first (`output[6 * k + r]`);
     * either may be `nullptr`. Configuration derivatives use the right-trivialized tangent.
     */
    // clang-format on
    template <class T>
    void frame_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, int frame,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
        if (dv_dq != nullptr) {
            detail::require_buffer(dv_dq, static_cast<std::size_t>(6) * model.nv, "dv_dq output");
        }
        if (dv_dv != nullptr) {
            detail::require_buffer(dv_dv, static_cast<std::size_t>(6) * model.nv, "dv_dv output");
        }
#endif
        detail::compute_target_velocity_derivatives(
            model, workspace, -1, frame, dv_dq, dv_dv, reference);
    }

    /** @overload Computes poses and velocities for `(q, v)` first. */
    template <class T>
    void frame_velocity_derivatives(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int frame, T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame index is out of range");
        }
        if (dv_dq != nullptr) {
            detail::require_buffer(dv_dq, static_cast<std::size_t>(6) * model.nv, "dv_dq output");
        }
        if (dv_dv != nullptr) {
            detail::require_buffer(dv_dv, static_cast<std::size_t>(6) * model.nv, "dv_dv output");
        }
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_target_velocity_derivatives(
            model, workspace, -1, frame, dv_dq, dv_dv, reference);
    }

    /** @overload */
    template <class T>
    void body_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, int body,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_velocity_derivatives(model.view(), workspace, body, dv_dq, dv_dv, reference);
    }

    /** @overload */
    template <class T>
    void body_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int body, T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_velocity_derivatives(model.view(), workspace, q, v, body, dv_dq, dv_dv, reference);
    }

    /** @overload */
    template <class T>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, int frame,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_velocity_derivatives(model.view(), workspace, frame, dv_dq, dv_dv, reference);
    }

    /** @overload */
    template <class T>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, int frame, T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_velocity_derivatives(model.view(), workspace, q, v, frame, dv_dq, dv_dv, reference);
    }

} // namespace articulus
