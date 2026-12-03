#pragma once

// clang-format off
/**
 * @file jacobian_time_derivative.hpp
 * @brief Packed CPU SIMD time derivatives of the body and frame geometric Jacobians.
 *
 * Same conventions as the scalar `algorithm/jacobian_time_derivative.hpp` and the same output
 * layout as the batched Jacobians (robot-major, each robot's column-major). Requires the body poses
 * and velocities; the `(q, v)` overloads compute them.
 */
// clang-format on

#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/simd/detail/jacobian_time_derivative_context.hpp>
#include <articulus/algorithm/simd/jacobian.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>

namespace articulus::simd
{
    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void joint_jacobian_rates_pass(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                JacobianDerivativeContext<T, Width, HasMimic> context { model, workspace,
                    packed_robot };
                articulus::detail::algorithm_core::compute_joint_jacobian_rates(context);
            });
        }

        template <class T, int Width>
        void compute_joint_jacobian_rates(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            if (model.num_mimic_joints() > 0) {
                joint_jacobian_rates_pass<true>(model, workspace);
            } else {
                joint_jacobian_rates_pass<false>(model, workspace);
            }
        }

        template <bool HasMimic, class T, int Width>
        void target_jacobian_derivative_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            const std::array<TileOutput<T>, 1> outputs {
                { { output, static_cast<std::size_t>(6) * model.nv(), TileStart::overwrite } }
            };
            for_each_output_tile(
                workspace, outputs, [&](int packed_robot, int, const OutputTile<T, 1>& tile) {
                    JacobianDerivativeContext<T, Width, HasMimic> context { model, workspace,
                        packed_robot };
                    tile.attach(context);
                    articulus::detail::algorithm_core::compute_target_jacobian_derivative(
                        context, target_body, target_frame, tile.output(0), reference);
                });
        }

        template <class T, int Width>
        void target_jacobian_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            if (model.num_mimic_joints() > 0) {
                target_jacobian_derivative_pass<true>(
                    model, workspace, target_body, target_frame, output, reference);
            } else {
                target_jacobian_derivative_pass<false>(
                    model, workspace, target_body, target_frame, output, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void bodies_jacobian_derivative_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* bodies, int body_count, T* output, ReferenceFrame reference)
        {
            const std::array<TileOutput<T>, 1> outputs {
                { { output,
                    static_cast<std::size_t>(body_count) * 6
                        * static_cast<std::size_t>(model.nv()),
                    TileStart::overwrite } }
            };
            for_each_output_tile(
                workspace, outputs, [&](int packed_robot, int, const OutputTile<T, 1>& tile) {
                    JacobianDerivativeContext<T, Width, HasMimic> context { model, workspace,
                        packed_robot };
                    tile.attach(context);
                    articulus::detail::algorithm_core::compute_bodies_jacobian_derivative(
                        context, bodies, body_count, tile.output(0), reference);
                });
        }

        template <class T, int Width>
        void bodies_jacobian_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* bodies, int body_count, T* output, ReferenceFrame reference)
        {
            if (model.num_mimic_joints() > 0) {
                bodies_jacobian_derivative_pass<true>(
                    model, workspace, bodies, body_count, output, reference);
            } else {
                bodies_jacobian_derivative_pass<false>(
                    model, workspace, bodies, body_count, output, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void frames_jacobian_derivative_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* frames, int frame_count, T* output, ReferenceFrame reference)
        {
            const std::array<TileOutput<T>, 1> outputs {
                { { output,
                    static_cast<std::size_t>(frame_count) * 6
                        * static_cast<std::size_t>(model.nv()),
                    TileStart::overwrite } }
            };
            for_each_output_tile(
                workspace, outputs, [&](int packed_robot, int, const OutputTile<T, 1>& tile) {
                    JacobianDerivativeContext<T, Width, HasMimic> context { model, workspace,
                        packed_robot };
                    tile.attach(context);
                    articulus::detail::algorithm_core::compute_frames_jacobian_derivative(
                        context, frames, frame_count, tile.output(0), reference);
                });
        }

        template <class T, int Width>
        void frames_jacobian_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* frames, int frame_count, T* output, ReferenceFrame reference)
        {
            if (model.num_mimic_joints() > 0) {
                frames_jacobian_derivative_pass<true>(
                    model, workspace, frames, frame_count, output, reference);
            } else {
                frames_jacobian_derivative_pass<false>(
                    model, workspace, frames, frame_count, output, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void target_velocity_derivatives_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* dv_dq, T* dv_dv, ReferenceFrame reference)
        {
            const std::size_t entries = static_cast<std::size_t>(6) * model.nv();
            const std::array<TileOutput<T>, 2> outputs { { { dv_dq, entries, TileStart::overwrite },
                { dv_dv, entries, TileStart::overwrite } } };
            for_each_output_tile(
                workspace, outputs, [&](int packed_robot, int, const OutputTile<T, 2>& tile) {
                    JacobianDerivativeContext<T, Width, HasMimic> context { model, workspace,
                        packed_robot };
                    tile.attach(context);
                    articulus::detail::algorithm_core::compute_target_velocity_derivatives(context,
                        target_body, target_frame, tile.output(0), tile.output(1), reference);
                });
        }

        template <class T, int Width>
        void target_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* dv_dq, T* dv_dv, ReferenceFrame reference)
        {
            if (model.num_mimic_joints() > 0) {
                target_velocity_derivatives_pass<true>(
                    model, workspace, target_body, target_frame, dv_dq, dv_dv, reference);
            } else {
                target_velocity_derivatives_pass<false>(
                    model, workspace, target_body, target_frame, dv_dq, dv_dv, reference);
            }
        }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        template <class T, int Width>
        void validate_derivative_target(const Model<T>& model, const Workspace<T, Width>& workspace,
            int target_body, int target_frame, const T* output, ReferenceFrame reference)
        {
            validate_target_jacobian(
                model, workspace, target_body, target_frame, output, reference);
        }

        template <class T, int Width>
        void validate_derivative_bodies(const Model<T>& model, const Workspace<T, Width>& workspace,
            const int* bodies, int body_count, const T* output, ReferenceFrame reference)
        {
            articulus::detail::require_valid_reference_frame(reference);
            validate_workspace(model, workspace);
            if (body_count < 0) {
                throw std::invalid_argument("Articulus SIMD body count must be non-negative");
            }
            for (int index = 0; index < body_count; ++index) {
                if (bodies == nullptr || bodies[index] < 0 || bodies[index] >= model.num_bodies()) {
                    throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
                }
            }
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(body_count) * 6 * static_cast<std::size_t>(model.nv())
                    * static_cast<std::size_t>(workspace.batch_size()),
                "Jacobian output");
        }

        template <class T, int Width>
        void validate_derivative_frames(const Model<T>& model, const Workspace<T, Width>& workspace,
            const int* frames, int frame_count, const T* output, ReferenceFrame reference)
        {
            articulus::detail::require_valid_reference_frame(reference);
            validate_workspace(model, workspace);
            if (frame_count < 0) {
                throw std::invalid_argument("Articulus SIMD frame count must be non-negative");
            }
            for (int index = 0; index < frame_count; ++index) {
                if (frames == nullptr || frames[index] < 0 || frames[index] >= model.num_frames()) {
                    throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
                }
            }
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(frame_count) * 6 * static_cast<std::size_t>(model.nv())
                    * static_cast<std::size_t>(workspace.batch_size()),
                "Jacobian output");
        }

        template <class T, int Width>
        void validate_velocity_derivatives_target(const Model<T>& model,
            const Workspace<T, Width>& workspace, int target_body, int target_frame, const T* dv_dq,
            const T* dv_dv, ReferenceFrame reference)
        {
            articulus::detail::require_valid_reference_frame(reference);
            validate_workspace(model, workspace);
            if (target_frame >= 0) {
                if (target_frame >= model.num_frames()) {
                    throw std::out_of_range("Articulus frame index is out of range");
                }
            } else if (target_body < 0 || target_body >= model.num_bodies()) {
                throw std::out_of_range("Articulus body index is out of range");
            }
            const std::size_t entries
                = static_cast<std::size_t>(workspace.batch_size()) * 6 * model.nv();
            if (dv_dq != nullptr) {
                articulus::detail::require_buffer(dv_dq, entries, "dv_dq output");
            }
            if (dv_dv != nullptr) {
                articulus::detail::require_buffer(dv_dv, entries, "dv_dv output");
            }
        }
#endif

    } // namespace detail

    // Compute and cache the time derivative of every joint's world-expressed column (the
    // counterpart of `compute_jacobians`, which it builds when the joint Jacobian cache is not
    // valid). Needs the body poses and velocities. Later derivative queries that read the workspace
    // (the functions below without `(q, v)`, and the COM Jacobian derivative) reuse both caches.
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error(
                "Body velocities must be computed before the Jacobian time derivatives");
        }
#endif
        if (workspace.has_jacobian_rates()) {
            return;
        }
        compute_jacobians(model, workspace);
        detail::compute_joint_jacobian_rates(model, workspace);
        workspace.mark_jacobian_rates();
    }

    // The same from `(q, v)`: computes the body poses and velocities first.
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians_time_derivative(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        compute_jacobians_time_derivative(model, workspace);
    }

    // The same from the batch state (`Batch` and `BatchView`).
    template <class T, class BatchType>
    void compute_jacobians_time_derivative(const Model<T>& model, BatchType& batch)
    {
        compute_jacobians_time_derivative(model, batch.workspace(), batch.q_data(), batch.v_data());
    }

    // Time derivative of a body's Jacobian from cached poses and velocities.
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        int body, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_derivative_target(model, workspace, body, -1, output, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before a Jacobian derivative");
        }
#endif
        detail::target_jacobian_derivative(model, workspace, body, -1, output, reference);
    }

    // Body Jacobian time derivative for `(q, v)` (computes poses and velocities).
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_derivative_target(model, workspace, body, -1, output, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::target_jacobian_derivative(model, workspace, body, -1, output, reference);
    }

    // Time derivative of a frame's Jacobian from cached poses and velocities.
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_derivative_target(model, workspace, -1, frame, output, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before a Jacobian derivative");
        }
#endif
        detail::target_jacobian_derivative(model, workspace, -1, frame, output, reference);
    }

    // Frame Jacobian time derivative for `(q, v)` (computes poses and velocities).
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_derivative_target(model, workspace, -1, frame, output, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::target_jacobian_derivative(model, workspace, -1, frame, output, reference);
    }

    // Batch and BatchView overloads: the state comes from the batch.
    template <class T, class BatchType>
    void body_jacobian_time_derivative(const Model<T>& model, BatchType& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_jacobian_time_derivative(
            model, batch.workspace(), batch.q_data(), batch.v_data(), body, output, reference);
    }

    template <class T, class BatchType>
    void frame_jacobian_time_derivative(const Model<T>& model, BatchType& batch, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian_time_derivative(
            model, batch.workspace(), batch.q_data(), batch.v_data(), frame, output, reference);
    }

    // Multi-body Jacobian time derivative from cached poses and velocities; layout
    // `output[((robot * body_count + b) * nv + column) * 6 + row]`.
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_derivative_bodies(model, workspace, bodies, body_count, output, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before a Jacobian derivative");
        }
#endif
        if (body_count == 0 || workspace.batch_size() == 0) {
            return;
        }
        if (body_count > 1 && !workspace.has_jacobian_rates()) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::bodies_jacobian_derivative(model, workspace, bodies, body_count, output, reference);
    }

    // Multi-body Jacobian time derivative for `(q, v)`.
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const int* bodies, int body_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_derivative_bodies(model, workspace, bodies, body_count, output, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        if (body_count == 0 || workspace.batch_size() == 0) {
            return;
        }
        if (body_count > 1) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::bodies_jacobian_derivative(model, workspace, bodies, body_count, output, reference);
    }

    // Multi-frame Jacobian time derivative from cached poses and velocities; layout
    // `output[((robot * frame_count + f) * nv + column) * 6 + row]`.
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_derivative_frames(
            model, workspace, frames, frame_count, output, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before a Jacobian derivative");
        }
#endif
        if (frame_count == 0 || workspace.batch_size() == 0) {
            return;
        }
        if (frame_count > 1 && !workspace.has_jacobian_rates()) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::frames_jacobian_derivative(
            model, workspace, frames, frame_count, output, reference);
    }

    // Multi-frame Jacobian time derivative for `(q, v)`.
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_time_derivative(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const int* frames, int frame_count, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_derivative_frames(
            model, workspace, frames, frame_count, output, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        if (frame_count == 0 || workspace.batch_size() == 0) {
            return;
        }
        if (frame_count > 1) {
            compute_jacobians_time_derivative(model, workspace);
        }
        detail::frames_jacobian_derivative(
            model, workspace, frames, frame_count, output, reference);
    }

    // Multi-target Batch and BatchView overloads.
    template <class T, class BatchType>
    void body_jacobian_time_derivative(const Model<T>& model, BatchType& batch, const int* bodies,
        int body_count, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_jacobian_time_derivative(model, batch.workspace(), batch.q_data(), batch.v_data(),
            bodies, body_count, output, reference);
    }

    template <class T, class BatchType>
    void frame_jacobian_time_derivative(const Model<T>& model, BatchType& batch, const int* frames,
        int frame_count, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian_time_derivative(model, batch.workspace(), batch.q_data(), batch.v_data(),
            frames, frame_count, output, reference);
    }

    // Dense velocity derivatives dV/dq and dV/dv of a body from cached poses and velocities.
    template <class T, int Width = native_width_v<T>>
    void body_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, int body,
        T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_derivatives_target(
            model, workspace, body, -1, dv_dq, dv_dv, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before velocity derivatives");
        }
#endif
        detail::target_velocity_derivatives(model, workspace, body, -1, dv_dq, dv_dv, reference);
    }

    // Body velocity derivatives for `(q, v)` (computes poses and velocities).
    template <class T, int Width = native_width_v<T>>
    void body_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, int body, T* dv_dq, T* dv_dv,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_velocity_derivatives_target(
            model, workspace, body, -1, dv_dq, dv_dv, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::target_velocity_derivatives(model, workspace, body, -1, dv_dq, dv_dv, reference);
    }

    // Dense velocity derivatives dV/dq and dV/dv of a frame from cached poses and velocities.
    template <class T, int Width = native_width_v<T>>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        int frame, T* dv_dq, T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_derivatives_target(
            model, workspace, -1, frame, dv_dq, dv_dv, reference);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error("Body velocities must be computed before velocity derivatives");
        }
#endif
        detail::target_velocity_derivatives(model, workspace, -1, frame, dv_dq, dv_dv, reference);
    }

    // Frame velocity derivatives for `(q, v)` (computes poses and velocities).
    template <class T, int Width = native_width_v<T>>
    void frame_velocity_derivatives(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, int frame, T* dv_dq, T* dv_dv,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_velocity_derivatives_target(
            model, workspace, -1, frame, dv_dq, dv_dv, reference);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::target_velocity_derivatives(model, workspace, -1, frame, dv_dq, dv_dv, reference);
    }

    // Batch and BatchView overloads: the state comes from the batch.
    template <class T, class BatchType>
    void body_velocity_derivatives(const Model<T>& model, BatchType& batch, int body, T* dv_dq,
        T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_velocity_derivatives(model, batch.workspace(), batch.q_data(), batch.v_data(), body,
            dv_dq, dv_dv, reference);
    }

    template <class T, class BatchType>
    void frame_velocity_derivatives(const Model<T>& model, BatchType& batch, int frame, T* dv_dq,
        T* dv_dv, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity_derivatives(model, batch.workspace(), batch.q_data(), batch.v_data(), frame,
            dv_dq, dv_dv, reference);
    }

} // namespace articulus::simd
