#pragma once

#include <articulus/algorithm/simd/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus::simd
{
    namespace detail
    {

        template <class T, int Width>
        void compute_joint_jacobians(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            using P = Pack<T, Width>;
            if (model.num_bodies() == 0 || workspace.has_jacobians()) {
                return;
            }
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                for (int body = 0; body < model.num_bodies(); ++body) {
                    const int dimension = workspace.joint_nv_data()[body];
                    if (dimension == 0) {
                        continue;
                    }
                    const auto world_from_body = SpatialTransform<P>::from_pose(
                        workspace.pose_data()[workspace.body_index(body, packed_robot)].inverse());
                    const SpatialMotion<P>* subspaces = workspace.joint_subspace_data(body);
                    for (int column = 0; column < dimension; ++column) {
                        workspace.joint_jacobian_data()[workspace.joint_jacobian_index(body, column,
                            packed_robot)] = world_from_body.apply_motion(subspaces[column]);
                    }
                }
            });
            workspace.mark_jacobians();
        }

        template <class T, int Width>
        SpatialMotion<Pack<T, Width>> joint_world_motion(const Model<T>& model,
            Workspace<T, Width>& workspace, int body, int column, int packed_robot)
        {
            using P = Pack<T, Width>;
            if (workspace.has_jacobians()) {
                return workspace.joint_jacobian_data()[workspace.joint_jacobian_index(
                    body, column, packed_robot)];
            }
            const auto world_from_body = SpatialTransform<P>::from_pose(
                workspace.pose_data()[workspace.body_index(body, packed_robot)].inverse());
            return world_from_body.apply_motion(workspace.joint_subspace_data(body)[column]);
        }

        template <class T, int Width>
        void write_jacobian_target(const Model<T>& model, Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            using P = Pack<T, Width>;
            const int batch_size = workspace.batch_size();
            const bool world_reference = reference == ReferenceFrame::World;

            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int body
                    = target_frame >= 0 ? model.frames()[target_frame].parent_body : target_body;
                const std::size_t body_index = workspace.body_index(body, packed_robot);
                const SpatialTransform<P> local_from_world
                    = SpatialTransform<P>::from_pose(workspace.pose_data()[body_index]);
                const SpatialTransform<P> frame_transform = target_frame >= 0
                    ? SpatialTransform<P>::from_pose(workspace.frame_transform_data()[target_frame])
                    : SpatialTransform<P>::identity();
                const SE3<P> target_pose = target_frame >= 0 ? workspace.pose_data()[body_index]
                        * workspace.frame_transform_data()[target_frame]
                                                             : workspace.pose_data()[body_index];
                for (int column = 0; column < model.nv(); ++column) {
                    const std::size_t output_index
                        = static_cast<std::size_t>(6 * column) * batch_size + base;
                    for (int row = 0; row < 6; ++row) {
                        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                            output[output_index + static_cast<std::size_t>(row) * batch_size + lane]
                                = T(0);
                        }
                    }
                }
                for (int current = body; current >= 0; current = model.parent()[current]) {
                    const int vi = model.v_index()[current];
                    const int dimension = workspace.joint_nv_data()[current];
                    for (int joint_column = 0; joint_column < dimension; ++joint_column) {
                        const SpatialMotion<P> world_value = joint_world_motion(
                            model, workspace, current, joint_column, packed_robot);
                        const SpatialMotion<P> body_value
                            = local_from_world.apply_motion(world_value);
                        const SpatialMotion<P> frame_value = target_frame >= 0
                            ? frame_transform.apply_motion(body_value)
                            : body_value;
                        const SpatialMotion<P> value = world_reference
                            ? SpatialMotion<P> { target_pose.rotation.act(frame_value.angular),
                                  target_pose.rotation.act(frame_value.linear) }
                            : frame_value;
                        const std::size_t output_index
                            = static_cast<std::size_t>(6 * (vi + joint_column)) * batch_size + base;
                        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                            output[output_index + 0 * batch_size + lane]
                                = value.angular.x.lane(lane);
                            output[output_index + 1 * batch_size + lane]
                                = value.angular.y.lane(lane);
                            output[output_index + 2 * batch_size + lane]
                                = value.angular.z.lane(lane);
                            output[output_index + 3 * batch_size + lane]
                                = value.linear.x.lane(lane);
                            output[output_index + 4 * batch_size + lane]
                                = value.linear.y.lane(lane);
                            output[output_index + 5 * batch_size + lane]
                                = value.linear.z.lane(lane);
                        }
                    }
                }
            });
        }

        template <class T, int Width>
        void compute_target_jacobian(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            workspace.invalidate_body_state();
            const int body
                = target_frame >= 0 ? model.frames()[target_frame].parent_body : target_body;
            compute_kinematics_path(model, workspace, q, body);
            write_jacobian_target(model, workspace, target_body, target_frame, output, reference);
        }

        template <class T, int Width>
        void validate_jacobian_buffers(
            const Model<T>& model, const Workspace<T, Width>& workspace, T* output)
        {
            validate_workspace(model, workspace);
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(),
                "Jacobian output");
        }

        template <class T, int Width>
        void validate_target_jacobian(const Model<T>& model, const Workspace<T, Width>& workspace,
            int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            validate_jacobian_buffers(model, workspace, output);
            if (target_frame >= 0) {
                if (target_frame >= model.num_frames()) {
                    throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
                }
            } else if (target_body < 0 || target_body >= model.num_bodies()) {
                throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
            }
#else
            (void)model;
            (void)workspace;
            (void)target_body;
            (void)target_frame;
            (void)output;
            (void)reference;
#endif
        }

    } // namespace detail

    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Workspace<T, Width>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before Jacobians");
        }
#endif
        detail::compute_joint_jacobians(model, workspace);
    }

    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Workspace<T, Width>& workspace, const T* q)
    {
        forward_kinematics(model, workspace, q);
        compute_jacobians(model, workspace);
    }

    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Batch<T, Width>& batch)
    {
        if (!batch.workspace().has_body_poses()) {
            forward_kinematics(model, batch.workspace(), batch.q_data());
        }
        compute_jacobians(model, batch.workspace());
    }

    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, BatchView<T, Width>& batch)
    {
        if (!batch.workspace().has_body_poses()) {
            forward_kinematics(model, batch.workspace(), batch.q_data());
        }
        compute_jacobians(model, batch.workspace());
    }

    // Compute one body Jacobian for all robots in the batch. The output is
    // column-major with a batch-fastest dimension:
    // output[(6 * column + row) * batch_size + robot].
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_jacobian_buffers(model, workspace, output);
        if (body < 0 || body >= model.num_bodies()) {
            throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before a Jacobian");
        }
#endif
        detail::write_jacobian_target(model, workspace, body, -1, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_fk_buffers(model, workspace, q);
        if (body < 0 || body >= model.num_bodies()) {
            throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
        }
        articulus::detail::require_buffer(output,
            static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(), "Jacobian output");
#endif
        detail::compute_target_jacobian(model, workspace, q, body, -1, output, reference);
    }

    // Compute one frame Jacobian for all robots in the batch. The output has
    // the same layout as body_jacobian.
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_jacobian_buffers(model, workspace, output);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before a Jacobian");
        }
#endif
        detail::write_jacobian_target(model, workspace, -1, frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_fk_buffers(model, workspace, q);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
        }
        articulus::detail::require_buffer(output,
            static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(), "Jacobian output");
#endif
        detail::compute_target_jacobian(model, workspace, q, -1, frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Batch<T, Width>& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(model, batch.workspace(), body, -1, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), body, -1, output, reference);
            return;
        }
        body_jacobian(model, batch.workspace(), body, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Batch<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), -1, frame, output, reference);
            return;
        }
        frame_jacobian(model, batch.workspace(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(
        const Model<T>& model, Batch<T, Width>& batch, int body, ReferenceFrame reference)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), body, -1, batch.jacobian_.data(), reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(model, batch.workspace(), batch.q_data(), body, -1,
                batch.jacobian_.data(), reference);
        } else {
            body_jacobian(model, batch.workspace(), body, batch.jacobian_.data(), reference);
        }
        batch.mark_jacobian();
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Batch<T, Width>& batch, int body)
    {
        body_jacobian(model, batch, body, ReferenceFrame::Local);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(
        const Model<T>& model, Batch<T, Width>& batch, int frame, ReferenceFrame reference)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, batch.jacobian_.data(), reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(model, batch.workspace(), batch.q_data(), -1, frame,
                batch.jacobian_.data(), reference);
        } else {
            frame_jacobian(model, batch.workspace(), frame, batch.jacobian_.data(), reference);
        }
        batch.mark_jacobian();
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Batch<T, Width>& batch, int frame)
    {
        frame_jacobian(model, batch, frame, ReferenceFrame::Local);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, BatchView<T, Width>& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(model, batch.workspace(), body, -1, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), body, -1, output, reference);
            return;
        }
        body_jacobian(model, batch.workspace(), body, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, BatchView<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), -1, frame, output, reference);
            return;
        }
        frame_jacobian(model, batch.workspace(), frame, output, reference);
    }

} // namespace articulus::simd
