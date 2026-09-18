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
        void compute_body_jacobians(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            using P = Pack<T, Width>;
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                for (int body = 0; body < model.num_bodies(); ++body) {
                    const int parent = model.parent()[body];
                    for (int column = 0; column < model.nv(); ++column) {
                        const std::size_t index
                            = workspace.body_jacobian_index(body, column, packed_robot);
                        workspace.body_jacobian_data()[index] = parent >= 0
                            ? workspace.Xup_data()[workspace.body_index(body, packed_robot)]
                                  .apply_motion(
                                      workspace.body_jacobian_data()[workspace.body_jacobian_index(
                                          parent, column, packed_robot)])
                            : SpatialMotion<P> { };
                    }

                    const int vi = model.v_index()[body];
                    if (vi >= 0) {
                        for (int column = 0; column < workspace.joint_nv_data()[body]; ++column) {
                            workspace.body_jacobian_data()[workspace.body_jacobian_index(
                                body, vi + column, packed_robot)]
                                += workspace.joint_subspace_data(body)[column];
                        }
                    }
                }
            });
        }

        template <class T, int Width>
        void write_jacobian_target(const Model<T>& model, const Workspace<T, Width>& workspace,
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

                SpatialTransform<P> frame_transform;
                if (target_frame >= 0) {
                    frame_transform = SpatialTransform<P>::from_pose(
                        workspace.frame_transform_data()[target_frame]);
                }

                SO3<P> world_rotation;
                if (world_reference) {
                    world_rotation = target_frame >= 0 ? workspace.pose_data()[body_index].rotation
                            * workspace.frame_transform_data()[target_frame].rotation
                                                       : workspace.pose_data()[body_index].rotation;
                }

                for (int column = 0; column < model.nv(); ++column) {
                    SpatialMotion<P> value
                        = workspace.body_jacobian_data()[workspace.body_jacobian_index(
                            body, column, packed_robot)];
                    if (target_frame >= 0) {
                        value = frame_transform.apply_motion(value);
                    }
                    if (world_reference) {
                        value = { world_rotation.act(value.angular),
                            world_rotation.act(value.linear) };
                    }

                    for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                        const int robot = base + lane;
                        output[(static_cast<std::size_t>(6 * column) + 0) * batch_size + robot]
                            = value.angular.x.lane(lane);
                        output[(static_cast<std::size_t>(6 * column) + 1) * batch_size + robot]
                            = value.angular.y.lane(lane);
                        output[(static_cast<std::size_t>(6 * column) + 2) * batch_size + robot]
                            = value.angular.z.lane(lane);
                        output[(static_cast<std::size_t>(6 * column) + 3) * batch_size + robot]
                            = value.linear.x.lane(lane);
                        output[(static_cast<std::size_t>(6 * column) + 4) * batch_size + robot]
                            = value.linear.y.lane(lane);
                        output[(static_cast<std::size_t>(6 * column) + 5) * batch_size + robot]
                            = value.linear.z.lane(lane);
                    }
                }
            });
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

    } // namespace detail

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
        detail::compute_body_jacobians(model, workspace);
        detail::write_jacobian_target(model, workspace, body, -1, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_kinematics(model, workspace, q);
        body_jacobian(model, workspace, body, output, reference);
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
        detail::compute_body_jacobians(model, workspace);
        detail::write_jacobian_target(model, workspace, -1, frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_kinematics(model, workspace, q);
        frame_jacobian(model, workspace, frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Batch<T, Width>& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        body_jacobian(model, batch.workspace(), batch.q_data(), body, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Batch<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian(model, batch.workspace(), batch.q_data(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void body_jacobian(
        const Model<T>& model, Batch<T, Width>& batch, int body, ReferenceFrame reference)
    {
        body_jacobian(
            model, batch.workspace(), batch.q_data(), body, batch.jacobian_.data(), reference);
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
        frame_jacobian(
            model, batch.workspace(), batch.q_data(), frame, batch.jacobian_.data(), reference);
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
        body_jacobian(model, batch.workspace(), batch.q_data(), body, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, BatchView<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_jacobian(model, batch.workspace(), batch.q_data(), frame, output, reference);
    }

} // namespace articulus::simd
