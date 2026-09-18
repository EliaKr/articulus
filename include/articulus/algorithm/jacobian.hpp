#pragma once

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <stdexcept>

namespace articulus
{
    namespace detail
    {

        template <class T>
        void write_jacobian_column(const SpatialMotion<T>& column, int index, T* output)
        {
            // Jacobians are 6 x nv, column-major, with angular rows followed
            // by linear rows.  This matches SpatialMotion's ordering and the
            // column-major convention used by common robotics matrix APIs.
            T* target = output + 6 * index;
            target[0] = column.angular.x;
            target[1] = column.angular.y;
            target[2] = column.angular.z;
            target[3] = column.linear.x;
            target[4] = column.linear.y;
            target[5] = column.linear.z;
        }

        template <class T>
        SpatialMotion<T> express_in_world(const SpatialMotion<T>& column, const SO3<T>& rotation)
        {
            // Keep the linear component at the target origin.  World versus
            // local selects the coordinate axes, not the reference origin.
            return { rotation.act(column.angular), rotation.act(column.linear) };
        }

        template <class T>
        void compute_body_jacobian_body(
            const ModelView<T>& model, Workspace<T>& workspace, int body)
        {
            SpatialMotion<T>* columns = workspace.body_columns(body);
            const int parent = model.parent[body];
            const SpatialMotion<T>* parent_columns
                = parent >= 0 ? workspace.body_columns(parent) : nullptr;
            for (int column = 0; column < model.nv; ++column) {
                columns[column] = parent >= 0
                    ? workspace.Xup[body].apply_motion(parent_columns[column])
                    : SpatialMotion<T> { };
            }

            const int vi = model.v_index[body];
            if (vi >= 0) {
                const int dimension = model.joint_nv[body];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                for (int column = 0; column < dimension; ++column) {
                    columns[vi + column] += subspaces[column];
                }
            }
            workspace.mark_body_jacobian(body);
        }

        template <class T>
        void compute_body_jacobian_path(
            const ModelView<T>& model, Workspace<T>& workspace, int body)
        {
            if (workspace.has_body_jacobian(body)) {
                return;
            }
            const int parent = model.parent[body];
            if (parent >= 0) {
                compute_body_jacobian_path(model, workspace, parent);
            }
            compute_body_jacobian_body(model, workspace, body);
        }

        template <class T>
        void compute_body_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
        {
            if (model.njoints == 0) {
                return;
            }
            for (int body = 0; body < model.njoints; ++body) {
                if (!workspace.has_body_jacobian(body)) {
                    compute_body_jacobian_body(model, workspace, body);
                }
            }
            workspace.mark_body_jacobians();
        }

    } // namespace detail

    // Compute and cache the body Jacobian data for every body after body poses
    // have been computed. Subsequent body/frame Jacobian queries can reuse it.
    template <class T> void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, 1);
#endif
        detail::compute_body_jacobians(model, workspace);
    }

    template <class T> void compute_jacobians(const Model<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace);
    }

    template <class T>
    void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace, const T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        compute_jacobians(model, workspace);
    }

    template <class T>
    void compute_jacobians(const Model<T>& model, Workspace<T>& workspace, const T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace, q);
    }

    // Compute the geometric Jacobian of one body.  The output is a 6 x nv
    // column-major matrix with angular rows [0:3] and linear rows [3:6].  The
    // local reference uses body axes; the world reference uses world axes
    // while keeping the linear component at the body origin.  This overload
    // reuses body poses and transforms already computed in workspace.
    template <class T>
    void body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_body_poses(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_body_jacobian_path(model, workspace, body);
        for (int column = 0; column < model.nv; ++column) {
            SpatialMotion<T> value = workspace.body_columns(body)[column];
            if (reference == ReferenceFrame::World) {
                value = detail::express_in_world(value, workspace.pose[body].rotation);
            }
            detail::write_jacobian_column(value, column, output);
        }
    }

    template <class T>
    void body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        body_jacobian(model, workspace, body, output, reference);
    }

    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, body, output, reference);
    }

    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, q, body, output, reference);
    }

    // Compute the geometric Jacobian of one frame.  The frame is fixed to a
    // body, so its local Jacobian is the body Jacobian transformed through the
    // frame placement.  The world reference uses world axes while keeping the
    // linear component at the frame origin.  This overload reuses body poses
    // and transforms already computed in workspace.
    template <class T>
    void frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_body_poses(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        const FrameModelView<T>& descriptor = model.frames[frame];
        detail::compute_body_jacobian_path(model, workspace, descriptor.parent_body);
        const SpatialMotion<T>* body_columns = workspace.body_columns(descriptor.parent_body);
        for (int column = 0; column < model.nv; ++column) {
            SpatialMotion<T> frame_column = descriptor.Xframe.apply_motion(body_columns[column]);
            if (reference == ReferenceFrame::World) {
                const SE3<T> frame_pose
                    = workspace.pose[descriptor.parent_body] * descriptor.Xframe.to_pose();
                frame_column = detail::express_in_world(frame_column, frame_pose.rotation);
            }
            detail::write_jacobian_column(frame_column, column, output);
        }
    }

    template <class T>
    void frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        frame_jacobian(model, workspace, frame, output, reference);
    }

    template <class T>
    void frame_jacobian(const Model<T>& model, Workspace<T>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian(model.view(), workspace, frame, output, reference);
    }

    template <class T>
    void frame_jacobian(const Model<T>& model, Workspace<T>& workspace, const T* q, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian(model.view(), workspace, q, frame, output, reference);
    }

} // namespace articulus
