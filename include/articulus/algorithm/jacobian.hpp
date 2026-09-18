#pragma once

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <algorithm>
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

        template <class T> SpatialMotion<T> read_jacobian_column(int index, const T* input)
        {
            const T* source = input + 6 * index;
            return { { source[0], source[1], source[2] }, { source[3], source[4], source[5] } };
        }

        template <class T>
        SpatialMotion<T> express_in_world(const SpatialMotion<T>& column, const SO3<T>& rotation)
        {
            // Keep the linear component at the target origin.  World versus
            // local selects the coordinate axes, not the reference origin.
            return { rotation.act(column.angular), rotation.act(column.linear) };
        }

        template <class T>
        void compute_joint_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
        {
            if (workspace.has_jacobians()) {
                return;
            }
            for (int body = 0; body < model.njoints; ++body) {
                const int dimension = model.joint_nv[body];
                if (dimension == 0) {
                    continue;
                }
                const SpatialTransform<T> world_from_body
                    = SpatialTransform<T>::from_pose(workspace.pose[body].inverse());
                const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                SpatialMotion<T>* columns = workspace.joint_columns(body);
                for (int column = 0; column < dimension; ++column) {
                    columns[column] = world_from_body.apply_motion(subspaces[column]);
                }
            }
            workspace.mark_jacobians();
        }

        template <class T>
        SpatialMotion<T> world_aligned_motion(
            const SpatialMotion<T>& world_motion, const Vec3<T>& target_translation)
        {
            return { world_motion.angular,
                world_motion.linear - target_translation.cross(world_motion.angular) };
        }

        template <class T>
        SpatialMotion<T> joint_world_motion(
            const ModelView<T>& model, Workspace<T>& workspace, int body, int column)
        {
            if (workspace.has_jacobians()) {
                return workspace.joint_columns(body)[column];
            }
            const SpatialTransform<T> world_from_body
                = SpatialTransform<T>::from_pose(workspace.pose[body].inverse());
            return world_from_body.apply_motion(model.joint_subspaces[body * 6 + column]);
        }

        template <class T>
        void compute_body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int body,
            T* output, ReferenceFrame reference)
        {
            std::fill(output, output + static_cast<std::size_t>(6) * model.nv, T(0));
            const SpatialTransform<T> local_from_world
                = SpatialTransform<T>::from_pose(workspace.pose[body]);
            for (int current = body; current >= 0; current = model.parent[current]) {
                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                for (int column = 0; column < dimension; ++column) {
                    const SpatialMotion<T> world_motion
                        = joint_world_motion(model, workspace, current, column);
                    const SpatialMotion<T> value = reference == ReferenceFrame::World
                        ? world_aligned_motion(world_motion, workspace.pose[body].translation)
                        : local_from_world.apply_motion(world_motion);
                    write_jacobian_column(value, vi + column, output);
                }
            }
        }

        template <class T>
        void compute_frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int frame,
            T* output, ReferenceFrame reference)
        {
            const FrameModelView<T>& descriptor = model.frames[frame];
            compute_body_jacobian(
                model, workspace, descriptor.parent_body, output, ReferenceFrame::Local);
            for (int column = 0; column < model.nv; ++column) {
                const SpatialMotion<T> body_column = read_jacobian_column(column, output);
                SpatialMotion<T> frame_column = descriptor.Xframe.apply_motion(body_column);
                if (reference == ReferenceFrame::World) {
                    const SE3<T> frame_pose
                        = workspace.pose[descriptor.parent_body] * descriptor.Xframe.to_pose();
                    frame_column = express_in_world(frame_column, frame_pose.rotation);
                }
                write_jacobian_column(frame_column, column, output);
            }
        }

    } // namespace detail

    // Compute and cache the world-expressed motion subspace of every joint
    // after body poses have been computed. Subsequent body/frame Jacobian
    // queries transform only the requested support path.
    template <class T> void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, 1);
#endif
        detail::compute_joint_jacobians(model, workspace);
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
        detail::compute_body_jacobian(model, workspace, body, output, reference);
    }

    template <class T>
    void body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        workspace.invalidate_body_state();
        detail::compute_kinematics_path(model, q, workspace, body);
        detail::compute_body_jacobian(model, workspace, body, output, reference);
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
        detail::compute_frame_jacobian(model, workspace, frame, output, reference);
    }

    template <class T>
    void frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        workspace.invalidate_body_state();
        detail::compute_kinematics_path(model, q, workspace, model.frames[frame].parent_body);
        detail::compute_frame_jacobian(model, workspace, frame, output, reference);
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
