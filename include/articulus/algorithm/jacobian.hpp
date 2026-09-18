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
        SpatialMotion<T> world_aligned_subspace(const Workspace<T>& workspace, int body,
            const SpatialMotion<T>& subspace, const Vec3<T>& target_translation)
        {
            const SE3<T>& body_pose = workspace.pose[body];
            const Vec3<T> angular = body_pose.rotation.act(subspace.angular);
            const Vec3<T> linear = body_pose.rotation.act(subspace.linear)
                + (body_pose.translation - target_translation).cross(angular);
            return { angular, linear };
        }

        // Compose an outer transform (target <- current) with an inner
        // transform (current <- parent).  SpatialTransform stores the
        // translation in the source frame, so the translation composition is
        // not ordinary SE(3) translation addition.
        template <class T>
        SpatialTransform<T> compose_motion_transforms(
            const SpatialTransform<T>& outer, const SpatialTransform<T>& inner)
        {
            return { outer.E * inner.E, inner.r + inner.E.transpose() * outer.r };
        }

        template <class T>
        void compute_body_jacobian_local_from_q(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int body, T* output)
        {
            std::fill(output, output + static_cast<std::size_t>(6) * model.nv, T(0));
            SpatialTransform<T> target_from_current = SpatialTransform<T>::identity();
            for (int current = body; current >= 0; current = model.parent[current]) {
                const int qi = model.q_index[current];
                const SE3<T> motion
                    = qi >= 0 ? model.joint_models[current].pose(q + qi) : SE3<T>::identity();
                workspace.Xup[current] = SpatialTransform<T>::compose(model.Xtree[current], motion);

                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                for (int column = 0; column < dimension; ++column) {
                    write_jacobian_column(
                        target_from_current.apply_motion(subspaces[column]), vi + column, output);
                }
                const int parent = model.parent[current];
                if (parent >= 0) {
                    target_from_current
                        = compose_motion_transforms(target_from_current, workspace.Xup[current]);
                }
            }
        }

        template <class T>
        void compute_frame_jacobian_local_from_q(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int frame, T* output)
        {
            std::fill(output, output + static_cast<std::size_t>(6) * model.nv, T(0));
            const FrameModelView<T>& descriptor = model.frames[frame];
            SpatialTransform<T> frame_from_current = descriptor.Xframe;
            for (int current = descriptor.parent_body; current >= 0;
                current = model.parent[current]) {
                const int qi = model.q_index[current];
                const SE3<T> motion
                    = qi >= 0 ? model.joint_models[current].pose(q + qi) : SE3<T>::identity();
                workspace.Xup[current] = SpatialTransform<T>::compose(model.Xtree[current], motion);

                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                for (int column = 0; column < dimension; ++column) {
                    write_jacobian_column(
                        frame_from_current.apply_motion(subspaces[column]), vi + column, output);
                }
                const int parent = model.parent[current];
                if (parent >= 0) {
                    frame_from_current
                        = compose_motion_transforms(frame_from_current, workspace.Xup[current]);
                }
            }
        }

        template <class T>
        void compute_body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int body,
            T* output, ReferenceFrame reference)
        {
            std::fill(output, output + static_cast<std::size_t>(6) * model.nv, T(0));

            if (reference == ReferenceFrame::Local) {
                if (workspace.has_jacobians()) {
                    const SpatialTransform<T> local_from_world
                        = SpatialTransform<T>::from_pose(workspace.pose[body]);
                    for (int current = body; current >= 0; current = model.parent[current]) {
                        const int vi = model.v_index[current];
                        const int dimension = model.joint_nv[current];
                        for (int column = 0; column < dimension; ++column) {
                            write_jacobian_column(local_from_world.apply_motion(
                                                      workspace.joint_columns(current)[column]),
                                vi + column, output);
                        }
                    }
                    return;
                }

                // Propagate each joint subspace directly from its body frame
                // to the target body frame. This avoids both global poses and
                // a world-to-local conversion for every support-path column.
                SpatialTransform<T> target_from_current = SpatialTransform<T>::identity();
                for (int current = body; current >= 0; current = model.parent[current]) {
                    const int vi = model.v_index[current];
                    const int dimension = model.joint_nv[current];
                    const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                    for (int column = 0; column < dimension; ++column) {
                        write_jacobian_column(target_from_current.apply_motion(subspaces[column]),
                            vi + column, output);
                    }
                    const int parent = model.parent[current];
                    if (parent >= 0) {
                        target_from_current = compose_motion_transforms(
                            target_from_current, workspace.Xup[current]);
                    }
                }
                return;
            }

            const Vec3<T>& target_translation = workspace.pose[body].translation;
            for (int current = body; current >= 0; current = model.parent[current]) {
                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                for (int column = 0; column < dimension; ++column) {
                    SpatialMotion<T> value;
                    if (workspace.has_jacobians()) {
                        value = world_aligned_motion(
                            workspace.joint_columns(current)[column], target_translation);
                    } else {
                        value = world_aligned_subspace(
                            workspace, current, subspaces[column], target_translation);
                    }
                    write_jacobian_column(value, vi + column, output);
                }
            }
        }

        template <class T>
        void compute_frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int frame,
            T* output, ReferenceFrame reference)
        {
            const FrameModelView<T>& descriptor = model.frames[frame];
            std::fill(output, output + static_cast<std::size_t>(6) * model.nv, T(0));

            const int parent_body = descriptor.parent_body;
            if (reference == ReferenceFrame::World) {
                const Vec3<T> frame_translation
                    = (workspace.pose[parent_body] * descriptor.Xframe.to_pose()).translation;
                for (int current = parent_body; current >= 0; current = model.parent[current]) {
                    const int vi = model.v_index[current];
                    const int dimension = model.joint_nv[current];
                    const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> value = workspace.has_jacobians()
                            ? world_aligned_motion(
                                  workspace.joint_columns(current)[column], frame_translation)
                            : world_aligned_subspace(
                                  workspace, current, subspaces[column], frame_translation);
                        write_jacobian_column(value, vi + column, output);
                    }
                }
                return;
            }

            if (workspace.has_jacobians()) {
                const SE3<T> frame_pose = workspace.pose[parent_body] * descriptor.Xframe.to_pose();
                const SpatialTransform<T> local_from_world
                    = SpatialTransform<T>::from_pose(frame_pose);
                for (int current = parent_body; current >= 0; current = model.parent[current]) {
                    const int vi = model.v_index[current];
                    const int dimension = model.joint_nv[current];
                    for (int column = 0; column < dimension; ++column) {
                        write_jacobian_column(
                            local_from_world.apply_motion(workspace.joint_columns(current)[column]),
                            vi + column, output);
                    }
                }
                return;
            }

            SpatialTransform<T> frame_from_current = descriptor.Xframe;
            for (int current = parent_body; current >= 0; current = model.parent[current]) {
                const int vi = model.v_index[current];
                const int dimension = model.joint_nv[current];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + current * 6;
                for (int column = 0; column < dimension; ++column) {
                    write_jacobian_column(
                        frame_from_current.apply_motion(subspaces[column]), vi + column, output);
                }
                const int parent = model.parent[current];
                if (parent >= 0) {
                    frame_from_current
                        = compose_motion_transforms(frame_from_current, workspace.Xup[current]);
                }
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
        if (reference == ReferenceFrame::Local) {
            detail::compute_body_jacobian_local_from_q(model, q, workspace, body, output);
            return;
        } else {
            detail::compute_kinematics_path(model, q, workspace, body);
        }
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
        if (reference == ReferenceFrame::Local) {
            detail::compute_frame_jacobian_local_from_q(model, q, workspace, frame, output);
            return;
        } else {
            detail::compute_kinematics_path(model, q, workspace, model.frames[frame].parent_body);
        }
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
