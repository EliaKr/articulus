#pragma once

#include <articulus/algorithm/workspace.hpp>
#include <articulus/spatial/reference.hpp>

namespace articulus
{
    namespace detail
    {

        template <class T>
        void compute_kinematics(const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                const SE3<T> motion
                    = qi >= 0 ? model.joint_models[i].pose(q + qi) : SE3<T>::identity();
                // Build Xup directly. This avoids converting Xtree to an
                // SE3 and then converting the composed pose back to a
                // SpatialTransform.
                workspace.Xup[i] = SpatialTransform<T>::compose(model.Xtree[i], motion);
                const SE3<T> local = workspace.Xup[i].to_pose();
                const int parent = model.parent[i];
                workspace.pose[i] = parent >= 0 ? workspace.pose[parent] * local : local;
            }
        }

        // Compute only the transforms on the support path ending at body.
        // Target-specific algorithms use this when poses for unrelated
        // branches of the model tree are not needed.
        template <class T>
        void compute_kinematics_path(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int body)
        {
            const int parent = model.parent[body];
            if (parent >= 0) {
                compute_kinematics_path(model, q, workspace, parent);
            }

            const int qi = model.q_index[body];
            const SE3<T> motion
                = qi >= 0 ? model.joint_models[body].pose(q + qi) : SE3<T>::identity();
            workspace.Xup[body] = SpatialTransform<T>::compose(model.Xtree[body], motion);
            const SE3<T> local = workspace.Xup[body].to_pose();
            workspace.pose[body] = parent >= 0 ? workspace.pose[parent] * local : local;
        }

        // Dynamics only needs the local Xup transforms.  In particular, the
        // world poses are not consumed by RNEA or ABA, so do not populate that
        // separate FK cache on their hot path.
        template <class T>
        void compute_dynamics_kinematics(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                const SE3<T> motion
                    = qi >= 0 ? model.joint_models[i].pose(q + qi) : SE3<T>::identity();
                workspace.Xup[i] = SpatialTransform<T>::compose(model.Xtree[i], motion);
            }
        }

        template <class T>
        void compute_frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace)
        {
            for (int i = 0; i < model.nframes; ++i) {
                const FrameModelView<T>& frame = model.frames[i];
                workspace.frame_pose[i]
                    = workspace.pose[frame.parent_body] * frame.Xframe.to_pose();
            }
        }

        template <class T>
        SpatialMotion<T> express_motion(
            const SpatialMotion<T>& motion, const SO3<T>& local_to_world, ReferenceFrame reference)
        {
            return reference == ReferenceFrame::World
                ? SpatialMotion<T> { local_to_world.act(motion.angular),
                      local_to_world.act(motion.linear) }
                : motion;
        }

        template <class T>
        SpatialMotion<T> joint_motion_from_subspace(
            const ModelView<T>& model, int joint, const T* coordinates)
        {
            SpatialMotion<T> result;
            const int dimension = model.joint_nv[joint];
            const SpatialMotion<T>* subspaces = model.joint_subspaces + joint * 6;
            for (int column = 0; column < dimension; ++column) {
                result += subspaces[column] * coordinates[column];
            }
            return result;
        }

        template <class T>
        void compute_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* v)
        {
            for (int i = 0; i < model.njoints; ++i) {
                const SpatialMotion<T> vj = model.v_index[i] >= 0
                    ? joint_motion_from_subspace(model, i, v + model.v_index[i])
                    : SpatialMotion<T> { };
                const int parent = model.parent[i];
                const SpatialMotion<T> parent_v
                    = parent >= 0 ? workspace.v[parent] : SpatialMotion<T> { };
                workspace.v[i] = workspace.Xup[i].apply_motion(parent_v) + vj;
                workspace.c[i] = cross_motion(workspace.v[i], vj);
            }
        }

        template <class T>
        void compute_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* a,
            const SpatialMotion<T>& root_acceleration = SpatialMotion<T> { })
        {
            for (int i = 0; i < model.njoints; ++i) {
                const SpatialMotion<T> a_motion = model.v_index[i] >= 0
                    ? joint_motion_from_subspace(model, i, a + model.v_index[i])
                    : SpatialMotion<T> { };
                const int parent = model.parent[i];
                const SpatialMotion<T> parent_a
                    = parent >= 0 ? workspace.a[parent] : root_acceleration;
                workspace.a[i]
                    = workspace.Xup[i].apply_motion(parent_a) + a_motion + workspace.c[i];
            }
        }

        template <class T>
        SO3<T> frame_rotation_in_world(
            const ModelView<T>& model, const Workspace<T>& workspace, int frame)
        {
            const FrameModelView<T>& descriptor = model.frames[frame];
            return workspace.pose[descriptor.parent_body].rotation
                * descriptor.Xframe.to_pose().rotation;
        }

        // Compute one frame motion directly from the cached parent-body motion.
        // These target-specific helpers intentionally do not populate the
        // all-frame workspace arrays; callers that need every frame should use
        // compute_frame_velocities/compute_frame_accelerations instead.
        template <class T>
        SpatialMotion<T> compute_frame_velocity(
            const ModelView<T>& model, const Workspace<T>& workspace, int frame_index)
        {
            const FrameModelView<T>& frame = model.frames[frame_index];
            return frame.Xframe.apply_motion(workspace.v[frame.parent_body]);
        }

        template <class T>
        SpatialMotion<T> compute_frame_acceleration(
            const ModelView<T>& model, const Workspace<T>& workspace, int frame_index)
        {
            const FrameModelView<T>& frame = model.frames[frame_index];
            return frame.Xframe.apply_motion(workspace.a[frame.parent_body]);
        }

        template <class T>
        void compute_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace)
        {
            for (int i = 0; i < model.nframes; ++i) {
                workspace.frame_v[i] = compute_frame_velocity(model, workspace, i);
            }
        }

        template <class T>
        void compute_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace)
        {
            for (int i = 0; i < model.nframes; ++i) {
                workspace.frame_a[i] = compute_frame_acceleration(model, workspace, i);
            }
        }

        template <class T>
        void copy_body_velocities(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = express_motion(workspace.v[i], workspace.pose[i].rotation, reference);
            }
        }

        template <class T>
        void copy_frame_velocities(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = express_motion(
                    workspace.frame_v[i], frame_rotation_in_world(model, workspace, i), reference);
            }
        }

        template <class T>
        void copy_body_accelerations(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = express_motion(workspace.a[i], workspace.pose[i].rotation, reference);
            }
        }

        template <class T>
        void copy_frame_accelerations(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = express_motion(
                    workspace.frame_a[i], frame_rotation_in_world(model, workspace, i), reference);
            }
        }

    } // namespace detail

    template <class T>
    void forward_kinematics(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        if (output != nullptr) {
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = workspace.pose[i];
            }
        }
    }

    template <class T>
    void forward_kinematics(
        const Model<T>& model, Workspace<T>& workspace, const T* q, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_kinematics(model.view(), workspace, q, output);
    }

    // Update only the poses of registered frames from the body poses already
    // present in workspace.  Call forward_kinematics first when the body poses
    // correspond to a new configuration.
    template <class T>
    void update_frames(const ModelView<T>& model, Workspace<T>& workspace, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, model.nframes);
#endif
        detail::compute_frame_kinematics(model, workspace);
        if (output != nullptr) {
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = workspace.frame_pose[i];
            }
        }
    }

    template <class T>
    void update_frames(const Model<T>& model, Workspace<T>& workspace, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frames(model.view(), workspace, output);
    }

    // Compute body poses and then update all registered frame poses.
    template <class T>
    void forward_frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_kinematics(model, workspace, q, body_output);
        update_frames(model, workspace, frame_output);
    }

    template <class T>
    void forward_frame_kinematics(const Model<T>& model, Workspace<T>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_kinematics(model.view(), workspace, q, body_output, frame_output);
    }

    // Compute all body spatial velocities.  q determines the body transforms
    // and v uses the model's global nv layout.  Workspace values remain
    // body-local; a World output only changes the coordinate axes and keeps
    // the linear component at the corresponding body origin.
    template <class T>
    void forward_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::copy_body_velocities(model, workspace, output, reference);
    }

    template <class T>
    void forward_velocities(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_velocities(model.view(), workspace, q, v, output, reference);
    }

    // Update frame velocities after body velocities and body poses have been
    // computed.  The cached frame values are local to each frame.
    template <class T>
    void update_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_body_velocities(workspace, model.nframes);
#endif
        detail::compute_frame_velocities(model, workspace);
        detail::copy_frame_velocities(model, workspace, output, reference);
    }

    template <class T>
    void update_frame_velocities(const Model<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frame_velocities(model.view(), workspace, output, reference);
    }

    // Read one frame velocity from the cached body velocity.  This is the
    // target-specific counterpart to update_frame_velocities: it does not
    // update the all-frame cache and therefore costs only one fixed-frame
    // transform.
    template <class T>
    SpatialMotion<T> frame_velocity(const ModelView<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame velocity index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
#endif
        const SpatialMotion<T> local = detail::compute_frame_velocity(model, workspace, frame);
        return detail::express_motion(
            local, detail::frame_rotation_in_world(model, workspace, frame), reference);
    }

    template <class T>
    SpatialMotion<T> frame_velocity(const Model<T>& model, const Workspace<T>& workspace, int frame,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return frame_velocity(model.view(), workspace, frame, reference);
    }

    template <class T>
    void forward_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_velocities(model, workspace, q, v, body_output, reference);
        update_frame_velocities(model, workspace, frame_output, reference);
    }

    template <class T>
    void forward_frame_velocities(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_velocities(
            model.view(), workspace, q, v, body_output, frame_output, reference);
    }

    // Compute all body spatial accelerations for the prescribed generalized
    // acceleration a.  This is kinematics, so the fixed root has zero
    // acceleration.  RNEA and ABA use their own gravity-offset root
    // acceleration internally for dynamics.
    template <class T>
    void forward_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        detail::compute_accelerations(model, workspace, a);
        workspace.mark_body_accelerations();
        detail::copy_body_accelerations(model, workspace, output, reference);
    }

    template <class T>
    void forward_accelerations(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_accelerations(model.view(), workspace, q, v, a, output, reference);
    }

    // Update frame accelerations after body accelerations have been computed.
    // The fixed frame transform includes the acceleration shift from the body
    // origin to the frame origin.
    template <class T>
    void update_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_body_accelerations(workspace, model.nframes);
#endif
        detail::compute_frame_accelerations(model, workspace);
        detail::copy_frame_accelerations(model, workspace, output, reference);
    }

    template <class T>
    void update_frame_accelerations(const Model<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frame_accelerations(model.view(), workspace, output, reference);
    }

    // Read one frame acceleration from the cached body acceleration.  This is
    // the target-specific counterpart to update_frame_accelerations and does
    // not update the all-frame cache.
    template <class T>
    SpatialMotion<T> frame_acceleration(const ModelView<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame acceleration index is out of range");
        }
        detail::require_body_accelerations(workspace, 1);
#endif
        const SpatialMotion<T> local = detail::compute_frame_acceleration(model, workspace, frame);
        return detail::express_motion(
            local, detail::frame_rotation_in_world(model, workspace, frame), reference);
    }

    template <class T>
    SpatialMotion<T> frame_acceleration(const Model<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return frame_acceleration(model.view(), workspace, frame, reference);
    }

    template <class T>
    void forward_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_accelerations(model, workspace, q, v, a, body_output, reference);
        update_frame_accelerations(model, workspace, frame_output, reference);
    }

    template <class T>
    void forward_frame_accelerations(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_accelerations(
            model.view(), workspace, q, v, a, body_output, frame_output, reference);
    }

} // namespace articulus
