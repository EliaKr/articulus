#pragma once

/**
 * @file kinematics.hpp
 * @brief Scalar forward kinematics, body/frame motion, and pose APIs.
 *
 * Body and frame values are cached in the supplied `Workspace`. The cache
 * stores local quantities; `ReferenceFrame::World` changes only the returned
 * axes and preserves the target origin.
 */

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/detail/kinematics_context.hpp>
#include <articulus/spatial/reference.hpp>

namespace articulus
{
    namespace detail
    {

        template <class T>
        void compute_kinematics(const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            KinematicsContext<T> context { model, q, workspace.Xup.data(), workspace.pose.data(),
                workspace.frame_pose.data() };
            algorithm_core::forward_kinematics(context);
        }

        // Compute only the transforms on the support path ending at body.
        // Target-specific algorithms use this when poses for unrelated
        // branches of the model tree are not needed.
        template <class T>
        void compute_kinematics_path(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int body)
        {
            KinematicsContext<T> context { model, q, workspace.Xup.data(), workspace.pose.data(),
                workspace.frame_pose.data() };
            algorithm_core::forward_kinematics_path(context, body);
        }

        // Dynamics only needs the local Xup transforms.  In particular, the
        // world poses are not consumed by RNEA or ABA, so do not populate that
        // separate FK cache on their hot path.
        template <class T>
        void compute_dynamics_kinematics(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            KinematicsContext<T> context { model, q, workspace.Xup.data(), workspace.pose.data(),
                workspace.frame_pose.data() };
            algorithm_core::compute_transforms(context);
        }

        template <class T>
        void compute_frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace)
        {
            KinematicsContext<T> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::update_frames(context);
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
        void compute_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* v)
        {
            DynamicsContext<T> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::forward_velocities(context);
        }

        template <class T>
        void compute_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* a,
            const SpatialMotion<T>& root_acceleration = SpatialMotion<T> { })
        {
            DynamicsContext<T> context { model, nullptr, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::forward_accelerations(context, root_acceleration);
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
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::update_frame_velocities(context);
        }

        template <class T>
        void compute_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace)
        {
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::update_frame_accelerations(context);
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

    /**
     * @brief Compute every body pose from a flat configuration.
     *
     * @param model Articulated model and coordinate layout.
     * @param workspace Reusable scratch paired with `model`.
     * @param q Configuration array of length `model.nq()`.
     * @param output Optional body-aligned pose output of length `num_bodies()`.
     *
     * The result is also cached in `workspace.pose`, making it available to
     * `update_frames`, target-specific velocity queries, and Jacobians.
     */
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

    /**
     * @brief Update registered frame poses from cached body poses.
     *
     * Call `forward_kinematics` first for a new configuration. This operation
     * does not recompute body poses and adds no articulated recursion nodes.
     */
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

    /** @brief Compute body poses and then all registered frame poses. */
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

    /**
     * @brief Compute all body spatial velocities for `(q, v)`.
     *
     * The tangent array uses the global `nv` layout. Cached values remain
     * body-local; a world-reference output rotates components to world axes
     * without moving the linear component to the world origin.
     */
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

    /**
     * @brief Propagate cached body velocities to all registered frames.
     *
     * Body poses and velocities must already correspond to the current state.
     */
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

    /**
     * @brief Read one frame velocity without populating the all-frame cache.
     *
     * This target-specific query uses the cached parent-body velocity and one
     * fixed-frame transform.
     */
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

    /**
     * @brief Compute all body spatial accelerations for prescribed `(q, v, a)`.
     *
     * This is a kinematics operation: the fixed root has zero acceleration.
     * RNEA and ABA use their own gravity-offset root acceleration internally.
     */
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

    /**
     * @brief Propagate cached body accelerations to all registered frames.
     *
     * The fixed frame transform includes the shift from body origin to frame
     * origin.
     */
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

    /**
     * @brief Read one frame acceleration without populating the all-frame cache.
     */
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
