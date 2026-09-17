#pragma once

#include <articulus/algorithm/workspace.hpp>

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
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                workspace.Xup[i] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[i] = parent >= 0 ? workspace.pose[parent] * local : local;
            }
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

    } // namespace detail

    template <class T>
    void forward_kinematics(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, SE3<T>* output = nullptr)
    {
        detail::compute_kinematics(model, q, workspace);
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
        forward_kinematics(model.view(), workspace, q, output);
    }

    // Update only the poses of registered frames from the body poses already
    // present in workspace.  Call forward_kinematics first when the body poses
    // correspond to a new configuration.
    template <class T>
    void update_frames(const ModelView<T>& model, Workspace<T>& workspace, SE3<T>* output = nullptr)
    {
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
        forward_frame_kinematics(model.view(), workspace, q, body_output, frame_output);
    }

} // namespace articulus
