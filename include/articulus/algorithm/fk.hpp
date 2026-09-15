#pragma once

#include <articulus/algorithm/workspace.hpp>

namespace articulus
{
    namespace detail
    {

        template <class T>
        void compute_kinematics(
            const ModelView<T>& model, const T* q, SingleWorkspace<T>& workspace)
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

        template <class T>
        void compute_frame_kinematics(const ModelView<T>& model, SingleWorkspace<T>& workspace)
        {
            for (int i = 0; i < model.nframes; ++i) {
                const FrameModelView<T>& frame = model.frames[i];
                workspace.frame_pose[i]
                    = workspace.pose[frame.parent_body] * frame.Xframe.to_pose();
            }
        }

    } // namespace detail

    template <class T>
    void forward_kinematics(const ModelView<T>& model, const T* q, SingleWorkspace<T>& workspace,
        SE3<T>* output = nullptr)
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
        const Model<T>& model, const T* q, SingleWorkspace<T>& workspace, SE3<T>* output = nullptr)
    {
        forward_kinematics(model.view(), q, workspace, output);
    }

    // Update only the poses of registered frames from the body poses already
    // present in workspace.  Call forward_kinematics first when the body poses
    // correspond to a new configuration.
    template <class T>
    void update_frames(
        const ModelView<T>& model, SingleWorkspace<T>& workspace, SE3<T>* output = nullptr)
    {
        detail::compute_frame_kinematics(model, workspace);
        if (output != nullptr) {
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = workspace.frame_pose[i];
            }
        }
    }

    template <class T>
    void update_frames(
        const Model<T>& model, SingleWorkspace<T>& workspace, SE3<T>* output = nullptr)
    {
        update_frames(model.view(), workspace, output);
    }

    // Compute body poses and then update all registered frame poses.
    template <class T>
    void forward_frame_kinematics(const ModelView<T>& model, const T* q,
        SingleWorkspace<T>& workspace, SE3<T>* body_output = nullptr,
        SE3<T>* frame_output = nullptr)
    {
        forward_kinematics(model, q, workspace, body_output);
        update_frames(model, workspace, frame_output);
    }

    template <class T>
    void forward_frame_kinematics(const Model<T>& model, const T* q, SingleWorkspace<T>& workspace,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_frame_kinematics(model.view(), q, workspace, body_output, frame_output);
    }

} // namespace articulus
