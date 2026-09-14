#pragma once

#include <articulus/algorithm/workspace.hpp>

namespace articulus {
    namespace detail {

        template <class T>
        void compute_kinematics(
            const ModelView<T>& model,
            const T* q,
            SingleWorkspace<T>& workspace)
        {
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                const SE3<T> motion = qi >= 0
                    ? model.joint_models[i].pose(q + qi)
                    : SE3<T>::identity();
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                workspace.Xup[i] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[i] = parent >= 0
                    ? workspace.pose[parent] * local
                    : local;
            }
        }

    } // namespace detail

    template <class T>
    void forward_kinematics(
        const ModelView<T>& model,
        const T* q,
        SingleWorkspace<T>& workspace,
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
        const Model<T>& model,
        const T* q,
        SingleWorkspace<T>& workspace,
        SE3<T>* output = nullptr)
    {
        forward_kinematics(model.view(), q, workspace, output);
    }

} // namespace articulus
