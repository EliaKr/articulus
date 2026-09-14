#pragma once

#include <articulus/algorithm/workspace.hpp>

namespace articulus {
namespace detail {

template<class T>
ARTICULUS_HD ARTICULUS_FORCEINLINE SE3<T> joint_pose(
    JointType type, const Vec3<T>& axis, T q) {
    if (type == JointType::Revolute) {
        return {SO3<T>::exp(axis * q), Vec3<T>{}};
    }
    if (type == JointType::Prismatic) {
        return {SO3<T>::identity(), axis * q};
    }
    return SE3<T>::identity();
}

template<class T>
ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<T> joint_motion(
    JointType type, const Vec3<T>& axis, T velocity) {
    if (type == JointType::Revolute) {
        return {axis * velocity, Vec3<T>{}};
    }
    if (type == JointType::Prismatic) {
        return {Vec3<T>{}, axis * velocity};
    }
    return {};
}

template<class T>
void compute_kinematics(
    const ModelView<T>& model,
    const T* q,
    SingleWorkspace<T>& workspace) {
    for (int i = 0; i < model.njoints; ++i) {
        const auto type = static_cast<JointType>(model.joint_type[i]);
        const int qi = model.q_index[i];
        const SE3<T> motion = qi >= 0
            ? joint_pose(type, model.axis[i], q[qi])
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

template<class T>
void forward_kinematics(
    const ModelView<T>& model,
    const T* q,
    SingleWorkspace<T>& workspace,
    SE3<T>* output = nullptr) {
    detail::compute_kinematics(model, q, workspace);
    if (output != nullptr) {
        for (int i = 0; i < model.njoints; ++i) {
            output[i] = workspace.pose[i];
        }
    }
}

template<class T>
void forward_kinematics(
    const Model<T>& model,
    const T* q,
    SingleWorkspace<T>& workspace,
    SE3<T>* output = nullptr) {
    forward_kinematics(model.view(), q, workspace, output);
}

} // namespace articulus
