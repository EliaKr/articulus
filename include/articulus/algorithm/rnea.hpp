#pragma once

#include <articulus/algorithm/fk.hpp>

namespace articulus {

template<class T>
void rnea(
    const ModelView<T>& model,
    const T* q,
    const T* qd,
    const T* qdd,
    T* tau,
    SingleWorkspace<T>& workspace) {
    detail::compute_kinematics(model, q, workspace);

    for (int i = 0; i < model.njoints; ++i) {
        const auto type = static_cast<JointType>(model.joint_type[i]);
        const SpatialMotion<T> vj = model.v_index[i] >= 0
            ? detail::joint_motion(type, model.axis[i], qd[model.v_index[i]])
            : SpatialMotion<T>{};
        const SpatialMotion<T> qdd_motion = model.v_index[i] >= 0
            ? detail::joint_motion(type, model.axis[i], qdd[model.v_index[i]])
            : SpatialMotion<T>{};

        const int parent = model.parent[i];
        const SpatialMotion<T> parent_velocity = parent >= 0 ? workspace.v[parent] : SpatialMotion<T>{};
        const SpatialMotion<T> parent_acceleration = parent >= 0
            ? workspace.a[parent]
            : SpatialMotion<T>{Vec3<T>{}, -model.gravity};

        workspace.v[i] = workspace.Xup[i].apply_motion(parent_velocity) + vj;
        workspace.c[i] = cross_motion(workspace.v[i], vj);
        workspace.a[i] = workspace.Xup[i].apply_motion(parent_acceleration)
                       + qdd_motion + workspace.c[i];

        const SpatialForce<T> momentum = model.inertia[i].momentum(workspace.v[i]);
        workspace.f[i] = model.inertia[i].mul(workspace.a[i])
                       + cross_force(workspace.v[i], momentum);
    }

    for (int i = model.njoints - 1; i >= 0; --i) {
        const auto type = static_cast<JointType>(model.joint_type[i]);
        const int vi = model.v_index[i];
        if (vi >= 0) {
            const SpatialMotion<T> S = detail::joint_motion(type, model.axis[i], T(1));
            tau[vi] = S.angular.dot(workspace.f[i].torque) + S.linear.dot(workspace.f[i].force);
        }
        const int parent = model.parent[i];
        if (parent >= 0) {
            workspace.f[parent] += workspace.Xup[i].apply_force_to_parent(workspace.f[i]);
        }
    }
}

template<class T>
void rnea(
    const Model<T>& model,
    const T* q,
    const T* qd,
    const T* qdd,
    T* tau,
    SingleWorkspace<T>& workspace) {
    rnea(model.view(), q, qd, qdd, tau, workspace);
}

} // namespace articulus
