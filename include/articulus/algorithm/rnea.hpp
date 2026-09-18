#pragma once

#include <articulus/algorithm/kinematics.hpp>

namespace articulus
{

    namespace detail
    {

        // external_forces is body-aligned, including the root at index zero. Each
        // force is expressed in the corresponding body frame. A null pointer
        // means that no external forces are applied.
        template <class T>
        void rnea_unchecked(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* v, const T* a, const SpatialForce<T>* external_forces, T* tau)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);

            for (int i = 0; i < model.njoints; ++i) {
                const SpatialMotion<T> vj = model.v_index[i] >= 0
                    ? detail::joint_motion_from_subspace(model, i, v + model.v_index[i])
                    : SpatialMotion<T> { };
                const SpatialMotion<T> a_motion = model.v_index[i] >= 0
                    ? detail::joint_motion_from_subspace(model, i, a + model.v_index[i])
                    : SpatialMotion<T> { };

                const int parent = model.parent[i];
                const SpatialMotion<T> parent_v
                    = parent >= 0 ? workspace.v[parent] : SpatialMotion<T> { };
                const SpatialMotion<T> parent_a = parent >= 0
                    ? workspace.a[parent]
                    : SpatialMotion<T> { Vec3<T> { }, -model.gravity };

                workspace.v[i] = workspace.Xup[i].apply_motion(parent_v) + vj;
                workspace.c[i] = cross_motion(workspace.v[i], vj);
                workspace.a[i]
                    = workspace.Xup[i].apply_motion(parent_a) + a_motion + workspace.c[i];

                const SpatialForce<T> momentum = model.inertia[i].momentum(workspace.v[i]);
                workspace.f[i]
                    = model.inertia[i].mul(workspace.a[i]) + cross_force(workspace.v[i], momentum);
                if (external_forces != nullptr) {
                    workspace.f[i].torque -= external_forces[i].torque;
                    workspace.f[i].force -= external_forces[i].force;
                }
            }

            for (int i = model.njoints - 1; i >= 0; --i) {
                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int column = 0; column < model.joint_nv[i]; ++column) {
                        const SpatialMotion<T> S = model.joint_subspaces[i * 6 + column];
                        tau[vi + column] = S.angular.dot(workspace.f[i].torque)
                            + S.linear.dot(workspace.f[i].force);
                    }
                }
                const int parent = model.parent[i];
                if (parent >= 0) {
                    workspace.f[parent] += workspace.Xup[i].apply_force_to_parent(workspace.f[i]);
                }
            }
        }

    } // namespace detail

    template <class T>
    void rnea(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau output");
#endif
        detail::rnea_unchecked(model, workspace, q, v, a, external_forces, tau);
    }

    template <class T>
    void rnea(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau output");
#endif
        detail::rnea_unchecked(model.view(), workspace, q, v, a, external_forces, tau);
    }

    template <class T>
    void rnea(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

    template <class T>
    void rnea(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

} // namespace articulus
