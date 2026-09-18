#pragma once

#include <articulus/algorithm/simd/detail/dynamics.hpp>

namespace articulus::simd
{

    // Compute inverse dynamics for every robot in the batch. Generalized
    // vectors use coordinate-major, robot-fastest storage. External forces
    // use body-major, robot-fastest storage and are expressed in body frames.
    template <bool Validate, class T, int Width>
    void rnea_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "v input");
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "a input");
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        using P = Pack<T, Width>;
        const int batch_size = workspace.batch_size();
        const int packed_batch_size = workspace.packed_batch_size();
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        workspace.parallel_for(packed_batch_size, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int body = 0; body < model.num_bodies(); ++body) {
                const std::size_t index = workspace.body_index(body, packed_robot);
                P joint_v[6] { };
                P joint_a[6] { };
                const int vi = model.v_index()[body];
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < workspace.joint_nv_data()[body];
                        ++coordinate) {
                        joint_v[coordinate] = detail::load_coordinate<T, Width>(
                            v, vi + coordinate, batch_size, base);
                        joint_a[coordinate] = detail::load_coordinate<T, Width>(
                            a, vi + coordinate, batch_size, base);
                    }
                }
                const SpatialMotion<P> joint_velocity = detail::packed_joint_motion<T, Width>(
                    workspace.joint_subspace_data(body), joint_v, workspace.joint_nv_data()[body]);
                const SpatialMotion<P> joint_acceleration = detail::packed_joint_motion<T, Width>(
                    workspace.joint_subspace_data(body), joint_a, workspace.joint_nv_data()[body]);
                const int parent = model.parent()[body];
                const SpatialMotion<P> parent_velocity = parent >= 0
                    ? workspace.v_data()[workspace.body_index(parent, packed_robot)]
                    : SpatialMotion<P> { };
                const SpatialMotion<P> parent_acceleration = parent >= 0
                    ? workspace.a_data()[workspace.body_index(parent, packed_robot)]
                    : SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } };

                workspace.v_data()[index]
                    = workspace.Xup_data()[index].apply_motion(parent_velocity) + joint_velocity;
                workspace.c_data()[index] = cross_motion(workspace.v_data()[index], joint_velocity);
                workspace.a_data()[index]
                    = workspace.Xup_data()[index].apply_motion(parent_acceleration)
                    + joint_acceleration + workspace.c_data()[index];
                workspace.f_data()[index]
                    = workspace.spatial_inertia_data()[body].mul(workspace.a_data()[index])
                    + cross_force(workspace.v_data()[index],
                        workspace.spatial_inertia_data()[body].momentum(workspace.v_data()[index]));
                if (external_forces != nullptr) {
                    const SpatialForce<P> external = detail::load_external_force<T, Width>(
                        external_forces, body, batch_size, base);
                    workspace.f_data()[index].torque -= external.torque;
                    workspace.f_data()[index].force -= external.force;
                }
            }

            for (int body = model.num_bodies() - 1; body >= 0; --body) {
                const std::size_t index = workspace.body_index(body, packed_robot);
                const int vi = model.v_index()[body];
                if (vi >= 0) {
                    for (int column = 0; column < workspace.joint_nv_data()[body]; ++column) {
                        const SpatialMotion<P> subspace
                            = workspace.joint_subspace_data(body)[column];
                        const P value = detail::motion_force_dot<T, Width>(
                            subspace, workspace.f_data()[index]);
                        detail::store_coordinate<T, Width>(
                            value, tau, vi + column, batch_size, base);
                    }
                }
                const int parent = model.parent()[body];
                if (parent >= 0) {
                    workspace.f_data()[workspace.body_index(parent, packed_robot)]
                        += workspace.Xup_data()[index].apply_force_to_parent(
                            workspace.f_data()[index]);
                }
            }
        });
    }

    // The raw workspace entry point retains boundary validation. Batch and
    // BatchView already validate their storage and ownership when constructed,
    // so their hot path goes directly through the unchecked implementation.
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
        rnea_impl<true>(model, workspace, q, v, a, external_forces, tau);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Batch<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, BatchView<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

} // namespace articulus::simd
