#pragma once

/**
 * @file aba.hpp
 * @brief Articulated-body forward dynamics for one robot.
 */

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/kinematics.hpp>

namespace articulus
{
    namespace detail
    {

        template <class T>
        void compute_aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
            const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            compute_dynamics_kinematics(model, q, workspace);
            compute_velocities(model, workspace, v);

            DynamicsContext<T> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr, tau, a, workspace.articulated_inertia.data(),
                workspace.articulated_U.data(), workspace.articulated_bias.data(),
                workspace.articulated_D_factor.data(),
                workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };
            algorithm_core::aba(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

    } // namespace detail

    /**
     * @brief Compute generalized accelerations from `(q, v, tau)`.
     *
     * Optional external wrenches are one body-aligned force per body,
     * including the root, expressed in body coordinates. ABA uses articulated
     * elimination and does not form a dense mass matrix.
     */
    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
#endif
        workspace.invalidate_body_state();
        detail::compute_aba(model, workspace, q, v, tau, external_forces, a);
    }

    template <class T>
    void aba(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a output");
#endif
        workspace.invalidate_body_state();
        detail::compute_aba(model.view(), workspace, q, v, tau, external_forces, a);
    }

    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    template <class T>
    void aba(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

} // namespace articulus
