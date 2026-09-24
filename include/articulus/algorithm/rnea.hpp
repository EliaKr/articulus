#pragma once

/**
 * @file rnea.hpp
 * @brief Recursive Newton--Euler inverse dynamics for one robot.
 */

#include <articulus/algorithm/detail/core/rnea.hpp>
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
            DynamicsContext<T> context { model, v, a, workspace.Xup.data(), workspace.v.data(),
                workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
                workspace.frame_a.data(), workspace.f.data(), external_forces, tau };
            algorithm_core::rnea(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

    } // namespace detail

    /**
     * @brief Compute generalized forces \f$\tau\f$ from \f$(q,v,a)\f$.
     *
     * Optional external forces contain one body-aligned wrench per body,
     * including the root, expressed in body coordinates. The output uses the
     * model's concatenated `nv` tangent ordering.
     */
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
