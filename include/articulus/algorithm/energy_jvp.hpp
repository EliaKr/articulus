#pragma once

// clang-format off
/**
 * @file energy_jvp.hpp
 * @brief The tangent of the generalized gravity along @f$\delta q@f$.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/energy.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <algorithm>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$g(q)@f$ and its tangent along @f$\delta q@f$.
     */
    // clang-format on
    template <class T>
    void generalized_gravity_jvp(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, dq, g, dg);
        detail::DynamicsProductArguments<T> arguments;
        arguments.dq = dq;
        arguments.y = g;
        arguments.dy = dg;
        detail::run_dynamics_product<detail::DynamicsProduct::generalized_gravity_jvp>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        generalized_gravity_jvp(model.view(), workspace, q, dq, g, dg);
    }

    namespace detail
    {
        template <bool HasMimic, class T>
        void generalized_gravity_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const TangentGroup<T>& tangents, T* g, T* dg)
        {
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            std::fill_n(g, nv, T(0));
            std::fill_n(dg, static_cast<std::size_t>(tangents.count) * nv, T(0));
            DynamicsContext<T, HasMimic> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            context.articulated_bias_data = workspace.articulated_bias.data();
            const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
            algorithm_core::add_world_map_transpose(context, root, g);
            if (tangents.dq == nullptr) {
                return;
            }
            for (int j = 0; j < tangents.count; ++j) {
                const std::size_t offset = static_cast<std::size_t>(j) * nv;
                algorithm_core::add_world_rate_transpose(
                    context, tangents.dq + offset, root, dg + offset);
            }
        }
    } // namespace detail

    /** @overload */
    template <class T>
    void generalized_gravity_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const TangentGroup<T>& tangents, T* g, T* dg)
    {
        detail::require_tangent_count(tangents.count, "generalized_gravity_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(g, static_cast<std::size_t>(model.nv), "g output");
        detail::require_buffer(dg,
            static_cast<std::size_t>(tangents.count) * static_cast<std::size_t>(model.nv),
            "dg output");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            detail::generalized_gravity_jvp_group_impl<true>(model, workspace, tangents, g, dg);
        } else {
            detail::generalized_gravity_jvp_group_impl<false>(model, workspace, tangents, g, dg);
        }
    }

    /** @overload */
    template <class T>
    void generalized_gravity_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const TangentGroup<T>& tangents, T* g, T* dg)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        generalized_gravity_jvp(model.view(), workspace, q, tangents, g, dg);
    }

} // namespace articulus
