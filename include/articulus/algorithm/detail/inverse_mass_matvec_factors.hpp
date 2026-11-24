#pragma once

// inverse_mass_matvec() keeping its factorization of M(q) (the one aba keeps, see
// aba_factors.hpp: the position-only elimination gives the same U and D), and an
// inverse_mass_matvec_vjp that starts from it (internal: articulus.torch calls the first in its
// forward and the second in its backward). The VJP is x_bar = M^-1 z_bar and q_bar =
// -(the q cotangent of M(q) z for x_bar); with the factors kept, the backward runs no
// factorization: one solve for x_bar, and mass_matvec_vjp at the forward's own z.

#include <articulus/algorithm/detail/aba_factors.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>

#include <algorithm>
#include <limits>

namespace articulus::detail
{

    template <bool HasMimic, class T>
    DynamicsContext<T, HasMimic> inverse_mass_factors_context(const ModelView<T>& model,
        Workspace<T>& workspace, AbaFactors<T>& factors, SpatialForce<T>* tangent_force,
        SpatialMotion<T>* tangent_acceleration)
    {
        DynamicsContext<T, HasMimic> context { model, nullptr, nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, nullptr };
        context.articulated_inertia_data = workspace.articulated_inertia.data();
        context.articulated_u_data = workspace.articulated_u.data();
        context.tangent_force_data = tangent_force;
        context.tangent_acceleration_data = tangent_acceleration;
        attach_aba_factors(context, workspace, factors);
        return context;
    }

    // out = M^-1 rhs from the factors in `context` (out may alias rhs).
    template <class Context, class T>
    void solve_with_factors(Context& context, const T* rhs, T* out)
    {
        std::copy(rhs, rhs + context.model.nv, out);
        context.dtau_output = out;
        context.ddq_output = out;
        for (int body = 0; body < context.body_count(); ++body) {
            context.tangent_force(body) = SpatialForce<T> { };
        }
        if constexpr (Context::has_mimic) {
            algorithm_core::solve_mass_clustered_from_aba_factors(context);
        } else {
            algorithm_core::solve_mass_from_aba_factors(context);
        }
    }

    template <bool HasMimic, class T>
    void inverse_mass_matvec_keep_factors_pass(const ModelView<T>& model, Workspace<T>& workspace,
        AbaFactors<T>& factors, SpatialForce<T>* tangent_force,
        SpatialMotion<T>* tangent_acceleration, const T* x, T* z)
    {
        auto context = inverse_mass_factors_context<HasMimic>(
            model, workspace, factors, tangent_force, tangent_acceleration);
        algorithm_core::initialize_aba_position_only(context);
        // Every kept entry is written: the position-only initialization does not reset the joints
        // the way initialize_aba does.
        for (int body = 0; body < context.body_count(); ++body) {
            context.reset_aba_joint(body);
        }
        bool succeeded;
        if constexpr (HasMimic) {
            algorithm_core::initialize_mimic_clusters(context);
            succeeded = algorithm_core::backward_aba_clustered<false>(context);
        } else {
            succeeded = algorithm_core::backward_aba_position_only(context);
        }
        if (!succeeded) {
            context.handle_aba_failure(0);
        }
        solve_with_factors(context, x, z);
    }

    // inverse_mass_matvec(), also writing its factorization into `factors` (sized for
    // `workspace`).
    template <class T>
    void inverse_mass_matvec_keep_factors_unchecked(const ModelView<T>& model,
        Workspace<T>& workspace, AbaFactors<T>& factors, VjpWorkspace<T>& vjp, const T* q,
        const T* x, T* z)
    {
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        try {
            if (model.nmimic > 0) {
                inverse_mass_matvec_keep_factors_pass<true>(model, workspace, factors,
                    vjp.mass_solve_force_data(), vjp.mass_solve_acceleration_data(), x, z);
            } else {
                inverse_mass_matvec_keep_factors_pass<false>(model, workspace, factors,
                    vjp.mass_solve_force_data(), vjp.mass_solve_acceleration_data(), x, z);
            }
        } catch (...) {
            std::fill(z, z + model.nv, std::numeric_limits<T>::quiet_NaN());
            throw;
        }
    }

    // inverse_mass_matvec_vjp()'s cotangents from the factorization
    // inverse_mass_matvec_keep_factors_unchecked() left in `factors` for the same q, and its z.
    template <class T>
    void inverse_mass_matvec_vjp_from_factors_unchecked(const Model<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, AbaFactors<T>& factors, const T* q,
        const T* z, const T* z_bar, T* q_bar, T* x_bar)
    {
        const ModelView<T> view = model.view();
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(view, q, workspace);
        if (view.nmimic > 0) {
            auto context = inverse_mass_factors_context<true>(view, workspace, factors,
                vjp.mass_solve_force_data(), vjp.mass_solve_acceleration_data());
            solve_with_factors(context, z_bar, x_bar);
        } else {
            auto context = inverse_mass_factors_context<false>(view, workspace, factors,
                vjp.mass_solve_force_data(), vjp.mass_solve_acceleration_data());
            solve_with_factors(context, z_bar, x_bar);
        }
        mass_matvec_vjp(
            model, workspace, vjp, q, z, x_bar, vjp.mass_y.data(), q_bar, vjp.mass_x_bar.data());
        for (int i = 0; i < view.nv; ++i) {
            q_bar[i] = -q_bar[i];
        }
    }

} // namespace articulus::detail
