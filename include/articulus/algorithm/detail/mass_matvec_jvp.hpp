#pragma once

// Single-pass gravity-free JVPs of mass_matvec (M(q) x) and inverse_mass_matvec (M(q)^-1 x):
//
//   M(q) x = RNEA_0(q, 0, x), so d(M x) = RNEA_0_JVP(q, 0, x; dq, 0, dx) in one pass.
//   M(q) z = x => d(M z) = dx => dz = M(q)^-1 (dx - RNEA_0_JVP(q, 0, z; dq, 0, 0)),
//   using one position-only ABA factorization of M(q) and two matrix-free solves.

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <cstddef>
#include <vector>

namespace articulus::detail
{

    template <bool HasMimic, class T>
    void mass_matvec_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* x, const T* dq, const T* dx, T* y, T* dy)
    {
        const std::vector<T> zero(static_cast<std::size_t>(model.nv), T(0));
        DynamicsContext<T, HasMimic> context { model, zero.data(), x, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, y };
        context.dq_input = dq;
        context.dv_input = zero.data();
        context.da_input = dx;
        context.tangent_velocity_data = jvp.tangent_velocity_data();
        context.tangent_acceleration_data = jvp.tangent_acceleration_data();
        context.tangent_force_data = jvp.tangent_force_data();
        context.dtau_output = dy;
        algorithm_core::rnea_jvp(context, SpatialMotion<T> { });
    }

    template <class T>
    void mass_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* x, const T* dq, const T* dx, T* y, T* dy)
    {
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            mass_matvec_jvp_impl<true>(model, workspace, jvp, x, dq, dx, y, dy);
        } else {
            mass_matvec_jvp_impl<false>(model, workspace, jvp, x, dq, dx, y, dy);
        }
    }

    template <bool HasMimic, class T>
    void inverse_mass_matvec_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* x, const T* dq, const T* dx, T* z, T* dz)
    {
        const int nv = model.nv;
        const std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
        std::vector<T> scratch_tau(static_cast<std::size_t>(nv));
        DynamicsContext<T, HasMimic> context { model, zero.data(), nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, scratch_tau.data() };
        context.articulated_inertia_data = workspace.articulated_inertia.data();
        context.articulated_U_data = workspace.articulated_U.data();
        context.articulated_D_factor_data = workspace.articulated_D_factor.data();
        context.articulated_D_inverse_scalar_data = workspace.articulated_D_inverse_scalar.data();
        context.articulated_u_data = workspace.articulated_u.data();
        if constexpr (HasMimic) {
            auto& scratch = workspace.mimic_aba;
            context.mimic_ub_data = scratch.ub.data();
            context.mimic_ustar_data = scratch.ustar.data();
            context.mimic_dacc_data = scratch.dacc.data();
            context.mimic_dstar_data = scratch.dstar.data();
            context.mimic_eacc_data = scratch.eacc.data();
            context.mimic_estar_data = scratch.estar.data();
            context.mimic_value_data = scratch.value.data();
            context.mimic_tmp_data = scratch.tmp.data();
            context.mimic_sq_offset_data = scratch.sq_offset.data();
        }
        context.tangent_velocity_data = jvp.tangent_velocity_data();
        context.tangent_acceleration_data = jvp.tangent_acceleration_data();
        context.tangent_force_data = jvp.tangent_force_data();

        algorithm_core::initialize_aba_position_only(context);
        bool ok;
        if constexpr (HasMimic) {
            algorithm_core::initialize_mimic_clusters(context);
            ok = algorithm_core::backward_aba_clustered<false>(context);
        } else {
            ok = algorithm_core::backward_aba_position_only(context);
        }
        if (!ok) {
            context.handle_aba_failure(0);
        }

        for (int dof = 0; dof < nv; ++dof) {
            z[dof] = x[dof];
        }
        context.dtau_output = z;
        context.ddq_output = z;
        for (int body = 0; body < context.body_count(); ++body) {
            context.tangent_force(body) = SpatialForce<T> { };
        }
        if constexpr (HasMimic) {
            algorithm_core::solve_mass_clustered_from_aba_factors(context);
        } else {
            algorithm_core::solve_mass_from_aba_factors(context);
        }

        context.a_input = z;
        context.dq_input = dq;
        context.dv_input = zero.data();
        context.da_input = nullptr;
        context.dtau_output = dz;
        algorithm_core::rnea_jvp(context, SpatialMotion<T> { });

        for (int dof = 0; dof < nv; ++dof) {
            dz[dof] = dx[dof] - dz[dof];
        }
        context.dtau_output = dz;
        context.ddq_output = dz;
        for (int body = 0; body < context.body_count(); ++body) {
            context.tangent_force(body) = SpatialForce<T> { };
        }
        if constexpr (HasMimic) {
            algorithm_core::solve_mass_clustered_from_aba_factors(context);
        } else {
            algorithm_core::solve_mass_from_aba_factors(context);
        }
    }

    template <class T>
    void inverse_mass_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const T* dq, const T* dx, T* z, T* dz)
    {
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            inverse_mass_matvec_jvp_impl<true>(model, workspace, jvp, x, dq, dx, z, dz);
        } else {
            inverse_mass_matvec_jvp_impl<false>(model, workspace, jvp, x, dq, dx, z, dz);
        }
    }

    template <bool HasMimic, class T>
    void mass_matvec_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* x, const TangentGroup<T>& tangents, T* y, T* dy)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        const std::vector<T> zero(nv, T(0));
        DynamicsContext<T, HasMimic> context { model, zero.data(), x, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, y };
        context.tangent_velocity_data = jvp.tangent_velocity_data();
        context.tangent_acceleration_data = jvp.tangent_acceleration_data();
        context.tangent_force_data = jvp.tangent_force_data();
        algorithm_core::rnea(context, SpatialMotion<T> { });
        for (int j = 0; j < tangents.count; ++j) {
            const std::size_t offset = static_cast<std::size_t>(j) * nv;
            context.dq_input = tangents.dq != nullptr ? tangents.dq + offset : nullptr;
            context.dv_input = nullptr;
            context.da_input = tangents.dx != nullptr ? tangents.dx + offset : nullptr;
            context.dtau_output = dy + offset;
            algorithm_core::rnea_jvp_tangent(context);
        }
    }

    template <class T>
    void mass_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* x, const TangentGroup<T>& tangents, T* y, T* dy)
    {
        require_tangent_count(tangents.count, "mass_matvec_jvp");
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            mass_matvec_jvp_group_impl<true>(model, workspace, jvp, x, tangents, y, dy);
        } else {
            mass_matvec_jvp_group_impl<false>(model, workspace, jvp, x, tangents, y, dy);
        }
    }

    template <bool HasMimic, class T>
    void inverse_mass_matvec_jvp_group_impl(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* x, const TangentGroup<T>& tangents, T* z, T* dz)
    {
        const int nv = model.nv;
        const std::size_t nv_size = static_cast<std::size_t>(nv);
        const std::vector<T> zero(nv_size, T(0));
        std::vector<T> scratch_tau(nv_size);
        DynamicsContext<T, HasMimic> context { model, zero.data(), nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, scratch_tau.data() };
        context.articulated_inertia_data = workspace.articulated_inertia.data();
        context.articulated_U_data = workspace.articulated_U.data();
        context.articulated_D_factor_data = workspace.articulated_D_factor.data();
        context.articulated_D_inverse_scalar_data = workspace.articulated_D_inverse_scalar.data();
        context.articulated_u_data = workspace.articulated_u.data();
        if constexpr (HasMimic) {
            auto& scratch = workspace.mimic_aba;
            context.mimic_ub_data = scratch.ub.data();
            context.mimic_ustar_data = scratch.ustar.data();
            context.mimic_dacc_data = scratch.dacc.data();
            context.mimic_dstar_data = scratch.dstar.data();
            context.mimic_eacc_data = scratch.eacc.data();
            context.mimic_estar_data = scratch.estar.data();
            context.mimic_value_data = scratch.value.data();
            context.mimic_tmp_data = scratch.tmp.data();
            context.mimic_sq_offset_data = scratch.sq_offset.data();
        }
        context.tangent_velocity_data = jvp.tangent_velocity_data();
        context.tangent_acceleration_data = jvp.tangent_acceleration_data();
        context.tangent_force_data = jvp.tangent_force_data();

        algorithm_core::initialize_aba_position_only(context);
        bool ok;
        if constexpr (HasMimic) {
            algorithm_core::initialize_mimic_clusters(context);
            ok = algorithm_core::backward_aba_clustered<false>(context);
        } else {
            ok = algorithm_core::backward_aba_position_only(context);
        }
        if (!ok) {
            context.handle_aba_failure(0);
        }

        for (int dof = 0; dof < nv; ++dof) {
            z[dof] = x[dof];
        }
        context.dtau_output = z;
        context.ddq_output = z;
        for (int body = 0; body < context.body_count(); ++body) {
            context.tangent_force(body) = SpatialForce<T> { };
        }
        if constexpr (HasMimic) {
            algorithm_core::solve_mass_clustered_from_aba_factors(context);
        } else {
            algorithm_core::solve_mass_from_aba_factors(context);
        }

        // Primal RNEA at (q, v=0, a=z, gravity=0) once for all tangents.
        context.a_input = z;
        algorithm_core::rnea(context, SpatialMotion<T> { });

        for (int j = 0; j < tangents.count; ++j) {
            const std::size_t offset = static_cast<std::size_t>(j) * nv_size;
            T* dz_j = dz + offset;
            context.dq_input = tangents.dq != nullptr ? tangents.dq + offset : nullptr;
            context.dv_input = nullptr;
            context.da_input = nullptr;
            context.dtau_output = dz_j;
            algorithm_core::rnea_jvp_tangent(context);

            const T* dx_j = tangents.dx != nullptr ? tangents.dx + offset : nullptr;
            for (int dof = 0; dof < nv; ++dof) {
                dz_j[dof] = (dx_j != nullptr ? dx_j[dof] : T(0)) - dz_j[dof];
            }
            context.dtau_output = dz_j;
            context.ddq_output = dz_j;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                algorithm_core::solve_mass_from_aba_factors(context);
            }
        }
    }

    template <class T>
    void inverse_mass_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, const TangentGroup<T>& tangents, T* z, T* dz)
    {
        require_tangent_count(tangents.count, "inverse_mass_matvec_jvp");
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        if (model.nmimic > 0) {
            inverse_mass_matvec_jvp_group_impl<true>(model, workspace, jvp, x, tangents, z, dz);
        } else {
            inverse_mass_matvec_jvp_group_impl<false>(model, workspace, jvp, x, tangents, z, dz);
        }
    }

} // namespace articulus::detail
