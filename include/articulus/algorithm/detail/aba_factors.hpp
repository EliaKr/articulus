#pragma once

// ABA that keeps its factorization of M(q), and an aba_vjp that starts from it instead of running
// ABA again (internal: articulus.torch calls the first in its forward and the second in its
// backward).
//
// What aba_vjp_reverse() reads from ABA is only the factorization: U, D-factor (multi-DOF
// joints) and Dinv (1-DOF joints), plus, for a mimic model, the clusters' Ub, Ustar and Dstar.
// The articulated inertias and biases are not read, and u, eacc/estar, value and tmp are
// rewritten by the mass solve. Everything else the reverse needs (transforms, body velocities
// and accelerations) is rebuilt from (q, v, a) by the kinematics and RNEA's forward passes,
// which skips ABA's inward sweep, its most expensive part.

#include <articulus/algorithm/aba_vjp.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace articulus::detail
{

    // ABA's factorization of M(q) for one robot, in the Workspace's layout.
    template <class T> struct AbaFactors
    {
        std::vector<SpatialForce<T>> U;
        std::vector<T> D_factor;
        std::vector<T> D_inverse_scalar;
        std::vector<SpatialForce<T>> mimic_ub;
        std::vector<SpatialForce<T>> mimic_ustar;
        std::vector<T> mimic_dstar;

        explicit AbaFactors(const Workspace<T>& workspace) :
            U(workspace.articulated_U.size()),
            D_factor(workspace.articulated_D_factor.size()),
            D_inverse_scalar(workspace.articulated_D_inverse_scalar.size()),
            mimic_ub(workspace.mimic_aba.ub.size()),
            mimic_ustar(workspace.mimic_aba.ustar.size()),
            mimic_dstar(workspace.mimic_aba.dstar.size())
        { }
    };

    template <class Context>
    void attach_aba_factors(Context& context, Workspace<typename Context::value_type>& workspace,
        AbaFactors<typename Context::value_type>& factors)
    {
        context.articulated_U_data = factors.U.data();
        context.articulated_D_factor_data = factors.D_factor.data();
        context.articulated_D_inverse_scalar_data = factors.D_inverse_scalar.data();
        if constexpr (Context::has_mimic) {
            auto& scratch = workspace.mimic_aba;
            context.mimic_ub_data = factors.mimic_ub.data();
            context.mimic_ustar_data = factors.mimic_ustar.data();
            context.mimic_dacc_data = scratch.dacc.data();
            context.mimic_dstar_data = factors.mimic_dstar.data();
            context.mimic_eacc_data = scratch.eacc.data();
            context.mimic_estar_data = scratch.estar.data();
            context.mimic_value_data = scratch.value.data();
            context.mimic_tmp_data = scratch.tmp.data();
            context.mimic_sq_offset_data = scratch.sq_offset.data();
        }
    }

    template <bool HasMimic, class T>
    DynamicsContext<T, HasMimic> aba_factors_context(const ModelView<T>& model,
        Workspace<T>& workspace, AbaFactors<T>& factors, const T* q, const T* v, const T* a_input,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        if constexpr (HasMimic) {
            detail::compute_velocities(model, workspace, v);
        }
        DynamicsContext<T, HasMimic> context { model, v, a_input, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), external_forces, nullptr, tau, a,
            workspace.articulated_inertia.data(), workspace.articulated_U.data(),
            workspace.articulated_bias.data(), workspace.articulated_D_factor.data(),
            workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };
        attach_aba_factors(context, workspace, factors);
        return context;
    }

    template <bool HasMimic, class T>
    void aba_keep_factors_pass(const ModelView<T>& model, Workspace<T>& workspace,
        AbaFactors<T>& factors, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a, const ContactForces<T>* contacts)
    {
        auto context = aba_factors_context<HasMimic>(
            model, workspace, factors, q, v, static_cast<const T*>(nullptr), tau, external_forces, a);
        AttachedContacts<T> attached;
        attach_contacts(context, workspace, contacts, attached);
        if constexpr (!HasMimic) {
            algorithm_core::forward_velocities(context);
        }
        algorithm_core::initialize_aba(context);
        if constexpr (HasMimic) {
            algorithm_core::initialize_mimic_clusters(context);
            if (!algorithm_core::backward_aba_clustered<true>(context)) {
                context.handle_aba_failure(0);
            }
            algorithm_core::forward_aba_clustered(
                context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        } else {
            if (!algorithm_core::backward_aba(context)) {
                context.handle_aba_failure(0);
            }
            algorithm_core::forward_aba(context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }
        context.finish_aba();
    }

    // aba(), also writing its factorization into `factors` (sized for `workspace`).
    template <class T>
    void aba_keep_factors_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
        AbaFactors<T>& factors, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a, const ContactForces<T>* contacts = nullptr)
    {
        try {
            if (model.nmimic > 0) {
                aba_keep_factors_pass<true>(
                    model, workspace, factors, q, v, tau, external_forces, a, contacts);
            } else {
                aba_keep_factors_pass<false>(
                    model, workspace, factors, q, v, tau, external_forces, a, contacts);
            }
        } catch (...) {
            std::fill(a, a + model.nv, std::numeric_limits<T>::quiet_NaN());
            throw;
        }
    }

    template <bool HasMimic, class T>
    void aba_vjp_from_factors_pass(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, AbaFactors<T>& factors, const T* q, const T* v, const T* tau,
        const T* a, const T* a_bar, const SpatialForce<T>* external_forces, T* tau_bar, T* q_bar,
        T* v_bar, const ContactForces<T>* contacts)
    {
        auto context = aba_factors_context<HasMimic>(
            model, workspace, factors, q, v, a, tau, external_forces, static_cast<T*>(nullptr));
        AttachedContacts<T> attached;
        attach_contacts(context, workspace, contacts, attached);
        if constexpr (!HasMimic) {
            algorithm_core::forward_velocities(context);
        }
        algorithm_core::contact_wrenches_hook(context);
        algorithm_core::forward_accelerations(
            context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });

        context.acceleration_bar_input = a_bar;
        context.tau_output = tau_bar;
        context.dtau_output = tau_bar;
        context.ddq_output = tau_bar;
        vjp.zero();
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        context.velocity_cotangent_data = vjp.velocity_cotangent_data();
        context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
        context.force_cotangent_data = vjp.force_cotangent_data();
        context.tangent_force_data = vjp.mass_solve_force_data();
        context.tangent_acceleration_data = vjp.mass_solve_acceleration_data();
        context.tau_bar_input = tau_bar;
        context.q_bar_output = q_bar;
        context.v_bar_output = v_bar;
        context.a_bar_output = vjp.discard_a_bar_data();
        if constexpr (HasMimic) {
            algorithm_core::aba_vjp_reverse_clustered(context);
        } else {
            algorithm_core::aba_vjp_reverse(context);
        }
    }

    // aba_vjp()'s cotangents from the factorization aba_keep_factors_unchecked() left in
    // `factors` for the same (q, v, tau, external_forces, contacts), and its output `a`.
    template <class T>
    void aba_vjp_from_factors_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, AbaFactors<T>& factors, const T* q, const T* v, const T* tau,
        const T* a, const T* a_bar, const SpatialForce<T>* external_forces, T* tau_bar, T* q_bar,
        T* v_bar, const ContactForces<T>* contacts = nullptr)
    {
        try {
            if (model.nmimic > 0) {
                aba_vjp_from_factors_pass<true>(model, workspace, vjp, factors, q, v, tau, a,
                    a_bar, external_forces, tau_bar, q_bar, v_bar, contacts);
            } else {
                aba_vjp_from_factors_pass<false>(model, workspace, vjp, factors, q, v, tau, a,
                    a_bar, external_forces, tau_bar, q_bar, v_bar, contacts);
            }
        } catch (...) {
            std::fill(tau_bar, tau_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
            std::fill(q_bar, q_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
            std::fill(v_bar, v_bar + model.nv, std::numeric_limits<T>::quiet_NaN());
            throw;
        }
    }

} // namespace articulus::detail
