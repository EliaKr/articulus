#pragma once

// RNEA that keeps its per-body state, and an rnea_vjp that starts from it instead of running RNEA
// again (internal: articulus.torch calls the first in its forward and the second in its
// backward).
//
// rnea_vjp_reverse() reads the transforms, the body velocities and accelerations and the
// propagated body forces: the whole of RNEA's own work (unlike ABA, whose reverse needs only its
// factorization; see aba_factors.hpp). The transforms and forces are kept; the velocities and
// accelerations are rebuilt from them by two cheap sweeps, which halves the kept state (it goes
// through memory on the batched backends), and the contact wrenches from the transforms.

#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace articulus::detail
{

    // RNEA's per-body transforms and forces for one robot, in the Workspace's layout.
    template <class T> struct RneaState
    {
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialForce<T>> f;

        explicit RneaState(const Workspace<T>& workspace) :
            Xup(workspace.Xup.size()), f(workspace.f.size())
        { }
    };

    // rnea(), also copying its transforms and forces into `state` (sized for `workspace`).
    template <class T>
    void rnea_keep_state_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
        RneaState<T>& state, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* tau, const ContactForces<T>* contacts = nullptr)
    {
        rnea_unchecked(model, workspace, q, v, a, external_forces, tau, contacts);
        std::copy(workspace.Xup.begin(), workspace.Xup.end(), state.Xup.begin());
        std::copy(workspace.f.begin(), workspace.f.end(), state.f.begin());
    }

    template <bool HasMimic, class T>
    void rnea_vjp_from_state_impl(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, RneaState<T>& state, const T* v, const T* a, const T* tau_bar,
        const SpatialForce<T>* external_forces, T* q_bar, T* v_bar, T* a_bar,
        const ContactForces<T>* contacts)
    {
        DynamicsContext<T, HasMimic> context { model, v, a, state.Xup.data(), workspace.v.data(),
            workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), state.f.data(), external_forces, nullptr };
        vjp.zero();
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        std::fill(a_bar, a_bar + model.nv, T(0));
        context.tau_bar_input = tau_bar;
        context.velocity_cotangent_data = vjp.velocity_cotangent_data();
        context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
        context.force_cotangent_data = vjp.force_cotangent_data();
        context.q_bar_output = q_bar;
        context.v_bar_output = v_bar;
        context.a_bar_output = a_bar;
        AttachedContacts<T> attached;
        attach_contacts(context, workspace, contacts, attached);
        algorithm_core::forward_velocities(context);
        algorithm_core::forward_accelerations(
            context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        algorithm_core::contact_wrenches_hook(context);
        algorithm_core::rnea_vjp_reverse(context);
    }

    // rnea_vjp()'s cotangents from the state rnea_keep_state_unchecked() left in `state` for the
    // same (q, v, a, external_forces, contacts).
    template <class T>
    void rnea_vjp_from_state_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, RneaState<T>& state, const T* v, const T* a, const T* tau_bar,
        const SpatialForce<T>* external_forces, T* q_bar, T* v_bar, T* a_bar,
        const ContactForces<T>* contacts = nullptr)
    {
        workspace.invalidate_body_state();
        if (model.nmimic > 0) {
            rnea_vjp_from_state_impl<true>(model, workspace, vjp, state, v, a, tau_bar,
                external_forces, q_bar, v_bar, a_bar, contacts);
        } else {
            rnea_vjp_from_state_impl<false>(model, workspace, vjp, state, v, a, tau_bar,
                external_forces, q_bar, v_bar, a_bar, contacts);
        }
    }

} // namespace articulus::detail
