#pragma once

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/detail/dynamics_products.hpp>
#include <articulus/algorithm/detail/mimic_tree.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus::detail
{

    // The scalar backend of core/dense_derivatives.hpp: `run(context)` on `model`, or on the
    // tree_view() of a mimic model, at q, which is then the tree layout's.
    template <class T, class Run>
    void dense_derivatives_run(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, Run&& run)
    {
        const bool tree = model.nmimic > 0;
        const ModelView<T> layout = tree ? tree_view(model) : model;
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(layout, q, workspace);
        DynamicsContext<T, false> context { layout, nullptr, nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), nullptr, nullptr };
        context.world_v_data = derivatives.world_v_data();
        context.world_a_data = derivatives.world_a_data();
        context.inertia6_data = derivatives.inertia6_data();
        context.coriolis6_data = derivatives.coriolis6_data();
        context.tangent_inertia6_data = derivatives.tangent_inertia6_data();
        context.tangent_coriolis6_data = derivatives.tangent_coriolis6_data();
        context.coord_c0_data = derivatives.coord_c0_data();
        context.coord_dv_data = derivatives.coord_dv_data();
        context.coord_e_data = derivatives.coord_e_data();
        context.minv_world_transform_data = workspace.minv_world_transform_data();
        if (tree) {
            auto& scratch = workspace.mimic_tree;
            context.world_subspace_data = scratch.world_subspace.data();
            context.ancestor_column_offset_data = scratch.ancestor_column_offset.data();
            context.ancestor_columns_data = scratch.ancestor_columns.data();
        } else {
            context.world_subspace_data = workspace.world_subspace_data();
            context.ancestor_column_offset_data = workspace.ancestor_column_offset_data();
            context.ancestor_columns_data = workspace.ancestor_columns_data();
        }
        run(context);
    }

    // The tree-layout state of a mimic model, or the public arrays unchanged.
    template <class T> struct DenseState
    {
        const T* q;
        const T* v;
        const T* dq;
        const T* dv;
    };

    template <class T>
    DenseState<T> dense_state(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv)
    {
        if (model.nmimic == 0) {
            return { q, v, dq, dv };
        }
        auto& tree = workspace.mimic_tree;
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv);
        T* tree_dq = derivatives.tree_vectors.data();
        T* tree_dv = tree_dq + nt;
        mimic_expand_positions(model, q, tree.q.data());
        if (v != nullptr) {
            mimic_expand_rates(model, v, tree.v.data());
        }
        if (dq != nullptr) {
            mimic_expand_rates(model, dq, tree_dq);
        }
        if (dv != nullptr) {
            mimic_expand_rates(model, dv, tree_dv);
        }
        return { tree.q.data(), v != nullptr ? tree.v.data() : nullptr,
            dq != nullptr ? tree_dq : nullptr, dv != nullptr ? tree_dv : nullptr };
    }

    // The JVP of C and dA_G: outputs zeroed, run, and with mimic joints projected.
    template <class T>
    void dense_jvp_run(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv, T* C,
        T* dC, T* rate, T* drate)
    {
        const int n = model.nv;
        const bool tree = model.nmimic > 0;
        const int nt = tree ? model.tree_nv : n;
        const auto state = dense_state(model, workspace, derivatives, q, v, dq, dv);
        T* const outputs[4] = { C, dC, rate, drate };
        T* tree_outputs[4] = { C, dC, rate, drate };
        if (tree) {
            tree_outputs[0] = C != nullptr ? derivatives.dtau_dq_scratch.data() : nullptr;
            tree_outputs[1] = dC != nullptr ? derivatives.dtau_dv_scratch.data() : nullptr;
            tree_outputs[2] = rate != nullptr ? derivatives.tree_frames.data() : nullptr;
            tree_outputs[3]
                = drate != nullptr ? derivatives.tree_frames.data() + std::size_t(nt) * 6 : nullptr;
        }
        for (int index = 0; index < 4; ++index) {
            if (tree_outputs[index] != nullptr) {
                const std::size_t size = static_cast<std::size_t>(nt) * (index < 2 ? nt : 6);
                std::fill(tree_outputs[index], tree_outputs[index] + size, T(0));
            }
        }
        dense_derivatives_run(model, workspace, derivatives, state.q, [&](auto& context) {
            algorithm_core::dense_jvp(context, state.v, state.dq, state.dv, tree_outputs[0],
                tree_outputs[1], tree_outputs[2], tree_outputs[3]);
        });
        if (tree) {
            for (int index = 0; index < 4; ++index) {
                if (outputs[index] == nullptr) {
                    continue;
                }
                if (index < 2) {
                    mimic_project_matrix(workspace, n, nt, tree_outputs[index], outputs[index]);
                } else {
                    mimic_project_entries(workspace, n, nt, 6, tree_outputs[index], outputs[index]);
                }
            }
        }
    }

    // The VJP of C, A_G, dA_G and I_G: cotangents lifted with mimic joints (I_G's needs none),
    // run, gradients projected.
    template <class T>
    void dense_vjp_run(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* C_bar,
        const T* map_bar, const T* rate_bar, T* q_bar, T* v_bar, const T* inertia_bar = nullptr)
    {
        const int n = model.nv;
        const bool tree = model.nmimic > 0;
        const int nt = tree ? model.tree_nv : n;
        const auto state = dense_state<T>(model, workspace, derivatives, q, v, nullptr, nullptr);
        const T* cotangents[3] = { C_bar, map_bar, rate_bar };
        T* gradients[2] = { q_bar, v_bar };
        if (tree) {
            T* lifted[3] = { derivatives.dtau_dq_scratch.data(), derivatives.tree_frames.data(),
                derivatives.tree_frames.data() + std::size_t(nt) * 6 };
            for (int index = 0; index < 3; ++index) {
                if (cotangents[index] != nullptr) {
                    mimic_lift(workspace, n, nt, index == 0 ? nt : 6, index == 0, cotangents[index],
                        lifted[index]);
                    cotangents[index] = lifted[index];
                }
            }
            gradients[0] = q_bar != nullptr ? derivatives.tree_vectors.data() : nullptr;
            gradients[1] = v_bar != nullptr ? derivatives.tree_vectors.data() + nt : nullptr;
        }
        for (T* gradient : gradients) {
            if (gradient != nullptr) {
                std::fill(gradient, gradient + nt, T(0));
            }
        }
        dense_derivatives_run(model, workspace, derivatives, state.q, [&](auto& context) {
            context.q_bar_output = gradients[0];
            context.v_bar_output = gradients[1];
            algorithm_core::dense_vjp(
                context, state.v, cotangents[0], cotangents[1], cotangents[2], inertia_bar);
        });
        if (tree) {
            if (q_bar != nullptr) {
                mimic_project_entries(workspace, n, nt, 1, gradients[0], q_bar);
            }
            if (v_bar != nullptr) {
                mimic_project_entries(workspace, n, nt, 1, gradients[1], v_bar);
            }
        }
    }

} // namespace articulus::detail
