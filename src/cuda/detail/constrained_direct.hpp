#pragma once

#include "constrained_common.hpp"

namespace articulus::cuda::detail
{

    namespace
    {

        namespace core = articulus::detail::algorithm_core;
        namespace dense = articulus::detail;

        // The direct solver: the free dynamics (or the impulses' free residual) and the maps,
        // each robot's dense solve, then its tangent or cotangent.
        // The kept dense factors of robot `kept_robot`, copied into robot `env`'s own scratch (the
        // kept copy stays immutable), and the four solve vectors after them.
        template <class T> struct KeptDirect
        {
            dense::ConstraintDirect<T> direct;
            T* b1;
            T* b2;
            T* x;
            T* y;
        };

        template <class T>
        __device__ KeptDirect<T> load_kept_direct(const ModelView<T>& model,
            const BatchWorkspaceView<T>& workspace, const ConstraintArguments<T>& arguments,
            int env, int kept_robot)
        {
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            T* own = workspace.constraint_dense
                + static_cast<std::size_t>(env) * workspace.constraint_dense_size;
            auto scratch = dense::constraint_dense_layout(
                own, model, workspace.contact_set, arguments.settings);
            dense::copy_direct_factors_soa<false>(
                scratch, arguments.direct_layout, arguments.kept, kept_robot);
            T* b1 = own + dense::constraint_dense_size<T>(nv, m, workspace.contact_set.count);
            T* b2 = b1 + nv;
            T* x = b2 + m;
            T* y = x + nv;
            return { dense::ConstraintDirect<T> { scratch, nv, m }, b1, b2, x, y };
        }

        template <class T, bool HasMimic, ConstraintOperation Kind>
        __global__ void direct_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, ConstraintArguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
            const std::size_t N = static_cast<std::size_t>(nv), K = static_cast<std::size_t>(m);
            const auto& settings = arguments.settings;
            const auto root = root_acceleration(model, env);
            constexpr bool impulse = Kind == constraint_impulses || Kind == constraint_impulses_jvp
                || Kind == constraint_impulses_vjp || Kind == constraint_impulses_vjp_solution
                || Kind == constraint_impulses_direct_keep
                || Kind == constraint_impulses_direct_vjp_kept;
            constexpr bool is_solution_vjp = Kind == constraint_dynamics_vjp_solution
                || Kind == constraint_impulses_vjp_solution;
            constexpr bool is_direct_keep = Kind == constraint_dynamics_direct_keep
                || Kind == constraint_impulses_direct_keep;
            constexpr bool is_direct_vjp_kept = Kind == constraint_dynamics_direct_vjp_kept
                || Kind == constraint_impulses_direct_vjp_kept;
            constexpr bool is_vjp = Kind == constraint_dynamics_vjp
                || Kind == constraint_impulses_vjp || is_solution_vjp || is_direct_vjp_kept;

            if constexpr (is_direct_vjp_kept) {
                // Kept dense factors: load directly into per-robot scratch (kept stays immutable),
                // run the cotangent solve, then build the kinematics context for the pullback.
                auto kept = load_kept_direct(model, workspace, arguments, env, env);
                auto& direct = kept.direct;
                T* b1 = kept.b1;
                T* b2 = kept.b2;
                T* x = kept.x;
                T* y = kept.y;
                constraint_gather(arguments.a_bar, N, B, env, b1);
                T* eta = direct.dense.R2v;
                bool has_eta = false;
                if (arguments.lambda_bar != nullptr) {
                    if (dense::direct_singular(direct)) {
                        constraint_gather(arguments.lambda_bar, K, B, env, b2);
                        has_eta = dense::direct_split_cotangent(direct, b2, b2, eta);
                        dense::negate_values(b2, m);
                    } else {
                        constraint_gather(arguments.lambda_bar, K, B, env, b2, T(-1));
                    }
                } else {
                    for (std::size_t c = 0; c < K; ++c) {
                        b2[c] = T(0);
                    }
                }
                dense::direct_solve(direct, arguments.a_bar != nullptr ? b1 : nullptr, b2, x, y);
                dense::negate_values(y, m);
                T* w2 = constraint_values_of(workspace, m, 1);
                constraint_scatter(w2, K, B, env, y, false);
                if constexpr (impulse) {
                    constraint_scatter(constraint_vector_of(workspace, nv, 5), N, B, env, x, false);
                } else {
                    constraint_scatter(arguments.tau_bar, N, B, env, x, false);
                }
                auto context = make_constraint_context<T, HasMimic>(model, workspace, q, env, v,
                    impulse ? nullptr : arguments.tau, impulse ? nullptr : arguments.a,
                    impulse ? nullptr : arguments.references, impulse ? nullptr : &arguments);
                core::contact_world_transforms(context);
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(arguments.q_bar, i) = T(0);
                    context.coordinate(arguments.v_bar, i) = T(0);
                }
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                if (!arguments.param_cotangents.empty()) {
                    context.param_cotangents = &arguments.param_cotangents;
                }
                if constexpr (!impulse) {
                    context.a_bar_output = constraint_vector_of(workspace, nv, 1);
                    core::constrained_aba_pullback(context, root, settings, arguments.a,
                        arguments.lambda, constraint_vector_of(workspace, nv, 0), w2,
                        constraint_values_of(workspace, m, 0), arguments.tau_bar);
                } else {
                    context.parameter_gravity_active = false;
                    context.parameter_passive_active = false;
                    // arguments.a holds the forward's jump (from direct_layout.a(kept)).
                    T* jump = arguments.a;
                    T* w1 = constraint_vector_of(workspace, nv, 5);
                    T* w = constraint_vector_of(workspace, nv, 2);
                    T* zero = constraint_vector_of(workspace, nv, 3);
                    T* through = constraint_vector_of(workspace, nv, 4);
                    const T scale = T(1) + arguments.restitution;
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(w, i) = context.coordinate(jump, i)
                            + scale * context.coordinate(const_cast<T*>(v), i);
                        context.coordinate(zero, i) = T(0);
                        context.coordinate(through, i) = T(0);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.a_bar_output = through;
                    core::impulse_dynamics_pullback(context, jump, arguments.lambda, w, w1,
                        constraint_vector_of(workspace, nv, 0),
                        constraint_vector_of(workspace, nv, 1), w2,
                        constraint_values_of(workspace, m, 0));
                    for (int i = 0; i < nv; ++i) {
                        const T base_bar = arguments.a_bar != nullptr
                            ? context.coordinate(const_cast<T*>(arguments.a_bar), i)
                            : T(0);
                        context.coordinate(arguments.v_bar, i)
                            = base_bar + scale * context.coordinate(through, i);
                    }
                }
                if (has_eta) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* eta_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    constraint_scatter(eta_vals, K, B, env, eta, false);
                    core::add_redundant_multiplier_vjp(context, u_vec, arguments.lambda, eta_vals);
                }
                return;
            }

            if constexpr (Kind == constraint_dynamics_direct_jvp_kept) {
                // One tangent per row on the kept dense factors of robot row / kept_group (a
                // tangent batch), with the row's own kinematics; a and lambda are the rows'.
                auto kept = load_kept_direct(model, workspace, arguments, env,
                    arguments.kept_group == 1 ? env : env / arguments.kept_group);
                auto& direct = kept.direct;
                T* b1 = kept.b1;
                T* b2 = kept.b2;
                T* x = kept.x;
                T* y = kept.y;
                auto context = make_constraint_context<T, HasMimic>(model, workspace, q, env, v,
                    arguments.tau, arguments.a, arguments.references, &arguments);
                core::forward_velocities(context);
                context.dq_input = arguments.dq;
                context.dv_input = arguments.dv;
                if (!arguments.param_tangents.empty()) {
                    context.param_tangents = &arguments.param_tangents;
                }
                T* rhs = constraint_vector_of(workspace, nv, 1);
                core::constrained_aba_tangent_rhs(context, root, settings, arguments.a,
                    arguments.lambda, arguments.dtau, constraint_vector_of(workspace, nv, 0), rhs,
                    constraint_values_of(workspace, m, 0), constraint_values_of(workspace, m, 1));
                constraint_gather(rhs, N, B, env, b1);
                constraint_gather(constraint_values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                if (dense::direct_singular(direct)) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* t_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    core::redundant_multiplier_local_tangent(
                        context, u_vec, arguments.lambda, t_vals);
                    constraint_gather(t_vals, K, B, env, b2);
                    dense::direct_combine_range_and_nullspace(direct, y, b2, 1);
                }
                constraint_scatter(arguments.da, N, B, env, x, false);
                constraint_scatter(arguments.dlambda, K, B, env, y, false);
                return;
            }

            if constexpr (Kind == constraint_impulses_direct_jvp_kept) {
                auto kept = load_kept_direct(model, workspace, arguments, env,
                    arguments.kept_group == 1 ? env : env / arguments.kept_group);
                auto& direct = kept.direct;
                T* b1 = kept.b1;
                T* b2 = kept.b2;
                T* x = kept.x;
                T* y = kept.y;
                auto context = make_constraint_context<T, HasMimic>(
                    model, workspace, q, env, v, nullptr, nullptr, nullptr);
                core::forward_velocities(context);
                T* jump = arguments.a;
                T* w = constraint_vector_of(workspace, nv, 2);
                T* zero = constraint_vector_of(workspace, nv, 3);
                T* dw = constraint_vector_of(workspace, nv, 4);
                const T scale = T(1) + arguments.restitution;
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(w, i) = context.coordinate(jump, i)
                        + scale * context.coordinate(const_cast<T*>(v), i);
                    context.coordinate(zero, i) = T(0);
                    context.coordinate(dw, i) = arguments.dv != nullptr
                        ? scale * context.coordinate(const_cast<T*>(arguments.dv), i)
                        : T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = arguments.dq;
                if (!arguments.param_tangents.empty()) {
                    context.param_tangents = &arguments.param_tangents;
                }
                context.parameter_gravity_active = false;
                context.parameter_passive_active = false;
                T* rhs = constraint_vector_of(workspace, nv, 1);
                core::impulse_dynamics_tangent_rhs(context, jump, arguments.lambda, w, dw,
                    constraint_vector_of(workspace, nv, 0), rhs,
                    constraint_values_of(workspace, m, 0), constraint_values_of(workspace, m, 1));
                constraint_gather(rhs, N, B, env, b1);
                constraint_gather(constraint_values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                if (dense::direct_singular(direct)) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* t_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    core::redundant_multiplier_local_tangent(
                        context, u_vec, arguments.lambda, t_vals);
                    constraint_gather(t_vals, K, B, env, b2);
                    dense::direct_combine_range_and_nullspace(direct, y, b2, 1);
                }
                if (arguments.dv != nullptr) {
                    for (int i = 0; i < nv; ++i) {
                        x[i] += context.coordinate(const_cast<T*>(arguments.dv), i);
                    }
                }
                constraint_scatter(arguments.da, N, B, env, x, false);
                constraint_scatter(arguments.dlambda, K, B, env, y, false);
                return;
            }

            auto context = make_constraint_context<T, HasMimic>(model, workspace, q, env, v,
                impulse ? nullptr : arguments.tau, impulse ? nullptr : arguments.a,
                impulse ? nullptr : arguments.references, impulse ? nullptr : &arguments);
            T* free = constraint_values_of(workspace, m, 2);
            if constexpr (is_solution_vjp) {
                core::contact_world_transforms(context);
            } else {
                core::forward_velocities(context);
                if constexpr (impulse) {
                    core::impulse_free_residual(context, arguments.restitution, free);
                } else {
                    core::constraint_free_dynamics(context, root, settings, free);
                }
            }
            constraint_frame_pass(context, arguments, env, nv, m);
            T* vectors = nullptr;
            auto direct
                = constraint_robot_direct(model, workspace, arguments, env, nv, m, false, vectors);
            T* b1 = vectors;
            T* b2 = b1 + N;
            T* x = b2 + K;
            T* y = x + N;
            if constexpr (!is_solution_vjp) {
                // The solution: x = the change of a (or the jump of v), y = the forces.
                constraint_gather(free, K, B, env, b2, T(-1));
                const int iterations
                    = dense::direct_solve(direct, static_cast<const T*>(nullptr), b2, x, y);
                dense::negate_values(b2, m);
                record_constraint_status(workspace, env, iterations, [&] {
                    const T residual = dense::direct_residual(direct, x, b2);
                    return residual * residual;
                }());
                if constexpr (impulse) {
                    constraint_scatter(arguments.a, N, B, env, x, false);
                } else {
                    constraint_scatter(arguments.a, N, B, env, x, true);
                }
                constraint_scatter(arguments.lambda, K, B, env, y, false);
                if constexpr (is_direct_keep) {
                    dense::copy_direct_factors_soa<true>(
                        direct.dense, arguments.direct_layout, arguments.kept, env);
                    T* kept_a = arguments.direct_layout.a(arguments.kept);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t index = static_cast<std::size_t>(env) * nv + i;
                        kept_a[index] = arguments.a[index];
                    }
                }
            }
            T* jump = arguments.a;
            if constexpr (Kind == constraint_dynamics_jvp) {
                context.dq_input = arguments.dq;
                context.dv_input = arguments.dv;
                if (!arguments.param_tangents.empty()) {
                    context.param_tangents = &arguments.param_tangents;
                }
                T* rhs = constraint_vector_of(workspace, nv, 1);
                core::constrained_aba_tangent_rhs(context, root, settings, arguments.a,
                    arguments.lambda, arguments.dtau, constraint_vector_of(workspace, nv, 0), rhs,
                    constraint_values_of(workspace, m, 0), constraint_values_of(workspace, m, 1));
                constraint_gather(rhs, N, B, env, b1);
                constraint_gather(constraint_values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                if (dense::direct_singular(direct)) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* t_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    core::redundant_multiplier_local_tangent(
                        context, u_vec, arguments.lambda, t_vals);
                    constraint_gather(t_vals, K, B, env, b2);
                    dense::direct_combine_range_and_nullspace(direct, y, b2, 1);
                }
                constraint_scatter(arguments.da, N, B, env, x, false);
                constraint_scatter(arguments.dlambda, K, B, env, y, false);
            } else if constexpr (is_vjp) {
                // K (w1, y) = (b1, -lambda_bar), w2 = -y, lambda_bar split when redundant.
                constraint_gather(arguments.a_bar, N, B, env, b1);
                T* eta = direct.dense.R2v;
                bool has_eta = false;
                if (arguments.lambda_bar != nullptr) {
                    if (dense::direct_singular(direct)) {
                        constraint_gather(arguments.lambda_bar, K, B, env, b2);
                        has_eta = dense::direct_split_cotangent(direct, b2, b2, eta);
                        dense::negate_values(b2, m);
                    } else {
                        constraint_gather(arguments.lambda_bar, K, B, env, b2, T(-1));
                    }
                } else {
                    for (std::size_t c = 0; c < K; ++c) {
                        b2[c] = T(0);
                    }
                }
                dense::direct_solve(direct, arguments.a_bar != nullptr ? b1 : nullptr, b2, x, y);
                dense::negate_values(y, m);
                T* w2 = constraint_values_of(workspace, m, 1);
                constraint_scatter(w2, K, B, env, y, false);
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(arguments.q_bar, i) = T(0);
                    context.coordinate(arguments.v_bar, i) = T(0);
                }
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                if (!arguments.param_cotangents.empty()) {
                    context.param_cotangents = &arguments.param_cotangents;
                }
                if constexpr (!impulse) {
                    constraint_scatter(arguments.tau_bar, N, B, env, x, false);
                    context.a_bar_output = constraint_vector_of(workspace, nv, 1);
                    core::constrained_aba_pullback(context, root, settings, arguments.a,
                        arguments.lambda, constraint_vector_of(workspace, nv, 0), w2,
                        constraint_values_of(workspace, m, 0), arguments.tau_bar);
                } else {
                    context.parameter_gravity_active = false;
                    context.parameter_passive_active = false;
                    if constexpr (is_solution_vjp) {
                        // arguments.a is v_plus (read-only): derive jump = v_plus - v in scratch.
                        jump = workspace.constraint_step;
                        for (int i = 0; i < nv; ++i) {
                            context.coordinate(jump, i) = context.coordinate(arguments.a, i)
                                - context.coordinate(const_cast<T*>(v), i);
                        }
                    }
                    T* w1 = constraint_vector_of(workspace, nv, 5);
                    constraint_scatter(w1, N, B, env, x, false);
                    T* w = constraint_vector_of(workspace, nv, 2);
                    T* zero = constraint_vector_of(workspace, nv, 3);
                    T* through = constraint_vector_of(workspace, nv, 4);
                    const T scale = T(1) + arguments.restitution;
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(w, i) = context.coordinate(jump, i)
                            + scale * context.coordinate(const_cast<T*>(v), i);
                        context.coordinate(zero, i) = T(0);
                        context.coordinate(through, i) = T(0);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.a_bar_output = through;
                    core::impulse_dynamics_pullback(context, jump, arguments.lambda, w, w1,
                        constraint_vector_of(workspace, nv, 0),
                        constraint_vector_of(workspace, nv, 1), w2,
                        constraint_values_of(workspace, m, 0));
                    for (int i = 0; i < nv; ++i) {
                        const T base_bar = arguments.a_bar != nullptr
                            ? context.coordinate(const_cast<T*>(arguments.a_bar), i)
                            : T(0);
                        context.coordinate(arguments.v_bar, i)
                            = base_bar + scale * context.coordinate(through, i);
                    }
                }
                if (has_eta) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* eta_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    constraint_scatter(eta_vals, K, B, env, eta, false);
                    core::add_redundant_multiplier_vjp(context, u_vec, arguments.lambda, eta_vals);
                }
            } else if constexpr (Kind == constraint_impulses_jvp) {
                T* w = constraint_vector_of(workspace, nv, 2);
                T* dw = constraint_vector_of(workspace, nv, 3);
                T* zero = constraint_vector_of(workspace, nv, 4);
                const T scale = T(1) + arguments.restitution;
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(w, i) = context.coordinate(jump, i)
                        + scale * context.coordinate(const_cast<T*>(v), i);
                    context.coordinate(dw, i) = arguments.dv != nullptr
                        ? scale * context.coordinate(const_cast<T*>(arguments.dv), i)
                        : T(0);
                    context.coordinate(zero, i) = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = arguments.dq;
                if (!arguments.param_tangents.empty()) {
                    context.param_tangents = &arguments.param_tangents;
                }
                context.parameter_gravity_active = false;
                context.parameter_passive_active = false;
                T* rhs = constraint_vector_of(workspace, nv, 1);
                core::impulse_dynamics_tangent_rhs(context, jump, arguments.lambda, w, dw,
                    constraint_vector_of(workspace, nv, 0), rhs,
                    constraint_values_of(workspace, m, 0), constraint_values_of(workspace, m, 1));
                constraint_gather(rhs, N, B, env, b1);
                constraint_gather(constraint_values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                if (dense::direct_singular(direct)) {
                    constraint_gather(arguments.lambda, K, B, env, b2);
                    dense::direct_multiplier_lift(direct, b2, b1);
                    T* u_vec = constraint_vector_of(workspace, nv, 0);
                    T* t_vals = constraint_values_of(workspace, m, 0);
                    constraint_scatter(u_vec, N, B, env, b1, false);
                    core::redundant_multiplier_local_tangent(
                        context, u_vec, arguments.lambda, t_vals);
                    constraint_gather(t_vals, K, B, env, b2);
                    dense::direct_combine_range_and_nullspace(direct, y, b2, 1);
                }
                if (arguments.dv != nullptr) {
                    for (std::size_t i = 0; i < N; ++i) {
                        x[i] += arguments.dv[static_cast<std::size_t>(env) * N + i];
                    }
                }
                constraint_scatter(arguments.da, N, B, env, x, false);
                constraint_scatter(arguments.dlambda, K, B, env, y, false);
            }
            if constexpr (impulse && !is_solution_vjp) {
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(jump, i) += context.coordinate(const_cast<T*>(v), i);
                }
            }
        }

    } // namespace

    template <ConstraintOperation Kind, class T>
    void launch_constrained_direct(const DeviceModel<T>&, Batch<T>& batch, const T* v,
        const ConstraintArguments<T>& arguments, cudaStream_t stream, const char* name)
    {
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? direct_kernel<T, true, Kind> : direct_kernel<T, false, Kind>;
        launch_kernel(batch, kernel,
            ConstraintAccess<T>::threads(batch, direct_constraint_slot(Kind)), stream, name,
            batch.model_view(), batch.workspace_view(), batch.q_data(), v, arguments);
    }

} // namespace articulus::cuda::detail

#define ARTICULUS_INSTANTIATE_CONSTRAINED_DIRECT(Kind)                                             \
    namespace articulus::cuda::detail                                                              \
    {                                                                                              \
        template void launch_constrained_direct<Kind, float>(const DeviceModel<float>&,            \
            Batch<float>&, const float*, const ConstraintArguments<float>&, cudaStream_t,          \
            const char*);                                                                          \
        template void launch_constrained_direct<Kind, double>(const DeviceModel<double>&,          \
            Batch<double>&, const double*, const ConstraintArguments<double>&, cudaStream_t,       \
            const char*);                                                                          \
    }
