#pragma once

#include "constrained_common.hpp"

namespace articulus::cuda::detail
{

    namespace
    {

        namespace core = articulus::detail::algorithm_core;

        // The recursive solver: the dynamics or the impulses, and their tangents or cotangents.
        template <class T, bool HasMimic, ConstraintOperation Kind>
        __global__ void recursive_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, ConstraintArguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size
                || (arguments.only_if != nullptr && *arguments.only_if == 0)) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            const auto& settings = arguments.settings;
            if (arguments.project
                && workspace.constraint_cotangent_residual[env]
                    <= settings.tolerance * settings.tolerance) {
                return;
            }
            const auto root = constraint_root_of(model, env);
            if constexpr (Kind == constraint_dynamics || Kind == constraint_dynamics_jvp
                || Kind == constraint_dynamics_vjp || Kind == constraint_dynamics_keep
                || Kind == constraint_dynamics_vjp_kept || Kind == constraint_dynamics_jvp_kept) {
                auto context = make_constraint_context<T, HasMimic>(model, workspace, q, env, v,
                    arguments.tau, arguments.a, arguments.references, &arguments);
                core::forward_velocities(context);
                T* guess_vals = constraint_values_of(workspace, m, 3);
                T* delta_vals = constraint_values_of(workspace, m, 4);
                const bool use_warm_delta = settings.warm_start
                    && (Kind == constraint_dynamics_jvp || Kind == constraint_dynamics_vjp);
                if constexpr (Kind == constraint_dynamics_vjp_kept
                    || Kind == constraint_dynamics_jvp_kept) {
                    // The forward's factors and mu (and its a, in arguments.a) instead of
                    // solving the dynamics again.
                    core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, arguments.layout, arguments.kept,
                        arguments.kept_group == 1 ? env : env / arguments.kept_group);
                } else {
                    if (use_warm_delta) {
                        if (!arguments.project) {
                            for (int c = 0; c < m; ++c) {
                                context.contact_value(guess_vals, c)
                                    = context.contact_value(arguments.lambda, c);
                            }
                        } else {
                            for (int c = 0; c < m; ++c) {
                                context.contact_value(arguments.lambda, c)
                                    = context.contact_value(guess_vals, c);
                            }
                        }
                    }
                    const auto status = core::constrained_aba(
                        context, root, settings, arguments.a, arguments.lambda);
                    record_constraint_status(
                        workspace, env, status.iterations, status.residual_squared);
                    poison_failed_constraint(context, status, nv, arguments.a, arguments.lambda);
                    if (use_warm_delta) {
                        for (int c = 0; c < m; ++c) {
                            context.contact_value(delta_vals, c)
                                = context.contact_value(arguments.lambda, c)
                                - context.contact_value(guess_vals, c);
                        }
                    }
                }
                if constexpr (Kind == constraint_dynamics_keep) {
                    copy_constrained_factors<true>(context, arguments.layout, arguments.kept, env);
                    T* kept_a = arguments.layout.a(arguments.kept);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t index = static_cast<std::size_t>(env) * nv + i;
                        kept_a[index] = arguments.a[index];
                    }
                } else if constexpr (Kind == constraint_dynamics_jvp
                    || Kind == constraint_dynamics_jvp_kept) {
                    context.dq_input = arguments.dq;
                    context.dv_input = arguments.dv;
                    if (!arguments.param_tangents.empty()) {
                        context.param_tangents = &arguments.param_tangents;
                    }
                    core::constrained_aba_tangent(context, root, settings, arguments.a,
                        arguments.lambda, arguments.dtau, constraint_vector_of(workspace, nv, 0),
                        constraint_vector_of(workspace, nv, 1),
                        constraint_values_of(workspace, m, 0),
                        constraint_values_of(workspace, m, 1), arguments.da, arguments.dlambda,
                        use_warm_delta ? delta_vals : nullptr);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                    if constexpr (Kind == constraint_dynamics_jvp_kept) {
                        bool failed = false;
                        for (int i = 0; i < nv; ++i) {
                            const T val = context.coordinate(arguments.a, i);
                            failed = failed || !(val == val);
                        }
                        if (failed) {
                            const T nan = std::numeric_limits<T>::quiet_NaN();
                            for (int i = 0; i < nv; ++i) {
                                context.coordinate(arguments.da, i) = nan;
                            }
                            for (int i = 0; i < m; ++i) {
                                context.contact_value(arguments.dlambda, i) = nan;
                            }
                        }
                    }
#endif
                } else if constexpr (Kind == constraint_dynamics_vjp
                    || Kind == constraint_dynamics_vjp_kept) {
                    const T* cotangent = arguments.lambda_bar;
                    T* u_local = nullptr;
                    T* eta_local = nullptr;
                    bool has_eta = false;
                    const T* delta_for_redundant = use_warm_delta ? delta_vals : arguments.lambda;
                    if (arguments.project && cotangent != nullptr) {
                        core::contact_world_transforms(context);
                        constraint_frame_pass(context, arguments, env, nv, m);
                        has_eta = constraint_projected_cotangent(model, workspace, arguments, env,
                            nv, m, cotangent, delta_for_redundant,
                            constraint_values_of(workspace, m, 2), u_local, eta_local);
                        cotangent = constraint_values_of(workspace, m, 2);
                    }
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.q_bar, i) = T(0);
                        context.coordinate(arguments.v_bar, i) = T(0);
                    }
                    context.q_bar_output = arguments.q_bar;
                    context.v_bar_output = arguments.v_bar;
                    context.a_bar_output = constraint_vector_of(workspace, nv, 1);
                    if (!arguments.param_cotangents.empty()) {
                        context.param_cotangents = &arguments.param_cotangents;
                        context.fill_parameter_cotangents_for_env(T(0));
                    }
                    core::ConstraintStatus<T> cotangent_status { };
                    T tol_scale = T(0);
                    if (!arguments.project && cotangent != nullptr) {
                        tol_scale = core::cotangent_redundant_tolerance_scale(context, cotangent);
                        if (tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * tol_scale;
                            cotangent_status = core::constrained_aba_cotangent(context, root,
                                core::stop_at_stall(attempt), arguments.a, arguments.lambda,
                                arguments.a_bar, cotangent, constraint_vector_of(workspace, nv, 0),
                                constraint_values_of(workspace, m, 0),
                                constraint_values_of(workspace, m, 1), arguments.tau_bar);
                        } else {
                            cotangent_status = core::constrained_aba_cotangent(context, root,
                                settings, arguments.a, arguments.lambda, arguments.a_bar, cotangent,
                                constraint_vector_of(workspace, nv, 0),
                                constraint_values_of(workspace, m, 0),
                                constraint_values_of(workspace, m, 1), arguments.tau_bar);
                        }
                    } else {
                        cotangent_status = core::constrained_aba_cotangent(context, root, settings,
                            arguments.a, arguments.lambda, arguments.a_bar, cotangent,
                            constraint_vector_of(workspace, nv, 0),
                            constraint_values_of(workspace, m, 0),
                            constraint_values_of(workspace, m, 1), arguments.tau_bar);
                    }
                    if (has_eta) {
                        const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
                        T* u_vec = constraint_vector_of(workspace, nv, 0);
                        T* eta_vals = constraint_values_of(workspace, m, 0);
                        constraint_scatter(
                            u_vec, static_cast<std::size_t>(nv), B, env, u_local, false);
                        constraint_scatter(
                            eta_vals, static_cast<std::size_t>(m), B, env, eta_local, false);
                        core::add_redundant_multiplier_vjp(
                            context, u_vec, delta_for_redundant, eta_vals);
                    }
                    if (!arguments.project) {
                        constraint_flag_unconverged(arguments, cotangent,
                            cotangent_status.residual_squared, tol_scale, context);
                    }
                }
            } else {
                // arguments.a holds the velocity change until the end (the kept VJP: the
                // forward's, in the kept array).
                auto context = make_constraint_context<T, HasMimic>(
                    model, workspace, q, env, v, nullptr, nullptr, nullptr);
                core::forward_velocities(context);
                T* jump = arguments.a;
                T* guess_vals = constraint_values_of(workspace, m, 3);
                T* delta_vals = constraint_values_of(workspace, m, 4);
                const bool use_warm_delta = settings.warm_start
                    && (Kind == constraint_impulses_jvp || Kind == constraint_impulses_vjp);
                if constexpr (Kind == constraint_impulses_vjp_kept
                    || Kind == constraint_impulses_jvp_kept) {
                    core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, arguments.layout, arguments.kept,
                        arguments.kept_group == 1 ? env : env / arguments.kept_group);
                } else {
                    if (use_warm_delta) {
                        if (!arguments.project) {
                            for (int c = 0; c < m; ++c) {
                                context.contact_value(guess_vals, c)
                                    = context.contact_value(arguments.lambda, c);
                            }
                        } else {
                            for (int c = 0; c < m; ++c) {
                                context.contact_value(arguments.lambda, c)
                                    = context.contact_value(guess_vals, c);
                            }
                        }
                    }
                    const auto status = core::impulse_dynamics(
                        context, settings, arguments.restitution, jump, arguments.lambda);
                    record_constraint_status(
                        workspace, env, status.iterations, status.residual_squared);
                    poison_failed_constraint(context, status, nv, jump, arguments.lambda);
                    if (use_warm_delta) {
                        for (int c = 0; c < m; ++c) {
                            context.contact_value(delta_vals, c)
                                = context.contact_value(arguments.lambda, c)
                                - context.contact_value(guess_vals, c);
                        }
                    }
                }
                if constexpr (Kind == constraint_impulses_keep) {
                    copy_constrained_factors<true>(context, arguments.layout, arguments.kept, env);
                    T* kept_jump = arguments.layout.a(arguments.kept);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t index = static_cast<std::size_t>(env) * nv + i;
                        kept_jump[index] = jump[index];
                    }
                }
                T* w = constraint_vector_of(workspace, nv, 2);
                T* zero = constraint_vector_of(workspace, nv, 3);
                const T scale = T(1) + arguments.restitution;
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(w, i) = context.coordinate(jump, i)
                        + scale * context.coordinate(const_cast<T*>(v), i);
                    context.coordinate(zero, i) = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                if constexpr (Kind == constraint_impulses_jvp
                    || Kind == constraint_impulses_jvp_kept) {
                    T* dw = constraint_vector_of(workspace, nv, 4);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(dw, i) = arguments.dv != nullptr
                            ? scale * context.coordinate(const_cast<T*>(arguments.dv), i)
                            : T(0);
                    }
                    context.dq_input = arguments.dq;
                    if (!arguments.param_tangents.empty()) {
                        context.param_tangents = &arguments.param_tangents;
                    }
                    context.parameter_gravity_active = false;
                    context.parameter_passive_active = false;
                    core::impulse_dynamics_tangent(context, settings, jump, arguments.lambda, w, dw,
                        constraint_vector_of(workspace, nv, 0),
                        constraint_vector_of(workspace, nv, 1),
                        constraint_values_of(workspace, m, 0),
                        constraint_values_of(workspace, m, 1), arguments.da, arguments.dlambda,
                        use_warm_delta ? delta_vals : nullptr);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.da, i) += arguments.dv != nullptr
                            ? context.coordinate(const_cast<T*>(arguments.dv), i)
                            : T(0);
                    }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                    if constexpr (Kind == constraint_impulses_jvp_kept) {
                        bool failed = false;
                        for (int i = 0; i < nv; ++i) {
                            const T val = context.coordinate(jump, i);
                            failed = failed || !(val == val);
                        }
                        if (failed) {
                            const T nan = std::numeric_limits<T>::quiet_NaN();
                            for (int i = 0; i < nv; ++i) {
                                context.coordinate(arguments.da, i) = nan;
                            }
                            for (int i = 0; i < m; ++i) {
                                context.contact_value(arguments.dlambda, i) = nan;
                            }
                        }
                    }
#endif
                } else if constexpr (Kind == constraint_impulses_vjp
                    || Kind == constraint_impulses_vjp_kept) {
                    const T* cotangent = arguments.lambda_bar;
                    T* u_local = nullptr;
                    T* eta_local = nullptr;
                    bool has_eta = false;
                    const T* delta_for_redundant = use_warm_delta ? delta_vals : arguments.lambda;
                    if (arguments.project && cotangent != nullptr) {
                        core::contact_world_transforms(context);
                        constraint_frame_pass(context, arguments, env, nv, m);
                        has_eta = constraint_projected_cotangent(model, workspace, arguments, env,
                            nv, m, cotangent, delta_for_redundant,
                            constraint_values_of(workspace, m, 2), u_local, eta_local);
                        cotangent = constraint_values_of(workspace, m, 2);
                    }
                    T* through = constraint_vector_of(workspace, nv, 4);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(through, i) = T(0);
                        context.coordinate(arguments.q_bar, i) = T(0);
                    }
                    context.q_bar_output = arguments.q_bar;
                    context.v_bar_output = arguments.v_bar;
                    context.a_bar_output = through;
                    if (!arguments.param_cotangents.empty()) {
                        context.param_cotangents = &arguments.param_cotangents;
                        context.fill_parameter_cotangents_for_env(T(0));
                    }
                    context.parameter_gravity_active = false;
                    context.parameter_passive_active = false;
                    core::ConstraintStatus<T> cotangent_status { };
                    T tol_scale = T(0);
                    if (!arguments.project && cotangent != nullptr) {
                        tol_scale = core::cotangent_redundant_tolerance_scale(context, cotangent);
                        if (tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * tol_scale;
                            cotangent_status = core::impulse_dynamics_cotangent(context,
                                core::stop_at_stall(attempt), jump, arguments.lambda, w,
                                arguments.a_bar, cotangent, constraint_vector_of(workspace, nv, 5),
                                constraint_vector_of(workspace, nv, 0),
                                constraint_vector_of(workspace, nv, 1),
                                constraint_values_of(workspace, m, 0),
                                constraint_values_of(workspace, m, 1));
                        } else {
                            cotangent_status = core::impulse_dynamics_cotangent(context, settings,
                                jump, arguments.lambda, w, arguments.a_bar, cotangent,
                                constraint_vector_of(workspace, nv, 5),
                                constraint_vector_of(workspace, nv, 0),
                                constraint_vector_of(workspace, nv, 1),
                                constraint_values_of(workspace, m, 0),
                                constraint_values_of(workspace, m, 1));
                        }
                    } else {
                        cotangent_status = core::impulse_dynamics_cotangent(context, settings, jump,
                            arguments.lambda, w, arguments.a_bar, cotangent,
                            constraint_vector_of(workspace, nv, 5),
                            constraint_vector_of(workspace, nv, 0),
                            constraint_vector_of(workspace, nv, 1),
                            constraint_values_of(workspace, m, 0),
                            constraint_values_of(workspace, m, 1));
                    }
                    if (has_eta) {
                        const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
                        T* u_vec = constraint_vector_of(workspace, nv, 0);
                        T* eta_vals = constraint_values_of(workspace, m, 0);
                        constraint_scatter(
                            u_vec, static_cast<std::size_t>(nv), B, env, u_local, false);
                        constraint_scatter(
                            eta_vals, static_cast<std::size_t>(m), B, env, eta_local, false);
                        core::add_redundant_multiplier_vjp(
                            context, u_vec, delta_for_redundant, eta_vals);
                    }
                    if (!arguments.project) {
                        constraint_flag_unconverged(arguments, cotangent,
                            cotangent_status.residual_squared, tol_scale, context);
                    }
                    for (int i = 0; i < nv; ++i) {
                        const T base_bar = arguments.a_bar != nullptr
                            ? context.coordinate(const_cast<T*>(arguments.a_bar), i)
                            : T(0);
                        context.coordinate(arguments.v_bar, i)
                            = base_bar + scale * context.coordinate(through, i);
                    }
                }
                if constexpr (Kind != constraint_impulses_vjp_kept
                    && Kind != constraint_impulses_jvp_kept) {
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(jump, i) += context.coordinate(const_cast<T*>(v), i);
                    }
                }
            }
        }

    } // namespace

    template <ConstraintOperation Kind, class T>
    void launch_constrained_recursive(const DeviceModel<T>&, Batch<T>& batch, const T* v,
        const ConstraintArguments<T>& arguments, cudaStream_t stream, const char* name)
    {
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel
            = mimic ? recursive_kernel<T, true, Kind> : recursive_kernel<T, false, Kind>;
        launch_kernel(batch, kernel,
            ConstraintAccess<T>::threads(batch, recursive_constraint_slot(Kind)), stream, name,
            batch.model_view(), batch.workspace_view(), batch.q_data(), v, arguments);
    }

    // The recursive VJPs: once, and again with lambda_bar projected when a robot's cotangent
    // solve did not converge (redundant contacts). The second pass is always launched and
    // reads the first's flag on the device, so the host never waits on it (and the call
    // captures in a CUDA graph).
    template <ConstraintOperation Kind, class T>
    void launch_constrained_recursive_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ConstraintArguments<T> arguments, cudaStream_t stream, const char* name)
    {
        int* unconverged = ConstraintAccess<T>::unconverged(batch);
        check(cudaMemsetAsync(unconverged, 0, sizeof(int), stream),
            "cudaMemsetAsync constraint flag");
        arguments.unconverged = unconverged;
        launch_constrained_recursive<Kind>(model, batch, batch.v_data(), arguments, stream, name);
        if (arguments.lambda_bar == nullptr) {
            return; // only a force cotangent sets the flag
        }
        crba_if(model, batch, unconverged, stream);
        attach_constraint_matrices(
            arguments, prepare_constraint_matrices(model, batch, stream, false));
        arguments.only_if = unconverged;
        arguments.project = true;
        arguments.unconverged = nullptr;
        launch_constrained_recursive<Kind>(model, batch, batch.v_data(), arguments, stream, name);
    }

} // namespace articulus::cuda::detail

#define ARTICULUS_INSTANTIATE_CONSTRAINED_RECURSIVE(Kind)                                          \
    namespace articulus::cuda::detail                                                              \
    {                                                                                              \
        template void launch_constrained_recursive<Kind, float>(const DeviceModel<float>&,         \
            Batch<float>&, const float*, const ConstraintArguments<float>&, cudaStream_t,          \
            const char*);                                                                          \
        template void launch_constrained_recursive<Kind, double>(const DeviceModel<double>&,       \
            Batch<double>&, const double*, const ConstraintArguments<double>&, cudaStream_t,       \
            const char*);                                                                          \
    }

#define ARTICULUS_INSTANTIATE_CONSTRAINED_RECURSIVE_VJP(Kind)                                      \
    namespace articulus::cuda::detail                                                              \
    {                                                                                              \
        template void launch_constrained_recursive_vjp<Kind, float>(const DeviceModel<float>&,     \
            Batch<float>&, ConstraintArguments<float>, cudaStream_t, const char*);                 \
        template void launch_constrained_recursive_vjp<Kind, double>(const DeviceModel<double>&,   \
            Batch<double>&, ConstraintArguments<double>, cudaStream_t, const char*);               \
    }
