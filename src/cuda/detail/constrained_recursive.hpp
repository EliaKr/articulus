#pragma once

#include "constrained_common.hpp"
#include "exec_policy.hpp"

namespace articulus::cuda::detail
{

    namespace
    {

        namespace core = articulus::detail::algorithm_core;

        template <class T>
        __host__ __device__ std::size_t constrained_recursive_shared_bytes_per_robot(
            int n, int nv, int multi_dof_d_factor_size)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return 2 * detail::align16(nb * sizeof(SpatialTransform<T>)) // Xup, world_transform
                + 4 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v, a, c, jvp_a
                + 2 * detail::align16(nb * sizeof(SpatialForce<T>)) // articulated_bias, jvp_f
                + detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>)) // articulated_inertia
                + detail::align16(nvs * sizeof(SpatialForce<T>)) // articulated_U
                + detail::align16(nvs * sizeof(T)) // articulated_u
                + detail::align16(nb * sizeof(T)) // articulated_D_inverse_scalar
                + detail::align16(static_cast<std::size_t>(multi_dof_d_factor_size) * sizeof(T));
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_constrained_recursive_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv,
            int multi_dof_d_factor_size)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_subspace = nullptr;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.jvp_tangent_acceleration = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.articulated_bias = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.jvp_tangent_force = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>));
            s.articulated_U = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nvs * sizeof(T));
            s.articulated_D_inverse_scalar = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nb * sizeof(T));
            if (multi_dof_d_factor_size > 0) {
                s.articulated_D_factor = reinterpret_cast<T*>(cursor);
            }
            return s;
        }

        template <class T, class Exec, ConstraintOperation Kind, bool HasMultiDof = true>
        __global__ void constrained_recursive_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v,
            ConstraintArguments<T> arguments)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size
                || (arguments.only_if != nullptr && *arguments.only_if == 0)) {
                return;
            }
            const int nv = model.nv;
            const auto& settings = arguments.settings;
            const auto root = root_acceleration(model, env);

            const std::size_t robot_bytes = constrained_recursive_shared_bytes_per_robot<T>(
                model.njoints, nv, model.multi_dof_d_factor_size);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch = carve_constrained_recursive_shared<T>(
                workspace, robot_smem, model.njoints, nv, model.multi_dof_d_factor_size);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            core::compute_transforms(kin, exec);

            constexpr bool is_dynamics
                = Kind == constraint_dynamics || Kind == constraint_dynamics_keep;
            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof> context {
                model, workspace, v, nullptr, env,
                is_dynamics ? arguments.external_forces : nullptr, nullptr,
                is_dynamics ? arguments.tau : nullptr, is_dynamics ? arguments.a : nullptr
            };
            context.scratch = shared_scratch;
            if constexpr (is_dynamics) {
                context.external_force_tangents = arguments.external_force_tangents;
            }
            attach_contacts(context);
            context.contact_forces = nullptr;
            context.contact_force_tangents = nullptr;
            context.contact_force_cotangents = nullptr;
            attach_constraints(context, is_dynamics ? arguments.references : nullptr);

            core::forward_velocities(context, exec);
            if constexpr (is_dynamics) {
                const auto status
                    = core::constrained_aba(context, root, settings, arguments.a, arguments.lambda,
                        exec);
                if (exec.is_leader()) {
                    record_constraint_status(
                        workspace, env, status.iterations, status.residual_squared);
                    poison_failed_constraint(context, status, nv, arguments.a, arguments.lambda);
                }
                exec.sync();
                if constexpr (Kind == constraint_dynamics_keep) {
                    if (exec.is_leader()) {
                        copy_constrained_factors<true>(
                            context, arguments.layout, arguments.kept, env);
                    }
                    T* kept_a = arguments.layout.a(arguments.kept);
                    const std::size_t base = static_cast<std::size_t>(env) * nv;
                    exec.par_for(nv, [&](int i) { kept_a[base + i] = arguments.a[base + i]; });
                }
            } else {
                T* jump = arguments.a;
                const auto status = core::impulse_dynamics(
                    context, settings, arguments.restitution, jump, arguments.lambda, exec);
                if (exec.is_leader()) {
                    record_constraint_status(
                        workspace, env, status.iterations, status.residual_squared);
                    poison_failed_constraint(context, status, nv, jump, arguments.lambda);
                }
                exec.sync();
                if constexpr (Kind == constraint_impulses_keep) {
                    if (exec.is_leader()) {
                        copy_constrained_factors<true>(
                            context, arguments.layout, arguments.kept, env);
                    }
                    T* kept_a = arguments.layout.a(arguments.kept);
                    const std::size_t base = static_cast<std::size_t>(env) * nv;
                    exec.par_for(nv, [&](int i) { kept_a[base + i] = jump[base + i]; });
                    exec.sync();
                }
                exec.par_for(nv, [&](int i) {
                    context.coordinate(jump, i) += context.coordinate(const_cast<T*>(v), i);
                });
            }
        }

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
            const auto root = root_acceleration(model, env);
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
        if constexpr (Kind == constraint_dynamics || Kind == constraint_dynamics_keep
            || Kind == constraint_impulses || Kind == constraint_impulses_keep) {
            if (!mimic) {
                const ModelView<T> mv = batch.model_view();
                const bool multi_dof = mv.multi_dof_d_factor_size > 0;
                const std::size_t smem_per_robot = constrained_recursive_shared_bytes_per_robot<T>(
                    mv.njoints, mv.nv, mv.multi_dof_d_factor_size);
                const int mult = std::is_same_v<T, double>
                    ? (mv.njoints <= 12 ? 4 : 8)
                    : (mv.njoints <= 12 ? 8 : (mv.njoints <= 36 ? 12 : 20));
                const LaunchRegime regime = select_regime(batch.batch_size(), mv.njoints,
                    mv.schedule_max_level_width, smem_per_robot, mult);
                if (regime == LaunchRegime::WarpPerItem) {
                    const auto kernel = multi_dof
                        ? constrained_recursive_multi_regime_kernel<T, WarpExec, Kind, true>
                        : constrained_recursive_multi_regime_kernel<T, WarpExec, Kind, false>;
                    launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream, name,
                        mv, batch.workspace_view(), batch.q_data(), v, arguments);
                    return;
                }
                if (regime == LaunchRegime::BlockPerItem) {
                    const int threads = mv.njoints > 64 ? 128 : 64;
                    const auto kernel = multi_dof
                        ? constrained_recursive_multi_regime_kernel<T, BlockExec, Kind, true>
                        : constrained_recursive_multi_regime_kernel<T, BlockExec, Kind, false>;
                    launch_block_per_item(batch.batch_size(), threads, smem_per_robot, kernel,
                        stream, name, mv, batch.workspace_view(), batch.q_data(), v, arguments);
                    return;
                }
            }
        }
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
