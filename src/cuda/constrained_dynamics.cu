#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/cuda/crba.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matrix.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>

#include <articulus/algorithm/detail/constraint_dense.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_derivatives.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_vjp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace articulus::cuda
{
    namespace detail
    {

        // Reaches the Batch's private scratch and caches.
        template <class T> struct ConstraintAccess
        {
            // The body-local wrenches uploaded to the batch, and their tangents (null without).
            static const T* external_forces(const Batch<T>& batch)
            {
                return batch.external_forces_device();
            }

            static const T* external_force_tangents(const Batch<T>& batch)
            {
                return batch.external_force_tangent_device();
            }

            static int& threads(Batch<T>& batch, int operation)
            {
                return batch.automatic_constraint_threads_[operation];
            }

            static void prepare(Batch<T>& batch, bool cotangents)
            {
                batch.ensure_constraint_storage();
                batch.ensure_jvp_scratch_storage();
                batch.ensure_world_transform_storage();
                if (cotangents) {
                    batch.ensure_vjp_scratch_storage();
                }
                if (batch.model_view().nmimic > 0) {
                    batch.ensure_mimic_cluster_storage();
                }
            }

            static void invalidate(Batch<T>& batch) { batch.invalidate_computed_state(); }

            // Set by a robot whose cotangent solve did not converge (after prepare).
            static int* unconverged(Batch<T>& batch)
            {
                return batch.constraint_iterations_.get() + batch.batch_size();
            }
        };

    } // namespace detail

    namespace
    {

        namespace core = articulus::detail::algorithm_core;
        namespace dense = articulus::detail;

        enum Operation
        {
            dynamics,
            dynamics_jvp,
            dynamics_vjp,
            impulses,
            impulses_jvp,
            impulses_vjp,
            dense_derivatives,
            delassus_matrix,
            maps_only,
            // The recursive dynamics and impulses keeping their factors, and the VJPs from them.
            dynamics_keep,
            dynamics_vjp_kept,
            impulses_keep,
            impulses_vjp_kept,
        };

        // A recursive kernel's occupancy cache: the kept-factor kinds after the direct ones.
        constexpr int recursive_slot(Operation kind)
        {
            return kind >= dynamics_keep ? 16 + (kind - dynamics_keep) : kind;
        }

        // Every array a kernel may need; the coordinate and contact ones are batch-layout.
        template <class T> struct Arguments
        {
            ConstraintSettings<T> settings { };
            T restitution { };
            T damping { };
            bool impulse { };
            const T* tau { };
            const T* dq { };
            const T* dv { };
            const T* dtau { };
            const T* a_bar { };
            const T* lambda_bar { };
            const T* references { };
            // The batch's body-local wrenches and their tangents (null without them).
            const T* external_forces { };
            const T* external_force_tangents { };
            T* a { };
            T* lambda { };
            T* da { };
            T* dlambda { };
            T* q_bar { };
            T* v_bar { };
            T* tau_bar { };
            // The direct solver: M (CRBA), J in the contacts' frames and the frames' transforms
            // (batch-layout).
            const T* M { };
            T* Jc { };
            T* frames { };
            // The dense derivatives: RNEA's at the solution, the residual's, and the outputs
            // (da_dq, da_dv, da_dtau, dlambda_dq, dlambda_dv, dlambda_dtau; any null).
            const T* Dq { };
            const T* Dv { };
            T* R2q { };
            T* R2v { };
            T* outputs[6] { };
            // The recursive VJPs: project lambda_bar, and the flag of an unconverged cotangent;
            // a launch with only_if does nothing unless *only_if is set.
            bool project { };
            int* unconverged { };
            const int* only_if { };
            // The kept factors, mu and a (algorithm/cuda/detail/constrained_factors.hpp).
            T* kept { };
            detail::AbaFactorLayout<T> layout { };
        };

        template <class T> __device__ SpatialMotion<T> root_of(const ModelView<T>& model, int env)
        {
            const Vec3<T> gravity = model.gravity_of(env);
            return SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } };
        }

        template <class T, bool HasMimic>
        __device__ detail::DynamicsContext<T, HasMimic> constraint_context(
            const ModelView<T>& model, const BatchWorkspaceView<T>& workspace, const T* q, int env,
            const T* v, const T* tau, T* a, const T* references,
            const Arguments<T>* external = nullptr)
        {
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, v, nullptr, env,
                external != nullptr ? external->external_forces : nullptr, nullptr, tau, a };
            if (external != nullptr) {
                context.external_force_tangents = external->external_force_tangents;
            }
            detail::attach_contacts(context);
            // The constrained dynamics solve for the forces: none come from the batch.
            context.contact_forces = nullptr;
            context.contact_force_tangents = nullptr;
            context.contact_force_cotangents = nullptr;
            detail::attach_constraints(context, references);
            return context;
        }

        // Coordinate vector k and contact-value array k of scratch (batch-layout).
        template <class T>
        __device__ T* vector_of(const BatchWorkspaceView<T>& workspace, int nv, int k)
        {
            return workspace.constraint_vectors
                + static_cast<std::size_t>(k) * nv * workspace.batch_size;
        }

        template <class T>
        __device__ T* values_of(const BatchWorkspaceView<T>& workspace, int m, int k)
        {
            return workspace.constraint_values
                + static_cast<std::size_t>(k) * m * workspace.batch_size;
        }

        template <class T>
        __device__ void record(
            const BatchWorkspaceView<T>& workspace, int env, int iterations, T residual_squared)
        {
            workspace.constraint_iterations[env] = iterations;
            workspace.constraint_residual[env] = math::sqrt(residual_squared);
        }

        // A robot whose factorization failed (a NaN status): NaN coordinates (a, or the velocity
        // jump) and contact forces, so it is never read as a solved one.
        template <class Context, class T>
        __device__ void poison_failed(Context& context, const core::ConstraintStatus<T>& status,
            int nv, T* coordinates, T* forces)
        {
            if (status.residual_squared == status.residual_squared) {
                return;
            }
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (int i = 0; i < nv; ++i) {
                context.coordinate(coordinates, i) = nan;
            }
            const SpatialForce<T> value { { nan, nan, nan }, { nan, nan, nan } };
            for (int contact = 0; contact < context.contact_set->count; ++contact) {
                core::store_contact_force(context, forces, contact, value);
            }
        }

        // Robot `env`'s `entries` values of a robot-major batch array (null is zero), scaled; and
        // the store back. `B` (the batch size) is unused: rows are contiguous.
        template <class T>
        __device__ void gather(const T* batch_array, std::size_t entries, std::size_t B, int env,
            T* values, T scale = T(1))
        {
            (void)B;
            const T* row = batch_array + static_cast<std::size_t>(env) * entries;
            for (std::size_t i = 0; i < entries; ++i) {
                values[i] = batch_array != nullptr ? scale * row[i] : T(0);
            }
        }

        template <class T>
        __device__ void scatter(
            T* batch_array, std::size_t entries, std::size_t B, int env, const T* values, bool add)
        {
            (void)B;
            if (batch_array == nullptr) {
                return;
            }
            T* row = batch_array + static_cast<std::size_t>(env) * entries;
            for (std::size_t i = 0; i < entries; ++i) {
                row[i] = add ? row[i] + values[i] : values[i];
            }
        }

        // The contacts' frames, which the passes store lane-wise (entry * B + env).
        template <class T>
        __device__ void gather_frames(
            const T* frames, std::size_t entries, std::size_t B, int env, T* values)
        {
            for (std::size_t i = 0; i < entries; ++i) {
                values[i] = frames[i * B + env];
            }
        }

        // This robot's frame-space dense solve, from the robot-major M and J, the lane-wise frames
        // (and the robot-major derivative matrices), factored; `vectors` gets 2 n + 2 m values of
        // scratch.
        template <class T>
        __device__ dense::ConstraintDirect<T> robot_direct(const ModelView<T>& model,
            const BatchWorkspaceView<T>& workspace, const Arguments<T>& arguments, int env, int n,
            int m, bool derivatives, T*& vectors)
        {
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
            const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
            const int count = workspace.contact_set.count;
            T* own = workspace.constraint_dense
                + static_cast<std::size_t>(env) * workspace.constraint_dense_size;
            auto scratch = dense::constraint_dense_layout(
                own, model, workspace.contact_set, arguments.settings);
            vectors = own + dense::constraint_dense_size<T>(n, m, count);
            gather(arguments.M, N * N, B, env, scratch.M);
            gather(arguments.Jc, K * N, B, env, scratch.Jc);
            gather_frames(
                arguments.frames, 12 * static_cast<std::size_t>(count), B, env, scratch.frames);
            if (derivatives) {
                gather(arguments.Dq, N * N, B, env, scratch.Dq);
                gather(arguments.Dv, N * N, B, env, scratch.Dv);
                gather(arguments.R2q, K * N, B, env, scratch.R2q);
                gather(arguments.R2v, K * N, B, env, scratch.R2v);
            }
            scratch.solve.prepare();
            return { scratch, n, m };
        }

        // This robot's J in the frames (its entries zeroed first) and its frames' transforms; the
        // world transforms are done.
        template <class T, class Context>
        __device__ void frame_pass(Context& context, const Arguments<T>& arguments, int env, int n,
            int m, bool jacobian = true)
        {
            core::store_constraint_frames(context, arguments.frames);
            if (!jacobian) {
                return;
            }
            const std::size_t entries = static_cast<std::size_t>(n) * m;
            for (std::size_t i = 0; i < entries; ++i) {
                arguments.Jc[static_cast<std::size_t>(env) * entries + i] = T(0);
            }
            core::constraint_frame_jacobian(context, arguments.Jc);
        }

        // `given` onto what can change least-norm frame forces, into contact array `out`.
        template <class T>
        __device__ void projected_cotangent(const ModelView<T>& model,
            const BatchWorkspaceView<T>& workspace, const Arguments<T>& arguments, int env, int n,
            int m, const T* given, T* out)
        {
            T* vectors = nullptr;
            auto direct = robot_direct(model, workspace, arguments, env, n, m, false, vectors);
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
            gather(given, static_cast<std::size_t>(m), B, env, vectors);
            if (dense::direct_singular(direct)) {
                dense::direct_project_cotangent(direct, vectors, vectors);
            }
            scatter(out, static_cast<std::size_t>(m), B, env, vectors, false);
        }

        template <class T, class Context>
        __device__ void flag_unconverged(
            const Arguments<T>& arguments, const T* cotangent, T residual_squared, Context& context)
        {
            context.workspace.constraint_cotangent_residual[context.environment] = residual_squared;
            const T tolerance = arguments.settings.tolerance;
            if (cotangent != nullptr && !(residual_squared <= tolerance * tolerance)
                && arguments.unconverged != nullptr) {
                atomicOr(arguments.unconverged, 1);
            }
        }

        // The factors and mu of robot `env` between the context's scratch and the kept array
        // (algorithm/cuda/detail/constrained_factors.hpp): into it (Store) or out of it. A D row's
        // columns past the joint's dimension are kept as zeros.
        template <bool Store, class T, class Context>
        __device__ void copy_constrained_factors(
            Context& context, const detail::AbaFactorLayout<T>& layout, T* kept, int env)
        {
            const auto& model = context.model;
            const auto entry = [&](std::size_t index) {
                return index * static_cast<std::size_t>(layout.batch) + env;
            };
            SpatialForce<T>* U = layout.U(kept);
            T* D = layout.D_factor(kept);
            T* D_inverse = layout.D_inverse_scalar(kept);
            for (int body = 0; body < context.body_count(); ++body) {
                const int dimension = context.joint_dimension(body);
                const auto first = static_cast<std::size_t>(model.v_index[body]);
                for (int row = 0; row < dimension; ++row) {
                    if constexpr (Store) {
                        U[entry(first + row)] = context.articulated_U(body, row);
                    } else {
                        context.set_articulated_U(body, row, U[entry(first + row)]);
                    }
                    for (int column = 0; column < 6; ++column) {
                        T& value = D[entry((first + row) * 6 + column)];
                        if constexpr (Store) {
                            value = column < dimension
                                ? context.articulated_D_factor(body, row, column)
                                : T(0);
                        } else if (column < dimension) {
                            context.set_articulated_D_factor(body, row, column, value);
                        }
                    }
                }
                T& inverse = D_inverse[entry(static_cast<std::size_t>(body))];
                if constexpr (Store) {
                    inverse = context.articulated_D_inverse_scalar(body);
                } else {
                    context.set_articulated_D_inverse_scalar(body, inverse);
                }
            }
            if constexpr (Context::has_mimic) {
                SpatialForce<T>* forces
                    = layout.mimic_forces(kept) + static_cast<std::size_t>(env) * 2 * layout.k;
                T* dstar = layout.mimic_dstar(kept) + static_cast<std::size_t>(env) * layout.k2;
                SpatialForce<T>* ub = context.mimic_ub();
                SpatialForce<T>* ustar = context.mimic_ustar();
                T* scratch_dstar = context.mimic_dstar();
                for (int i = 0; i < layout.k; ++i) {
                    if constexpr (Store) {
                        forces[i] = ub[i];
                        forces[layout.k + i] = ustar[i];
                    } else {
                        ub[i] = forces[i];
                        ustar[i] = forces[layout.k + i];
                    }
                }
                for (int i = 0; i < layout.k2; ++i) {
                    if constexpr (Store) {
                        dstar[i] = scratch_dstar[i];
                    } else {
                        scratch_dstar[i] = dstar[i];
                    }
                }
            }
            T* mu = detail::constrained_kept_mu(layout, kept);
            if constexpr (Store) {
                mu[env] = context.constraint_mu;
            } else {
                context.constraint_mu = mu[env];
            }
        }

        // The recursive solver: the dynamics or the impulses, and their tangents or cotangents.
        template <class T, bool HasMimic, Operation Kind>
        __global__ void recursive_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, Arguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size
                || (arguments.only_if != nullptr && *arguments.only_if == 0)) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            const auto& settings = arguments.settings;
            const auto root = root_of(model, env);
            if constexpr (Kind == dynamics || Kind == dynamics_jvp || Kind == dynamics_vjp
                || Kind == dynamics_keep || Kind == dynamics_vjp_kept) {
                auto context = constraint_context<T, HasMimic>(model, workspace, q, env, v,
                    arguments.tau, arguments.a, arguments.references, &arguments);
                core::forward_velocities(context);
                if constexpr (Kind == dynamics_vjp_kept) {
                    // The forward's factors and mu (and its a, in arguments.a) instead of
                    // solving the dynamics again.
                    core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, arguments.layout, arguments.kept, env);
                } else {
                    const auto status = core::constrained_aba(
                        context, root, settings, arguments.a, arguments.lambda);
                    record(workspace, env, status.iterations, status.residual_squared);
                    poison_failed(context, status, nv, arguments.a, arguments.lambda);
                }
                if constexpr (Kind == dynamics_keep) {
                    copy_constrained_factors<true>(context, arguments.layout, arguments.kept, env);
                    T* kept_a = arguments.layout.a(arguments.kept);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t index = static_cast<std::size_t>(env) * nv + i;
                        kept_a[index] = arguments.a[index];
                    }
                } else if constexpr (Kind == dynamics_jvp) {
                    context.dq_input = arguments.dq;
                    context.dv_input = arguments.dv;
                    core::constrained_aba_tangent(context, root, settings, arguments.a,
                        arguments.lambda, arguments.dtau, vector_of(workspace, nv, 0),
                        vector_of(workspace, nv, 1), values_of(workspace, m, 0),
                        values_of(workspace, m, 1), arguments.da, arguments.dlambda);
                } else if constexpr (Kind == dynamics_vjp || Kind == dynamics_vjp_kept) {
                    const T* cotangent = arguments.lambda_bar;
                    if (arguments.project && cotangent != nullptr) {
                        core::contact_world_transforms(context);
                        frame_pass(context, arguments, env, nv, m);
                        projected_cotangent(model, workspace, arguments, env, nv, m, cotangent,
                            values_of(workspace, m, 2));
                        cotangent = values_of(workspace, m, 2);
                    }
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.q_bar, i) = T(0);
                        context.coordinate(arguments.v_bar, i) = T(0);
                    }
                    context.q_bar_output = arguments.q_bar;
                    context.v_bar_output = arguments.v_bar;
                    context.a_bar_output = vector_of(workspace, nv, 1);
                    // The first attempt with a force cotangent stops at its first stall: the
                    // projected launch takes over.
                    core::ConstraintStatus<T> cotangent_status { };
                    if (!arguments.project && cotangent != nullptr) {
                        cotangent_status = core::constrained_aba_cotangent(context, root,
                            core::stop_at_stall(settings), arguments.a, arguments.lambda,
                            arguments.a_bar, cotangent, vector_of(workspace, nv, 0),
                            values_of(workspace, m, 0), values_of(workspace, m, 1),
                            arguments.tau_bar);
                    } else {
                        cotangent_status = core::constrained_aba_cotangent(context, root, settings,
                            arguments.a, arguments.lambda, arguments.a_bar, cotangent,
                            vector_of(workspace, nv, 0), values_of(workspace, m, 0),
                            values_of(workspace, m, 1), arguments.tau_bar);
                    }
                    flag_unconverged(
                        arguments, cotangent, cotangent_status.residual_squared, context);
                }
            } else {
                // arguments.a holds the velocity change until the end (the kept VJP: the
                // forward's, in the kept array).
                auto context = constraint_context<T, HasMimic>(
                    model, workspace, q, env, v, nullptr, nullptr, nullptr);
                core::forward_velocities(context);
                T* jump = arguments.a;
                if constexpr (Kind == impulses_vjp_kept) {
                    core::contact_world_transforms(context);
                    copy_constrained_factors<false>(context, arguments.layout, arguments.kept, env);
                } else {
                    const auto status = core::impulse_dynamics(
                        context, settings, arguments.restitution, jump, arguments.lambda);
                    record(workspace, env, status.iterations, status.residual_squared);
                    poison_failed(context, status, nv, jump, arguments.lambda);
                }
                if constexpr (Kind == impulses_keep) {
                    copy_constrained_factors<true>(context, arguments.layout, arguments.kept, env);
                    T* kept_jump = arguments.layout.a(arguments.kept);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t index = static_cast<std::size_t>(env) * nv + i;
                        kept_jump[index] = jump[index];
                    }
                }
                T* w = vector_of(workspace, nv, 2);
                T* zero = vector_of(workspace, nv, 3);
                const T scale = T(1) + arguments.restitution;
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(w, i) = context.coordinate(jump, i)
                        + scale * context.coordinate(const_cast<T*>(v), i);
                    context.coordinate(zero, i) = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                if constexpr (Kind == impulses_jvp) {
                    T* dw = vector_of(workspace, nv, 4);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(dw, i)
                            = scale * context.coordinate(const_cast<T*>(arguments.dv), i);
                    }
                    context.dq_input = arguments.dq;
                    core::impulse_dynamics_tangent(context, settings, jump, arguments.lambda, w, dw,
                        vector_of(workspace, nv, 0), vector_of(workspace, nv, 1),
                        values_of(workspace, m, 0), values_of(workspace, m, 1), arguments.da,
                        arguments.dlambda);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.da, i)
                            += context.coordinate(const_cast<T*>(arguments.dv), i);
                    }
                } else if constexpr (Kind == impulses_vjp || Kind == impulses_vjp_kept) {
                    const T* cotangent = arguments.lambda_bar;
                    if (arguments.project && cotangent != nullptr) {
                        core::contact_world_transforms(context);
                        frame_pass(context, arguments, env, nv, m);
                        projected_cotangent(model, workspace, arguments, env, nv, m, cotangent,
                            values_of(workspace, m, 2));
                        cotangent = values_of(workspace, m, 2);
                    }
                    T* through = vector_of(workspace, nv, 4);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(through, i) = T(0);
                        context.coordinate(arguments.q_bar, i) = T(0);
                    }
                    context.q_bar_output = arguments.q_bar;
                    context.v_bar_output = arguments.v_bar;
                    context.a_bar_output = through;
                    // As for the dynamics: the first attempt stops at its first stall.
                    core::ConstraintStatus<T> cotangent_status { };
                    if (!arguments.project && cotangent != nullptr) {
                        cotangent_status = core::impulse_dynamics_cotangent(context,
                            core::stop_at_stall(settings), jump, arguments.lambda, w,
                            arguments.a_bar, cotangent, vector_of(workspace, nv, 5),
                            vector_of(workspace, nv, 0), vector_of(workspace, nv, 1),
                            values_of(workspace, m, 0), values_of(workspace, m, 1));
                    } else {
                        cotangent_status = core::impulse_dynamics_cotangent(context, settings, jump,
                            arguments.lambda, w, arguments.a_bar, cotangent,
                            vector_of(workspace, nv, 5), vector_of(workspace, nv, 0),
                            vector_of(workspace, nv, 1), values_of(workspace, m, 0),
                            values_of(workspace, m, 1));
                    }
                    flag_unconverged(
                        arguments, cotangent, cotangent_status.residual_squared, context);
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.v_bar, i)
                            = context.coordinate(const_cast<T*>(arguments.a_bar), i)
                            + scale * context.coordinate(through, i);
                    }
                }
                if constexpr (Kind != impulses_vjp_kept) {
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(jump, i) += context.coordinate(const_cast<T*>(v), i);
                    }
                }
            }
        }

        // The direct solver: the free dynamics (or the impulses' free residual) and the maps,
        // each robot's dense solve, then its tangent or cotangent.
        template <class T, bool HasMimic, Operation Kind>
        __global__ void direct_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, Arguments<T> arguments)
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
            const auto root = root_of(model, env);
            constexpr bool impulse
                = Kind == impulses || Kind == impulses_jvp || Kind == impulses_vjp;
            auto context = constraint_context<T, HasMimic>(model, workspace, q, env, v,
                impulse ? nullptr : arguments.tau, impulse ? nullptr : arguments.a,
                impulse ? nullptr : arguments.references, impulse ? nullptr : &arguments);
            core::forward_velocities(context);
            T* free = values_of(workspace, m, 2);
            if constexpr (impulse) {
                core::impulse_free_residual(context, arguments.restitution, free);
            } else {
                core::constraint_free_dynamics(context, root, settings, free);
            }
            frame_pass(context, arguments, env, nv, m);
            T* vectors = nullptr;
            auto direct = robot_direct(model, workspace, arguments, env, nv, m, false, vectors);
            T* b1 = vectors;
            T* b2 = b1 + N;
            T* x = b2 + K;
            T* y = x + N;
            // The solution: x = the change of a (or the jump of v), y = the forces.
            gather(free, K, B, env, b2, T(-1));
            const int iterations
                = dense::direct_solve(direct, static_cast<const T*>(nullptr), b2, x, y);
            dense::negate_values(b2, m);
            record(workspace, env, iterations, [&] {
                const T residual = dense::direct_residual(direct, x, b2);
                return residual * residual;
            }());
            if constexpr (impulse) {
                scatter(arguments.a, N, B, env, x, false);
            } else {
                scatter(arguments.a, N, B, env, x, true);
            }
            scatter(arguments.lambda, K, B, env, y, false);
            T* jump = arguments.a;
            if constexpr (Kind == dynamics_jvp) {
                context.dq_input = arguments.dq;
                context.dv_input = arguments.dv;
                T* rhs = vector_of(workspace, nv, 1);
                core::constrained_aba_tangent_rhs(context, root, settings, arguments.a,
                    arguments.lambda, arguments.dtau, vector_of(workspace, nv, 0), rhs,
                    values_of(workspace, m, 0), values_of(workspace, m, 1));
                gather(rhs, N, B, env, b1);
                gather(values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                scatter(arguments.da, N, B, env, x, false);
                scatter(arguments.dlambda, K, B, env, y, false);
            } else if constexpr (Kind == dynamics_vjp || Kind == impulses_vjp) {
                // K (w1, y) = (b1, -lambda_bar), w2 = -y, lambda_bar projected when redundant.
                gather(arguments.a_bar, N, B, env, b1);
                gather(arguments.lambda_bar, K, B, env, b2, T(-1));
                if (dense::direct_singular(direct)) {
                    dense::direct_project_cotangent(direct, b2, b2);
                }
                dense::direct_solve(direct, b1, b2, x, y);
                dense::negate_values(y, m);
                T* w2 = values_of(workspace, m, 1);
                scatter(w2, K, B, env, y, false);
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(arguments.q_bar, i) = T(0);
                    context.coordinate(arguments.v_bar, i) = T(0);
                }
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                if constexpr (Kind == dynamics_vjp) {
                    scatter(arguments.tau_bar, N, B, env, x, false);
                    context.a_bar_output = vector_of(workspace, nv, 1);
                    core::constrained_aba_pullback(context, root, settings, arguments.a,
                        arguments.lambda, vector_of(workspace, nv, 0), w2,
                        values_of(workspace, m, 0), arguments.tau_bar);
                } else {
                    T* w1 = vector_of(workspace, nv, 5);
                    scatter(w1, N, B, env, x, false);
                    T* w = vector_of(workspace, nv, 2);
                    T* zero = vector_of(workspace, nv, 3);
                    T* through = vector_of(workspace, nv, 4);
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
                        vector_of(workspace, nv, 0), vector_of(workspace, nv, 1), w2,
                        values_of(workspace, m, 0));
                    for (int i = 0; i < nv; ++i) {
                        context.coordinate(arguments.v_bar, i)
                            = context.coordinate(const_cast<T*>(arguments.a_bar), i)
                            + scale * context.coordinate(through, i);
                    }
                }
            } else if constexpr (Kind == impulses_jvp) {
                T* w = vector_of(workspace, nv, 2);
                T* dw = vector_of(workspace, nv, 3);
                T* zero = vector_of(workspace, nv, 4);
                const T scale = T(1) + arguments.restitution;
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(w, i) = context.coordinate(jump, i)
                        + scale * context.coordinate(const_cast<T*>(v), i);
                    context.coordinate(dw, i)
                        = scale * context.coordinate(const_cast<T*>(arguments.dv), i);
                    context.coordinate(zero, i) = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = arguments.dq;
                T* rhs = vector_of(workspace, nv, 1);
                core::impulse_dynamics_tangent_rhs(context, jump, arguments.lambda, w, dw,
                    vector_of(workspace, nv, 0), rhs, values_of(workspace, m, 0),
                    values_of(workspace, m, 1));
                gather(rhs, N, B, env, b1);
                gather(values_of(workspace, m, 1), K, B, env, b2);
                dense::direct_solve(direct, b1, b2, x, y);
                for (std::size_t i = 0; i < N; ++i) {
                    x[i] += arguments.dv[static_cast<std::size_t>(env) * N + i];
                }
                scatter(arguments.da, N, B, env, x, false);
                scatter(arguments.dlambda, K, B, env, y, false);
            }
            if constexpr (impulse) {
                for (int i = 0; i < nv; ++i) {
                    context.coordinate(jump, i) += context.coordinate(const_cast<T*>(v), i);
                }
            }
        }

        // The frames and J of every robot at q, with `delassus` its Delassus matrix into
        // arguments.outputs[0] (`G[(env * m + column) * m + row]`) plus damping.
        template <class T, bool HasMimic>
        __global__ void maps_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            Arguments<T> arguments, bool delassus)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size
                || (arguments.only_if != nullptr && *arguments.only_if == 0)) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            auto context = constraint_context<T, HasMimic>(
                model, workspace, q, env, nullptr, nullptr, nullptr, nullptr);
            core::contact_world_transforms(context);
            frame_pass(context, arguments, env, nv, m);
            if (!delassus) {
                return;
            }
            T* vectors = nullptr;
            auto direct = robot_direct(model, workspace, arguments, env, nv, m, false, vectors);
            auto& scratch = direct.dense;
            // G = T G_f T^T, in the m x m work matrix of the eigendecomposition.
            T* values = scratch.solve.work;
            for (int i = 0; i < m * m; ++i) {
                values[i] = scratch.solve.G_kept[i];
            }
            dense::constraint_frame_map(scratch.set, scratch.frames,
                dense::ConstraintMap::motion_to_coordinates, values, m);
            for (int row = 0; row < m; ++row) {
                dense::constraint_frame_map(scratch.set, scratch.frames,
                    dense::ConstraintMap::motion_to_coordinates, values + row * m);
            }
            T* G = arguments.outputs[0] + static_cast<std::size_t>(env) * m * m;
            for (int i = 0; i < m * m; ++i) {
                G[i] = values[i] + (i % (m + 1) == 0 ? arguments.damping : T(0));
            }
        }

        // The dense derivatives: the residual's at (v, a) and the maps, then each robot's
        // closed-form solves in its frames.
        template <class T, bool HasMimic>
        __global__ void dense_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, Arguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
            const std::size_t N = static_cast<std::size_t>(nv), K = static_cast<std::size_t>(m);
            auto context = constraint_context<T, HasMimic>(
                model, workspace, q, env, v, nullptr, nullptr, arguments.references, &arguments);
            context.a_input = arguments.a;
            const std::size_t robot = static_cast<std::size_t>(env) * K * N;
            for (std::size_t i = 0; i < K * N; ++i) {
                arguments.R2q[robot + i] = T(0);
                if (!arguments.impulse) {
                    arguments.R2v[robot + i] = T(0);
                }
            }
            core::forward_velocities(context);
            core::forward_accelerations(context, SpatialMotion<T> { });
            core::contact_world_transforms(context);
            const ConstraintSettings<T> plain { };
            for (std::size_t i = 0; i < K * N; ++i) {
                arguments.Jc[robot + i] = T(0);
            }
            core::constraint_residual_derivatives(context,
                arguments.impulse ? plain : arguments.settings, arguments.R2q,
                arguments.impulse ? nullptr : arguments.R2v, arguments.Jc);
            frame_pass(context, arguments, env, nv, m, false);
            T* vectors = nullptr;
            auto direct = robot_direct(model, workspace, arguments, env, nv, m, true, vectors);
            auto& scratch = direct.dense;
            const auto store = [&](int which, const T* values, std::size_t count) {
                T* output = arguments.outputs[which];
                if (output != nullptr) {
                    for (std::size_t i = 0; i < count; ++i) {
                        output[static_cast<std::size_t>(env) * count + i] = values[i];
                    }
                }
            };
            const int kinds = arguments.impulse ? 2 : 3;
            for (int kind = 0; kind < kinds; ++kind) {
                if (arguments.outputs[kind] == nullptr && arguments.outputs[3 + kind] == nullptr) {
                    continue;
                }
                if (arguments.impulse && kind == 1) {
                    // R1 does not depend on v: B1 is zero.
                    scratch.solve.solve(nullptr, T(0), scratch.Jc, -(T(1) + arguments.restitution),
                        nv, scratch.X, scratch.Y);
                    for (std::size_t i = 0; i < N; ++i) {
                        scratch.X[i * N + i] += T(1);
                    }
                } else if (kind == 2) {
                    scratch.solve.solve(nullptr, T(1), nullptr, T(0), nv, scratch.X, scratch.Y);
                } else {
                    scratch.solve.solve(kind == 0 ? scratch.Dq : scratch.Dv, T(-1),
                        kind == 0 ? scratch.R2q : scratch.R2v, T(-1), nv, scratch.X, scratch.Y);
                }
                dense::forces_rows_to_coordinates(scratch, nv, scratch.Y);
                store(kind, scratch.X, N * N);
                store(3 + kind, scratch.Y, K * N);
            }
        }

        // ---- host side ----

        template <class T>
        void require(const DeviceModel<T>& model, Batch<T>& batch, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (!batch.has_contacts()) {
                throw std::logic_error(std::string(name) + ": no contact set attached");
            }
            if (batch.model_view().nv == 0 && batch.contact_force_dimension() > 0) {
                throw std::invalid_argument(
                    std::string(name) + ": contacts need a model with degrees of freedom");
            }
        }

        template <class T> void validate(const ConstraintSettings<T>& settings)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::validate_constraint_settings(settings);
#else
            (void)settings;
#endif
        }

        // The batch-layout matrices: J in the frames, the frames' transforms, the residual's
        // derivatives and two n x n matrices, and M (CRBA at the batch's q).
        template <class T> struct Matrices
        {
            T *Jc, *frames, *R2q, *R2v, *D0, *D1;
            const T* M;
        };

        template <class T>
        Matrices<T> matrices(
            const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream, bool compute)
        {
            const std::size_t B = static_cast<std::size_t>(batch.batch_size());
            const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
            const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
            const std::size_t count = static_cast<std::size_t>(batch.contact_count());
            T* base = batch.ensure_constraint_matrices_storage(
                B * (3 * K * N + 12 * count + 2 * N * N));
            Matrices<T> result { };
            result.Jc = base;
            result.frames = result.Jc + B * K * N;
            result.R2q = result.frames + B * 12 * count;
            result.R2v = result.R2q + B * K * N;
            result.D0 = result.R2v + B * K * N;
            result.D1 = result.D0 + B * N * N;
            if (compute) {
                crba(model, batch, stream);
            }
            result.M = batch.mass_matrix_device();
            batch.ensure_constraint_dense_storage(
                articulus::detail::constraint_dense_size<T>(
                    static_cast<int>(N), static_cast<int>(K), static_cast<int>(count))
                + 2 * N + 2 * K);
            return result;
        }

        template <class T> void attach(Arguments<T>& arguments, const Matrices<T>& m)
        {
            arguments.M = m.M;
            arguments.Jc = m.Jc;
            arguments.frames = m.frames;
        }

        template <Operation Kind, class T>
        void launch_recursive(const DeviceModel<T>&, Batch<T>& batch, const T* v,
            const Arguments<T>& arguments, cudaStream_t stream, const char* name)
        {
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel
                = mimic ? recursive_kernel<T, true, Kind> : recursive_kernel<T, false, Kind>;
            detail::launch_kernel(batch, kernel,
                detail::ConstraintAccess<T>::threads(batch, recursive_slot(Kind)), stream, name,
                batch.model_view(), batch.workspace_view(), batch.q_data(), v, arguments);
        }

        template <Operation Kind, class T>
        void launch_direct(const DeviceModel<T>&, Batch<T>& batch, const T* v,
            const Arguments<T>& arguments, cudaStream_t stream, const char* name)
        {
            const bool mimic = batch.model_view().nmimic > 0;
            const auto kernel
                = mimic ? direct_kernel<T, true, Kind> : direct_kernel<T, false, Kind>;
            detail::launch_kernel(batch, kernel,
                detail::ConstraintAccess<T>::threads(batch, 9 + Kind), stream, name,
                batch.model_view(), batch.workspace_view(), batch.q_data(), v, arguments);
        }

        // The recursive VJPs: once, and again with lambda_bar projected when a robot's cotangent
        // solve did not converge (redundant contacts). The second pass is always launched and
        // reads the first's flag on the device, so the host never waits on it (and the call
        // captures in a CUDA graph).
        template <Operation Kind, class T>
        void recursive_vjp(const DeviceModel<T>& model, Batch<T>& batch, Arguments<T> arguments,
            cudaStream_t stream, const char* name)
        {
            int* unconverged = detail::ConstraintAccess<T>::unconverged(batch);
            detail::check(cudaMemsetAsync(unconverged, 0, sizeof(int), stream),
                "cudaMemsetAsync constraint flag");
            arguments.unconverged = unconverged;
            launch_recursive<Kind>(model, batch, batch.v_data(), arguments, stream, name);
            if (arguments.lambda_bar == nullptr) {
                return; // only a force cotangent sets the flag
            }
            crba_if(model, batch, unconverged, stream);
            attach(arguments, matrices(model, batch, stream, false));
            arguments.only_if = unconverged;
            const bool mimic = batch.model_view().nmimic > 0;
            const auto maps = mimic ? maps_kernel<T, true> : maps_kernel<T, false>;
            detail::launch_kernel(batch, maps,
                detail::ConstraintAccess<T>::threads(batch, maps_only), stream,
                "CUDA constraint maps", batch.model_view(), batch.workspace_view(), batch.q_data(),
                arguments, false);
            arguments.project = true;
            arguments.unconverged = nullptr;
            launch_recursive<Kind>(model, batch, batch.v_data(), arguments, stream, name);
        }

    } // namespace

    template <class T>
    void constrained_aba(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references,
        cudaStream_t stream)
    {
        require(model, batch, "CUDA constrained_aba");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.tau = batch.tau_data();
        arguments.a = a;
        arguments.lambda = lambda;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<dynamics>(
                model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba (direct)");
        } else {
            launch_recursive<dynamics>(
                model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references, cudaStream_t stream)
    {
        require(model, batch, "CUDA constrained_aba_jvp");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.tau = batch.tau_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.dtau = batch.dtau_data();
        arguments.a = a;
        arguments.lambda = lambda;
        arguments.da = da;
        arguments.dlambda = dlambda;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        arguments.external_force_tangents
            = detail::ConstraintAccess<T>::external_force_tangents(batch);
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<dynamics_jvp>(model, batch, batch.v_data(), arguments, stream,
                "CUDA constrained_aba_jvp (direct)");
        } else {
            launch_recursive<dynamics_jvp>(
                model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba_jvp");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void constrained_aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references, cudaStream_t stream)
    {
        require(model, batch, "CUDA constrained_aba_vjp");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, true);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.tau = batch.tau_data();
        arguments.a_bar = a_bar;
        arguments.lambda_bar = lambda_bar;
        arguments.a = a;
        arguments.lambda = lambda;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.tau_bar = tau_bar;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<dynamics_vjp>(model, batch, batch.v_data(), arguments, stream,
                "CUDA constrained_aba_vjp (direct)");
        } else {
            recursive_vjp<dynamics_vjp>(
                model, batch, arguments, stream, "CUDA constrained_aba_vjp");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    namespace detail
    {

        template <class T>
        void constrained_aba_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references, T* kept,
            cudaStream_t stream)
        {
            require(model, batch, "CUDA constrained_aba (kept factors)");
            validate(settings);
            if (settings.solver != ConstraintSolver::Recursive) {
                throw std::invalid_argument("kept factors need the recursive solver");
            }
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, false);
            Arguments<T> arguments;
            arguments.settings = settings;
            arguments.tau = batch.tau_data();
            arguments.a = a;
            arguments.lambda = lambda;
            arguments.references = references;
            arguments.external_forces = ConstraintAccess<T>::external_forces(batch);
            arguments.kept = kept;
            arguments.layout = aba_factor_layout(batch);
            launch_recursive<dynamics_keep>(model, batch, batch.v_data(), arguments, stream,
                "CUDA constrained_aba (kept factors)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void constrained_aba_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar,
            const T* lambda, T* q_bar, T* v_bar, T* tau_bar, const T* references, const T* kept,
            cudaStream_t stream)
        {
            require(model, batch, "CUDA constrained_aba_vjp (kept factors)");
            validate(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            Arguments<T> arguments;
            arguments.settings = settings;
            arguments.tau = batch.tau_data();
            arguments.a_bar = a_bar;
            arguments.lambda_bar = lambda_bar;
            // Only the factor loads read through kept, and only the forward writes a and lambda.
            arguments.kept = const_cast<T*>(kept);
            arguments.layout = aba_factor_layout(batch);
            arguments.a = arguments.layout.a(arguments.kept);
            arguments.lambda = const_cast<T*>(lambda);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.tau_bar = tau_bar;
            arguments.references = references;
            arguments.external_forces = ConstraintAccess<T>::external_forces(batch);
            recursive_vjp<dynamics_vjp_kept>(
                model, batch, arguments, stream, "CUDA constrained_aba_vjp (kept factors)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void impulse_dynamics_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
            T restitution, const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* kept,
            cudaStream_t stream)
        {
            require(model, batch, "CUDA impulse_dynamics (kept factors)");
            validate(settings);
            if (settings.solver != ConstraintSolver::Recursive) {
                throw std::invalid_argument("kept factors need the recursive solver");
            }
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, false);
            Arguments<T> arguments;
            arguments.settings = settings;
            arguments.restitution = restitution;
            arguments.a = v_plus;
            arguments.lambda = impulse;
            arguments.kept = kept;
            arguments.layout = aba_factor_layout(batch);
            launch_recursive<impulses_keep>(model, batch, batch.v_data(), arguments, stream,
                "CUDA impulse_dynamics (kept factors)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void impulse_dynamics_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
            T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
            const T* impulse_bar, const T* impulse, T* q_bar, T* v_bar, const T* kept,
            cudaStream_t stream)
        {
            require(model, batch, "CUDA impulse_dynamics_vjp (kept factors)");
            validate(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            Arguments<T> arguments;
            arguments.settings = settings;
            arguments.restitution = restitution;
            arguments.a_bar = v_plus_bar;
            arguments.lambda_bar = impulse_bar;
            // The kept array is only read: the jump and the factors.
            arguments.kept = const_cast<T*>(kept);
            arguments.layout = aba_factor_layout(batch);
            arguments.a = arguments.layout.a(arguments.kept);
            arguments.lambda = const_cast<T*>(impulse);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            recursive_vjp<impulses_vjp_kept>(
                model, batch, arguments, stream, "CUDA impulse_dynamics_vjp (kept factors)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template void impulse_dynamics_keep_factors<float>(const DeviceModel<float>&, Batch<float>&,
            float, const ConstraintSettings<float>&, float*, float*, float*, cudaStream_t);
        template void impulse_dynamics_keep_factors<double>(const DeviceModel<double>&,
            Batch<double>&, double, const ConstraintSettings<double>&, double*, double*, double*,
            cudaStream_t);
        template void impulse_dynamics_vjp_from_factors<float>(const DeviceModel<float>&,
            Batch<float>&, float, const ConstraintSettings<float>&, const float*, const float*,
            const float*, float*, float*, const float*, cudaStream_t);
        template void impulse_dynamics_vjp_from_factors<double>(const DeviceModel<double>&,
            Batch<double>&, double, const ConstraintSettings<double>&, const double*, const double*,
            const double*, double*, double*, const double*, cudaStream_t);
        template void constrained_aba_keep_factors<float>(const DeviceModel<float>&, Batch<float>&,
            const ConstraintSettings<float>&, float*, float*, const float*, float*, cudaStream_t);
        template void constrained_aba_keep_factors<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, double*, double*, const double*,
            double*, cudaStream_t);
        template void constrained_aba_vjp_from_factors<float>(const DeviceModel<float>&,
            Batch<float>&, const ConstraintSettings<float>&, const float*, const float*,
            const float*, float*, float*, float*, const float*, const float*, cudaStream_t);
        template void constrained_aba_vjp_from_factors<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, const double*, const double*,
            const double*, double*, double*, double*, const double*, const double*, cudaStream_t);

    } // namespace detail

    template <class T>
    void impulse_dynamics(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, cudaStream_t stream)
    {
        require(model, batch, "CUDA impulse_dynamics");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.a = v_plus;
        arguments.lambda = impulse;
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<impulses>(
                model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics (direct)");
        } else {
            launch_recursive<impulses>(
                model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse,
        cudaStream_t stream)
    {
        require(model, batch, "CUDA impulse_dynamics_jvp");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.a = v_plus;
        arguments.lambda = impulse;
        arguments.da = dv_plus;
        arguments.dlambda = dimpulse;
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<impulses_jvp>(model, batch, batch.v_data(), arguments, stream,
                "CUDA impulse_dynamics_jvp (direct)");
        } else {
            launch_recursive<impulses_jvp>(
                model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics_jvp");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void impulse_dynamics_vjp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const T* v_plus_bar, const T* impulse_bar, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, cudaStream_t stream)
    {
        require(model, batch, "CUDA impulse_dynamics_vjp");
        validate(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, true);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.a_bar = v_plus_bar;
        arguments.lambda_bar = impulse_bar;
        arguments.a = v_plus;
        arguments.lambda = impulse;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        if (settings.solver == ConstraintSolver::Direct) {
            attach(arguments, matrices(model, batch, stream, true));
            launch_direct<impulses_vjp>(model, batch, batch.v_data(), arguments, stream,
                "CUDA impulse_dynamics_vjp (direct)");
        } else {
            recursive_vjp<impulses_vjp>(
                model, batch, arguments, stream, "CUDA impulse_dynamics_vjp");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void delassus(
        const DeviceModel<T>& model, Batch<T>& batch, T* G, T damping, cudaStream_t stream)
    {
        require(model, batch, "CUDA delassus");
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        const auto m = matrices(model, batch, stream, true);
        Arguments<T> arguments;
        attach(arguments, m);
        arguments.damping = damping;
        arguments.outputs[0] = G;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto maps = mimic ? maps_kernel<T, true> : maps_kernel<T, false>;
        detail::launch_kernel(batch, maps,
            detail::ConstraintAccess<T>::threads(batch, delassus_matrix), stream, "CUDA delassus",
            batch.model_view(), batch.workspace_view(), batch.q_data(), arguments, true);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    namespace
    {

        template <class T>
        __global__ void combine_kernel(
            std::size_t count, T* target, const T* first, T alpha, const T* second)
        {
            const std::size_t index
                = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count) {
                target[index] = first[index] + alpha * second[index];
            }
        }

        // target = first + alpha * second over `count` device values (stream-ordered).
        template <class T>
        void combine(T* target, const T* first, T alpha, const T* second, std::size_t count,
            cudaStream_t stream)
        {
            const int threads = 256;
            const int blocks = static_cast<int>((count + threads - 1) / threads);
            if (blocks > 0) {
                combine_kernel<T>
                    <<<blocks, threads, 0, stream>>>(count, target, first, alpha, second);
                detail::check(cudaGetLastError(), "constraint combine kernel launch");
            }
        }

        // Copies `count` device values (stream-ordered); nothing to do onto itself.
        template <class T>
        void copy(T* destination, const T* source, std::size_t count, cudaStream_t stream)
        {
            if (destination == source || count == 0) {
                return;
            }
            detail::check(cudaMemcpyAsync(destination, source, count * sizeof(T),
                              cudaMemcpyDeviceToDevice, stream),
                "cudaMemcpyAsync constraint copy");
        }

        // RNEA's dense derivatives at the batch's q with v, a and contact forces given: the
        // batch's v, a and forces are set for the call and restored after; its dtau_dq and dtau_dv
        // are overwritten. With AtRest (v zero), dtau_dq alone without gravity.
        template <bool AtRest = false, class T>
        void rnea_derivatives_at(const DeviceModel<T>& model, Batch<T>& batch, const T* v,
            const T* a, const T* forces, T* saved, cudaStream_t stream)
        {
            const std::size_t B = static_cast<std::size_t>(batch.batch_size());
            const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
            const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
            T* saved_v = saved;
            T* saved_a = saved_v + N * B;
            T* saved_forces = saved_a + N * B;
            copy(saved_v, batch.v_data(), N * B, stream);
            copy(saved_a, batch.a_data(), N * B, stream);
            copy(saved_forces, batch.contact_forces_data(), K * B, stream);
            copy(batch.v_data(), v, N * B, stream);
            copy(batch.a_data(), a, N * B, stream);
            if (forces != nullptr) {
                copy(batch.contact_forces_data(), forces, K * B, stream);
            } else {
                detail::check(
                    cudaMemsetAsync(batch.contact_forces_data(), 0, K * B * sizeof(T), stream),
                    "cudaMemsetAsync constraint forces");
            }
            if constexpr (AtRest) {
                rnea_derivatives_at_rest(model, batch, stream);
            } else {
                rnea_derivatives(model, batch, stream);
            }
            copy(batch.v_data(), saved_v, N * B, stream);
            copy(batch.a_data(), saved_a, N * B, stream);
            copy(batch.contact_forces_data(), saved_forces, K * B, stream);
        }

    } // namespace

    template <class T>
    void constrained_aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da_dq, T* da_dv, T* da_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references, cudaStream_t stream)
    {
        constrained_aba(model, batch, settings, a, lambda, references, stream);
        if (batch.batch_size() == 0) {
            return;
        }
        const std::size_t B = static_cast<std::size_t>(batch.batch_size());
        const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
        const auto m = matrices(model, batch, stream, true);
        // The saved state goes to the dense scratch's coordinate vectors.
        T* saved = batch.workspace_view().constraint_vectors;
        rnea_derivatives_at(model, batch, batch.v_data(), a, lambda, saved, stream);
        copy(m.D0, batch.dtau_dq_device(), N * N * B, stream);
        copy(m.D1, batch.dtau_dv_device(), N * N * B, stream);
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.a = a;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        attach(arguments, m);
        arguments.Dq = m.D0;
        arguments.Dv = m.D1;
        arguments.R2q = m.R2q;
        arguments.R2v = m.R2v;
        T* outputs[6] = { da_dq, da_dv, da_dtau, dlambda_dq, dlambda_dv, dlambda_dtau };
        for (int i = 0; i < 6; ++i) {
            arguments.outputs[i] = outputs[i];
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? dense_kernel<T, true> : dense_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            detail::ConstraintAccess<T>::threads(batch, dense_derivatives), stream,
            "CUDA constrained_aba_derivatives", batch.model_view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), arguments);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void impulse_dynamics_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus_dq, T* dv_plus_dv,
        T* dimpulse_dq, T* dimpulse_dv, cudaStream_t stream)
    {
        impulse_dynamics(model, batch, restitution, settings, v_plus, impulse, stream);
        if (batch.batch_size() == 0) {
            return;
        }
        const std::size_t B = static_cast<std::size_t>(batch.batch_size());
        const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
        const auto m = matrices(model, batch, stream, true);
        // jump = v_plus - v and w = v_plus + e v, then R1 = RNEA at rest without gravity, with the
        // jump and the impulses.
        const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
        T* vectors = batch.workspace_view().constraint_vectors;
        T* saved = vectors;
        T* jump = vectors + 2 * N * B + K * B;
        T* w = jump + N * B;
        T* zero = w + N * B;
        combine(jump, v_plus, T(-1), batch.v_data(), N * B, stream);
        combine(w, v_plus, restitution, batch.v_data(), N * B, stream);
        detail::check(
            cudaMemsetAsync(zero, 0, N * B * sizeof(T), stream), "cudaMemsetAsync constraint zero");
        rnea_derivatives_at<true>(model, batch, zero, jump, impulse, saved, stream);
        copy(m.D0, batch.dtau_dq_device(), N * N * B, stream);
        detail::ConstraintAccess<T>::prepare(batch, false);
        Arguments<T> arguments;
        arguments.settings = settings;
        arguments.impulse = true;
        arguments.restitution = restitution;
        arguments.a = w;
        attach(arguments, m);
        arguments.Dq = m.D0;
        arguments.R2q = m.R2q;
        arguments.R2v = m.R2v;
        T* outputs[6] = { dv_plus_dq, dv_plus_dv, nullptr, dimpulse_dq, dimpulse_dv, nullptr };
        for (int i = 0; i < 6; ++i) {
            arguments.outputs[i] = outputs[i];
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? dense_kernel<T, true> : dense_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            detail::ConstraintAccess<T>::threads(batch, dense_derivatives), stream,
            "CUDA impulse_dynamics_derivatives", batch.model_view(), batch.workspace_view(),
            batch.q_data(), static_cast<const T*>(zero), arguments);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

#define ARTICULUS_CONSTRAINED_INSTANTIATIONS(T)                                                    \
    template void constrained_aba<T>(const DeviceModel<T>&, Batch<T>&,                             \
        const ConstraintSettings<T>&, T*, T*, const T*, cudaStream_t);                             \
    template void constrained_aba_jvp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, T*, T*, T*, T*, const T*, cudaStream_t);                     \
    template void constrained_aba_vjp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, T*, const T*,            \
        cudaStream_t);                                                                             \
    template void constrained_aba_derivatives<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T*, T*, T*, T*, T*, T*, T*, T*, const T*, cudaStream_t);     \
    template void impulse_dynamics<T>(                                                             \
        const DeviceModel<T>&, Batch<T>&, T, const ConstraintSettings<T>&, T*, T*, cudaStream_t);  \
    template void impulse_dynamics_jvp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, T*, T*, T*, T*, cudaStream_t);                               \
    template void impulse_dynamics_vjp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, cudaStream_t);           \
    template void impulse_dynamics_derivatives<T>(const DeviceModel<T>&, Batch<T>&, T,             \
        const ConstraintSettings<T>&, T*, T*, T*, T*, T*, T*, cudaStream_t);                       \
    template void delassus<T>(const DeviceModel<T>&, Batch<T>&, T*, T, cudaStream_t);

    ARTICULUS_CONSTRAINED_INSTANTIATIONS(float)
    ARTICULUS_CONSTRAINED_INSTANTIATIONS(double)
#undef ARTICULUS_CONSTRAINED_INSTANTIATIONS

} // namespace articulus::cuda
