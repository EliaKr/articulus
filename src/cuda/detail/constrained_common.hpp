#pragma once

#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/crba.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/detail/constraint_dense.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_vjp.hpp>

#include "dynamics_context.hpp"
#include "kinematics_context.hpp"
#include "launch.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace articulus::cuda::detail
{

    // Reaches the Batch's private scratch and caches.
    template <class T> struct ConstraintAccess
    {
        // The body-local wrenches uploaded to the batch, and their tangents (null
        // without).
        static const T* external_forces(const Batch<T>& batch)
        {
            return articulus::cuda::detail::BatchAccess::external_forces_device(batch);
        }

        static const T* external_force_tangents(const Batch<T>& batch)
        {
            return articulus::cuda::detail::BatchAccess::external_force_tangent_device(batch);
        }

        static int& threads(Batch<T>& batch, int operation)
        {
            return articulus::cuda::detail::BatchAccess::automatic_constraint_threads_(
                batch)[operation];
        }

        static void prepare(Batch<T>& batch, bool cotangents)
        {
            batch.ensure_constraint_storage();
            articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
            articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
            if (cotangents) {
                articulus::cuda::detail::BatchAccess::ensure_vjp_scratch_storage(batch);
            }
            if (batch.model_view().nmimic > 0) {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }
        }

        static void invalidate(Batch<T>& batch)
        {
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        }

        // Set by a robot whose cotangent solve did not converge (after prepare).
        static int* unconverged(Batch<T>& batch)
        {
            return articulus::cuda::detail::BatchAccess::constraint_iterations_(batch).get()
                + batch.batch_size();
        }
    };

    enum ConstraintOperation
    {
        constraint_dynamics,
        constraint_dynamics_jvp,
        constraint_dynamics_vjp,
        constraint_impulses,
        constraint_impulses_jvp,
        constraint_impulses_vjp,
        constraint_dense_derivatives,
        constraint_delassus_matrix,
        constraint_maps_only,
        // The recursive dynamics and impulses keeping their factors, and the VJPs
        // from them.
        constraint_dynamics_keep,
        constraint_dynamics_vjp_kept,
        constraint_impulses_keep,
        constraint_impulses_vjp_kept,
        // The direct solver: VJPs from the forward's solution, and kept dense
        // factors.
        constraint_dynamics_vjp_solution,
        constraint_impulses_vjp_solution,
        constraint_dynamics_direct_keep,
        constraint_dynamics_direct_vjp_kept,
        constraint_impulses_direct_keep,
        constraint_impulses_direct_vjp_kept,
        // The recursive dynamics' tangents from kept factors: one tangent per row,
        // the factors of robot row / kept_group (a tangent batch,
        // Batch::tangent_batch).
        constraint_dynamics_jvp_kept,
        // The direct solver's counterpart, from kept dense factors.
        constraint_dynamics_direct_jvp_kept,
        // Impulses' tangents from kept factors (recursive and direct).
        constraint_impulses_jvp_kept,
        constraint_impulses_direct_jvp_kept,
    };

    // A recursive kernel's occupancy cache: the kept-factor kinds after the direct
    // ones.
    constexpr int recursive_constraint_slot(ConstraintOperation kind)
    {
        return kind >= constraint_dynamics_keep ? 16 + (kind - constraint_dynamics_keep) : kind;
    }

    // A direct kernel's occupancy cache: slots 9..14 for the base ops, 20..29 for
    // solution/kept variants (bounded by Batch::automatic_constraint_threads_ size 32).
    constexpr int direct_constraint_slot(ConstraintOperation kind)
    {
        return kind >= constraint_dynamics_vjp_solution
            ? 20 + (kind - constraint_dynamics_vjp_solution)
            : 9 + kind;
    }

    // Every array a kernel may need; the coordinate and contact ones are
    // batch-layout.
    template <class T> struct ConstraintArguments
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
        // The direct solver: M (CRBA), J in the contacts' frames and the frames'
        // transforms (batch-layout).
        const T* M { };
        T* Jc { };
        T* frames { };
        // The dense derivatives: RNEA's at the solution, the residual's, and the
        // outputs (da_dq, da_dv, da_dtau, dlambda_dq, dlambda_dv, dlambda_dtau; any
        // null).
        const T* Dq { };
        const T* Dv { };
        T* R2q { };
        T* R2v { };
        T* outputs[6] { };
        // The recursive VJPs: project lambda_bar, and the flag of an unconverged
        // cotangent; a launch with only_if does nothing unless *only_if is set.
        bool project { };
        int* unconverged { };
        const int* only_if { };
        // The kept factors, mu and a (algorithm/cuda/detail/constrained_factors.hpp);
        // row `env` reads those of robot env / kept_group.
        T* kept { };
        int kept_group { 1 };
        AbaFactorLayout<T> layout { };
        articulus::detail::DirectFactorLayout<T> direct_layout { };
        ParameterTangents<T> param_tangents { };
        ParameterCotangents<T> param_cotangents { };
    };

    template <class T>
    inline __device__ SpatialMotion<T> constraint_root_of(const ModelView<T>& model, int env)
    {
        const Vec3<T> gravity = model.gravity_of(env);
        return SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } };
    }

    template <class T, bool HasMimic>
    inline __device__ DynamicsContext<T, HasMimic> make_constraint_context(
        const ModelView<T>& model, const BatchWorkspaceView<T>& workspace, const T* q, int env,
        const T* v, const T* tau, T* a, const T* references,
        const ConstraintArguments<T>* external = nullptr)
    {
        KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
        articulus::detail::algorithm_core::compute_transforms(kinematics);
        DynamicsContext<T, HasMimic> context { model, workspace, v, nullptr, env,
            external != nullptr ? external->external_forces : nullptr, nullptr, tau, a };
        if (external != nullptr) {
            context.external_force_tangents = external->external_force_tangents;
        }
        attach_contacts(context);
        // The constrained dynamics solve for the forces: none come from the batch.
        context.contact_forces = nullptr;
        context.contact_force_tangents = nullptr;
        context.contact_force_cotangents = nullptr;
        attach_constraints(context, references);
        return context;
    }

    // Coordinate vector k and contact-value array k of scratch (batch-layout).
    template <class T>
    inline __device__ T* constraint_vector_of(const BatchWorkspaceView<T>& workspace, int nv, int k)
    {
        return workspace.constraint_vectors
            + static_cast<std::size_t>(k) * nv * workspace.batch_size;
    }

    template <class T>
    inline __device__ T* constraint_values_of(const BatchWorkspaceView<T>& workspace, int m, int k)
    {
        return workspace.constraint_values + static_cast<std::size_t>(k) * m * workspace.batch_size;
    }

    template <class T>
    inline __device__ void record_constraint_status(
        const BatchWorkspaceView<T>& workspace, int env, int iterations, T residual_squared)
    {
        workspace.constraint_iterations[env] = iterations;
        workspace.constraint_residual[env] = math::sqrt(residual_squared);
    }

    // A robot whose factorization failed (a NaN status): NaN coordinates (a, or the
    // velocity jump) and contact forces, so it is never read as a solved one.
    template <class Context, class T>
    inline __device__ void poison_failed_constraint(Context& context,
        const articulus::detail::algorithm_core::ConstraintStatus<T>& status, int nv,
        T* coordinates, T* forces)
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
            articulus::detail::algorithm_core::store_contact_force(context, forces, contact, value);
        }
    }

    // Robot `env`'s `entries` values of a robot-major batch array (null is zero),
    // scaled; and the store back. `B` (the batch size) is unused: rows are
    // contiguous.
    template <class T>
    inline __device__ void constraint_gather(const T* batch_array, std::size_t entries,
        std::size_t B, int env, T* values, T scale = T(1))
    {
        (void)B;
        const T* row = batch_array + static_cast<std::size_t>(env) * entries;
        for (std::size_t i = 0; i < entries; ++i) {
            values[i] = batch_array != nullptr ? scale * row[i] : T(0);
        }
    }

    template <class T>
    inline __device__ void constraint_scatter(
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
    inline __device__ void constraint_gather_frames(
        const T* frames, std::size_t entries, std::size_t B, int env, T* values)
    {
        for (std::size_t i = 0; i < entries; ++i) {
            values[i] = frames[i * B + env];
        }
    }

    // This robot's frame-space dense solve, from the robot-major M and J, the
    // lane-wise frames (and the robot-major derivative matrices), factored;
    // `vectors` gets 2 n + 2 m values of scratch.
    template <class T>
    inline __device__ articulus::detail::ConstraintDirect<T> constraint_robot_direct(
        const ModelView<T>& model, const BatchWorkspaceView<T>& workspace,
        const ConstraintArguments<T>& arguments, int env, int n, int m, bool derivatives,
        T*& vectors)
    {
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
        const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(m);
        const int count = workspace.contact_set.count;
        T* own = workspace.constraint_dense
            + static_cast<std::size_t>(env) * workspace.constraint_dense_size;
        auto scratch = articulus::detail::constraint_dense_layout(
            own, model, workspace.contact_set, arguments.settings);
        vectors = own + articulus::detail::constraint_dense_size<T>(n, m, count);
        constraint_gather(arguments.M, N * N, B, env, scratch.M);
        constraint_gather(arguments.Jc, K * N, B, env, scratch.Jc);
        constraint_gather_frames(
            arguments.frames, 12 * static_cast<std::size_t>(count), B, env, scratch.frames);
        if (derivatives) {
            constraint_gather(arguments.Dq, N * N, B, env, scratch.Dq);
            constraint_gather(arguments.Dv, N * N, B, env, scratch.Dv);
            constraint_gather(arguments.R2q, K * N, B, env, scratch.R2q);
            constraint_gather(arguments.R2v, K * N, B, env, scratch.R2v);
        }
        scratch.solve.prepare();
        return { scratch, n, m };
    }

    // This robot's J in the frames (its entries zeroed first) and its frames'
    // transforms; the world transforms are done.
    template <class T, class Context>
    inline __device__ void constraint_frame_pass(Context& context,
        const ConstraintArguments<T>& arguments, int env, int n, int m, bool jacobian = true)
    {
        articulus::detail::algorithm_core::store_constraint_frames(context, arguments.frames);
        if (!jacobian) {
            return;
        }
        const std::size_t entries = static_cast<std::size_t>(n) * m;
        for (std::size_t i = 0; i < entries; ++i) {
            arguments.Jc[static_cast<std::size_t>(env) * entries + i] = T(0);
        }
        articulus::detail::algorithm_core::constraint_frame_jacobian(context, arguments.Jc);
    }

    // `given` onto what can change least-norm frame forces, into contact array
    // `out`; when rank-deficient with nonzero null-space residual eta, also
    // computes u = M^-1 J_f^T G_f^+ lambda_f* and returns true with `u_out` and
    // `eta_out` pointing into per-robot dense scratch.
    template <class T>
    inline __device__ bool constraint_projected_cotangent(const ModelView<T>& model,
        const BatchWorkspaceView<T>& workspace, const ConstraintArguments<T>& arguments, int env,
        int n, int m, const T* given, const T* lambda, T* out, T*& u_out, T*& eta_out)
    {
        T* vectors = nullptr;
        auto direct
            = constraint_robot_direct(model, workspace, arguments, env, n, m, false, vectors);
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
        const std::size_t K = static_cast<std::size_t>(m);
        constraint_gather(given, K, B, env, vectors);
        bool has_eta = false;
        u_out = direct.dense.Dq;
        eta_out = direct.dense.R2v;
        if (articulus::detail::direct_singular(direct)) {
            has_eta = articulus::detail::direct_split_cotangent(direct, vectors, vectors, eta_out);
            if (has_eta) {
                T* lam_local = vectors + K;
                constraint_gather(lambda, K, B, env, lam_local);
                articulus::detail::direct_multiplier_lift(direct, lam_local, u_out);
            }
        }
        constraint_scatter(out, K, B, env, vectors, false);
        return has_eta;
    }

    template <class T, class Context>
    inline __device__ void constraint_flag_unconverged(const ConstraintArguments<T>& arguments,
        const T* cotangent, T residual_squared, T tol_scale, Context& context)
    {
        if (cotangent == nullptr || !(tol_scale > T(0))) {
            context.workspace.constraint_cotangent_residual[context.environment] = T(0);
            return;
        }
        const T scaled = residual_squared / (tol_scale * tol_scale);
        context.workspace.constraint_cotangent_residual[context.environment] = scaled;
        const T tolerance = arguments.settings.tolerance;
        if (!(scaled <= tolerance * tolerance) && arguments.unconverged != nullptr) {
            atomicOr(arguments.unconverged, 1);
        }
    }

    // The factors and mu of robot `env` between the context's scratch and the kept
    // array (algorithm/cuda/detail/constrained_factors.hpp): into it (Store) or out
    // of it. A D row's columns past the joint's dimension are kept as zeros.
    template <bool Store, class T, class Context>
    inline __device__ void copy_constrained_factors(
        Context& context, const AbaFactorLayout<T>& layout, T* kept, int env)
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
                        value = column < dimension ? context.articulated_D_factor(body, row, column)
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
        T* mu = constrained_kept_mu(layout, kept);
        if constexpr (Store) {
            mu[env] = context.constraint_mu;
        } else {
            context.constraint_mu = mu[env];
        }
    }

    // ---- host helpers ----

    template <class T>
    inline void require_constrained_contacts(
        const DeviceModel<T>& model, Batch<T>& batch, const char* name)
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

    template <class T>
    inline void validate_constrained_settings(const ConstraintSettings<T>& settings)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::validate_constraint_settings(settings);
#else
        (void)settings;
#endif
    }

    // The batch-layout matrices: J in the frames, the frames' transforms, the
    // residual's derivatives and two n x n matrices, and M (CRBA at the batch's q).
    template <class T> struct ConstraintMatrices
    {
        T *Jc, *frames, *R2q, *R2v, *D0, *D1;
        const T* M;
    };

    template <class T>
    inline ConstraintMatrices<T> prepare_constraint_matrices(
        const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream, bool compute)
    {
        const std::size_t B = static_cast<std::size_t>(batch.batch_size());
        const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
        const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
        const std::size_t count = static_cast<std::size_t>(batch.contact_count());
        T* base
            = batch.ensure_constraint_matrices_storage(B * (3 * K * N + 12 * count + 2 * N * N));
        ConstraintMatrices<T> result { };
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

    // Dense scratch only (no CRBA and no batch-layout Jc/frames): used when the
    // direct backward loads kept dense factors straight into each robot's scratch.
    template <class T> inline void prepare_constraint_dense_only(Batch<T>& batch)
    {
        const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
        const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
        const std::size_t count = static_cast<std::size_t>(batch.contact_count());
        batch.ensure_constraint_dense_storage(
            articulus::detail::constraint_dense_size<T>(
                static_cast<int>(N), static_cast<int>(K), static_cast<int>(count))
            + 2 * N + 2 * K);
    }

    template <class T>
    inline void attach_constraint_matrices(
        ConstraintArguments<T>& arguments, const ConstraintMatrices<T>& m)
    {
        arguments.M = m.M;
        arguments.Jc = m.Jc;
        arguments.frames = m.frames;
    }

    // Internal solver launchers, explicitly instantiated across the split
    // constrained_dynamics TUs.
    template <ConstraintOperation Kind, class T>
    void launch_constrained_recursive(const DeviceModel<T>& model, Batch<T>& batch, const T* v,
        const ConstraintArguments<T>& arguments, cudaStream_t stream, const char* name);

    template <ConstraintOperation Kind, class T>
    void launch_constrained_recursive_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        ConstraintArguments<T> arguments, cudaStream_t stream, const char* name);

    template <ConstraintOperation Kind, class T>
    void launch_constrained_direct(const DeviceModel<T>& model, Batch<T>& batch, const T* v,
        const ConstraintArguments<T>& arguments, cudaStream_t stream, const char* name);

} // namespace articulus::cuda::detail
