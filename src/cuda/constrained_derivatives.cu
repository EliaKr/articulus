#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>

#include <articulus/algorithm/detail/core/constrained_aba_derivatives.hpp>

#include "detail/constrained_common.hpp"

namespace articulus::cuda
{

    namespace
    {

        namespace core = articulus::detail::algorithm_core;
        namespace dense = articulus::detail;

        // The dense derivatives: the residual's at (v, a) and the maps, then each robot's
        // closed-form solves in its frames.
        template <class T, bool HasMimic>
        __global__ void dense_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, detail::ConstraintArguments<T> arguments)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            const std::size_t N = static_cast<std::size_t>(nv), K = static_cast<std::size_t>(m);
            auto context = detail::make_constraint_context<T, HasMimic>(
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
            detail::constraint_frame_pass(context, arguments, env, nv, m, false);
            T* vectors = nullptr;
            auto direct = detail::constraint_robot_direct(
                model, workspace, arguments, env, nv, m, true, vectors);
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
            if (arguments.outputs[3] != nullptr && dense::direct_singular(direct)) {
                const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
                detail::constraint_gather(arguments.lambda, K, B, env, vectors);
                T* u_local = vectors + K;
                dense::direct_multiplier_lift(direct, vectors, u_local);
                T* u_vec = detail::constraint_vector_of(workspace, nv, 0);
                detail::constraint_scatter(u_vec, N, B, env, u_local, false);
                for (std::size_t i = 0; i < K * N; ++i) {
                    arguments.R2q[robot + i] = T(0);
                }
                core::redundant_multiplier_local_derivatives(
                    context, u_vec, arguments.lambda, arguments.R2q);
                T* row_major = scratch.solve.r;
                for (std::size_t row = 0; row < K; ++row) {
                    for (std::size_t col = 0; col < N; ++col) {
                        row_major[row * N + col] = arguments.R2q[robot + col * K + row];
                    }
                }
                T* dst = arguments.outputs[3] + robot;
                dense::direct_combine_range_and_nullspace(direct, dst, row_major, nv);
            }
        }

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
            const T* a, const T* forces, T* saved_coordinates, T* saved_forces, cudaStream_t stream)
        {
            const std::size_t B = static_cast<std::size_t>(batch.batch_size());
            const std::size_t N = static_cast<std::size_t>(batch.model_view().nv);
            const std::size_t K = static_cast<std::size_t>(batch.contact_force_dimension());
            T* saved_v = saved_coordinates;
            T* saved_a = saved_v + N * B;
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
        const auto m = detail::prepare_constraint_matrices(model, batch, stream, true);
        // The saved state goes to constraint_vectors (v, a) and constraint_values (forces).
        T* saved_coordinates = batch.workspace_view().constraint_vectors;
        T* saved_forces = batch.workspace_view().constraint_values;
        rnea_derivatives_at(
            model, batch, batch.v_data(), a, lambda, saved_coordinates, saved_forces, stream);
        copy(m.D0, batch.dtau_dq_device(), N * N * B, stream);
        copy(m.D1, batch.dtau_dv_device(), N * N * B, stream);
        detail::ConstraintAccess<T>::prepare(batch, false);
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.a = a;
        arguments.lambda = lambda;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        detail::attach_constraint_matrices(arguments, m);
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
            detail::ConstraintAccess<T>::threads(batch, detail::constraint_dense_derivatives),
            stream, "CUDA constrained_aba_derivatives", batch.model_view(), batch.workspace_view(),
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
        const auto m = detail::prepare_constraint_matrices(model, batch, stream, true);
        // jump = v_plus - v and w = v_plus + e v, then R1 = RNEA at rest without gravity, with the
        // jump and the impulses. Keep coordinate scratch (jump, w, zero, saved_v, saved_a) in
        // constraint_vectors (capacity 12*N*B) and saved contact forces in constraint_values
        // (capacity 5*K*B) so they never overflow or overlap regardless of N vs K.
        T* vectors = batch.workspace_view().constraint_vectors;
        T* jump = vectors;
        T* w = jump + N * B;
        T* zero = w + N * B;
        T* saved_coordinates = zero + N * B;
        T* saved_forces = batch.workspace_view().constraint_values;
        combine(jump, v_plus, T(-1), batch.v_data(), N * B, stream);
        combine(w, v_plus, restitution, batch.v_data(), N * B, stream);
        detail::check(
            cudaMemsetAsync(zero, 0, N * B * sizeof(T), stream), "cudaMemsetAsync constraint zero");
        rnea_derivatives_at<true>(
            model, batch, zero, jump, impulse, saved_coordinates, saved_forces, stream);
        copy(m.D0, batch.dtau_dq_device(), N * N * B, stream);
        detail::ConstraintAccess<T>::prepare(batch, false);
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.impulse = true;
        arguments.restitution = restitution;
        arguments.a = w;
        arguments.lambda = impulse;
        detail::attach_constraint_matrices(arguments, m);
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
            detail::ConstraintAccess<T>::threads(batch, detail::constraint_dense_derivatives),
            stream, "CUDA impulse_dynamics_derivatives", batch.model_view(), batch.workspace_view(),
            batch.q_data(), static_cast<const T*>(zero), arguments);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

#define ARTICULUS_CONSTRAINED_DERIVATIVE_INSTANTIATIONS(T)                                         \
    template void constrained_aba_derivatives<T>(const DeviceModel<T>&, Batch<T>&,                 \
        const ConstraintSettings<T>&, T*, T*, T*, T*, T*, T*, T*, T*, const T*, cudaStream_t);     \
    template void impulse_dynamics_derivatives<T>(const DeviceModel<T>&, Batch<T>&, T,             \
        const ConstraintSettings<T>&, T*, T*, T*, T*, T*, T*, cudaStream_t);

    ARTICULUS_CONSTRAINED_DERIVATIVE_INSTANTIATIONS(float)
    ARTICULUS_CONSTRAINED_DERIVATIVE_INSTANTIATIONS(double)
#undef ARTICULUS_CONSTRAINED_DERIVATIVE_INSTANTIATIONS

} // namespace articulus::cuda
