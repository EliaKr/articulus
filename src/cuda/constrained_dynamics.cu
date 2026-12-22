#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>

#include "detail/constrained_common.hpp"

#include <stdexcept>

namespace articulus::cuda
{

    namespace detail
    {

        // dst[(robot * count + j) * dims + i] = src[robot * dims + i]: each robot's row, count
        // times (the primal of a tangent group's rows).
        template <class T>
        __global__ void repeat_rows_kernel(
            const T* src, T* dst, std::size_t total, int dims, int count)
        {
            const std::size_t index
                = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= total) {
                return;
            }
            const std::size_t row = index / static_cast<std::size_t>(dims);
            const std::size_t robot = row / static_cast<std::size_t>(count);
            dst[index] = src[robot * dims + index % static_cast<std::size_t>(dims)];
        }

        template <class T>
        void repeat_rows(const T* src, T* dst, int robots, int dims, int count, cudaStream_t stream)
        {
            const std::size_t total = static_cast<std::size_t>(robots) * count * dims;
            if (total == 0) {
                return;
            }
            constexpr int block = 256;
            const auto blocks = static_cast<unsigned>((total + block - 1) / block);
            repeat_rows_kernel<T><<<blocks, block, 0, stream>>>(src, dst, total, dims, count);
            check(cudaGetLastError(), "CUDA repeat rows kernel launch");
        }

    } // namespace detail

    namespace
    {

        namespace core = articulus::detail::algorithm_core;
        namespace dense = articulus::detail;

        // The frames and J of every robot at q, with `delassus` its Delassus matrix into
        // arguments.outputs[0] (`G[(env * m + column) * m + row]`) plus damping.
        template <class T, bool HasMimic>
        __global__ void maps_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            detail::ConstraintArguments<T> arguments, bool delassus)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size
                || (arguments.only_if != nullptr && *arguments.only_if == 0)) {
                return;
            }
            const int nv = model.nv;
            const int m = workspace.contact_set.force_dimension;
            auto context = detail::make_constraint_context<T, HasMimic>(
                model, workspace, q, env, nullptr, nullptr, nullptr, nullptr);
            core::contact_world_transforms(context);
            detail::constraint_frame_pass(context, arguments, env, nv, m);
            if (!delassus) {
                return;
            }
            T* vectors = nullptr;
            auto direct = detail::constraint_robot_direct(
                model, workspace, arguments, env, nv, m, false, vectors);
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

    } // namespace

    template <class T>
    void constrained_aba(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references,
        cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA constrained_aba");
        detail::validate_constrained_settings(settings);
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.tau = batch.tau_data();
        arguments.a = a;
        arguments.lambda = lambda;
        arguments.references = references;
        arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
        if (settings.solver == ConstraintSolver::Direct) {
            detail::attach_constraint_matrices(
                arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
            detail::launch_constrained_direct<detail::constraint_dynamics>(
                model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba (direct)");
        } else {
            detail::launch_constrained_recursive<detail::constraint_dynamics>(
                model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references, cudaStream_t stream)
    {
        constrained_aba_jvp(model, batch, settings,
            TangentGroup<T> { 1, batch.dq_data(), batch.dv_data(), batch.dtau_data() }, a, lambda,
            da, dlambda, references, stream);
    }

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const ParameterTangents<T>& param_tangents, T* a,
        T* lambda, T* da, T* dlambda, const T* references, cudaStream_t stream)
    {
        TangentGroup<T> tangents { 1, batch.dq_data(), batch.dv_data(), batch.dtau_data() };
        tangents.parameters = param_tangents;
        constrained_aba_jvp(
            model, batch, settings, tangents, a, lambda, da, dlambda, references, stream);
    }

    template <class T>
    void constrained_aba_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const TangentGroup<T>& tangents, T* a, T* lambda,
        T* da, T* dlambda, const T* references, cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA constrained_aba_jvp");
        detail::validate_constrained_settings(settings);
        if (tangents.count < 1) {
            throw std::invalid_argument("CUDA constrained_aba_jvp: the tangent count must be >= 1");
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!tangents.parameters.empty()) {
            detail::validate_cuda_parameter_tangents(batch.model_view(), tangents.parameters);
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.dtau = tangents.dtau;
        arguments.da = da;
        arguments.dlambda = dlambda;
        arguments.param_tangents = tangents.parameters;
        if (tangents.count == 1) {
            detail::ConstraintAccess<T>::prepare(batch, false);
            arguments.tau = batch.tau_data();
            arguments.a = a;
            arguments.lambda = lambda;
            arguments.references = references;
            arguments.external_forces = detail::ConstraintAccess<T>::external_forces(batch);
            arguments.external_force_tangents = tangents.d_external_forces != nullptr
                ? tangents.d_external_forces
                : detail::ConstraintAccess<T>::external_force_tangents(batch);
            if (settings.solver == ConstraintSolver::Direct) {
                detail::attach_constraint_matrices(
                    arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
                detail::launch_constrained_direct<detail::constraint_dynamics_jvp>(model, batch,
                    batch.v_data(), arguments, stream, "CUDA constrained_aba_jvp (direct)");
            } else {
                detail::launch_constrained_recursive<detail::constraint_dynamics_jvp>(
                    model, batch, batch.v_data(), arguments, stream, "CUDA constrained_aba_jvp");
            }
            detail::ConstraintAccess<T>::invalidate(batch);
            return;
        }
        // The primal once per robot, keeping its factors (and mu) and a; then one tangent per row
        // of the tangent batch, on the factors of its robot.
        const bool direct = settings.solver == ConstraintSolver::Direct;
        const int count = tangents.count;
        const int robots = batch.batch_size();
        const int nv = batch.nv();
        const int m = batch.contact_force_dimension();
        Batch<T>& tangent = batch.tangent_batch(count);
        detail::AbaFactorLayout<T> layout { };
        articulus::detail::DirectFactorLayout<T> direct_layout { };
        std::size_t kept_entries = 0;
        if (direct) {
            direct_layout = detail::direct_factor_layout(model, batch);
            kept_entries = direct_layout.entries();
        } else {
            layout = detail::aba_factor_layout(batch);
            kept_entries = layout.entries() + static_cast<std::size_t>(robots);
        }
        T* kept = tangent.scratch_device(detail::tangent_group_kept_slot, kept_entries);
        detail::constrained_aba_keep_factors(
            model, batch, settings, a, lambda, references, kept, stream);
        const std::size_t rows = static_cast<std::size_t>(robots) * count;
        T* a_rows = tangent.scratch_device(detail::tangent_group_a_slot, rows * nv);
        T* lambda_rows = tangent.scratch_device(detail::tangent_group_lambda_slot, rows * m);
        detail::repeat_rows(batch.q_data(), tangent.q_data(), robots, batch.nq(), count, stream);
        detail::repeat_rows(batch.v_data(), tangent.v_data(), robots, nv, count, stream);
        detail::repeat_rows(static_cast<const T*>(a), a_rows, robots, nv, count, stream);
        detail::repeat_rows(static_cast<const T*>(lambda), lambda_rows, robots, m, count, stream);
        T* reference_rows = nullptr;
        if (references != nullptr) {
            const int dims = 7 * batch.contact_count();
            reference_rows
                = tangent.scratch_device(detail::tangent_group_references_slot, rows * dims);
            detail::repeat_rows(references, reference_rows, robots, dims, count, stream);
        }
        const T* ext_primal = detail::ConstraintAccess<T>::external_forces(batch);
        T* ext_rows = nullptr;
        if (ext_primal != nullptr) {
            const int dims = 6 * batch.model_view().njoints;
            ext_rows = tangent.tangent_row_scratch(rows * static_cast<std::size_t>(dims));
            detail::repeat_rows(ext_primal, ext_rows, robots, dims, count, stream);
        }
        detail::ConstraintAccess<T>::prepare(tangent, false);
        arguments.a = a_rows;
        arguments.lambda = lambda_rows;
        arguments.references = reference_rows;
        arguments.external_forces = ext_rows;
        arguments.external_force_tangents = tangents.d_external_forces;
        arguments.kept = kept;
        arguments.kept_group = count;
        if (direct) {
            detail::prepare_constraint_dense_only(tangent);
            arguments.direct_layout = direct_layout;
            detail::launch_constrained_direct<detail::constraint_dynamics_direct_jvp_kept>(model,
                tangent, tangent.v_data(), arguments, stream,
                "CUDA constrained_aba_jvp (direct tangent group)");
        } else {
            arguments.layout = layout;
            detail::launch_constrained_recursive<detail::constraint_dynamics_jvp_kept>(model,
                tangent, tangent.v_data(), arguments, stream,
                "CUDA constrained_aba_jvp (tangent group)");
        }
        detail::ConstraintAccess<T>::invalidate(tangent);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void constrained_aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references, cudaStream_t stream)
    {
        constrained_aba_vjp(model, batch, settings, a_bar, lambda_bar, a, lambda, q_bar, v_bar,
            tau_bar, ParameterCotangents<T> { }, references, stream);
    }

    template <class T>
    void constrained_aba_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, ParameterCotangents<T> param_cotangents,
        const T* references, cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA constrained_aba_vjp");
        detail::validate_constrained_settings(settings);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!param_cotangents.empty()) {
            detail::validate_cuda_parameter_cotangents(batch.model_view(), param_cotangents);
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, true);
        const auto mv = batch.model_view();
        detail::zero_cuda_parameter_cotangents(
            param_cotangents, batch.batch_size(), mv.njoints, mv.nv, stream);
        detail::ConstraintArguments<T> arguments;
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
        arguments.param_cotangents = param_cotangents;
        if (settings.solver == ConstraintSolver::Direct) {
            detail::attach_constraint_matrices(
                arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
            detail::launch_constrained_direct<detail::constraint_dynamics_vjp>(model, batch,
                batch.v_data(), arguments, stream, "CUDA constrained_aba_vjp (direct)");
        } else {
            detail::launch_constrained_recursive_vjp<detail::constraint_dynamics_vjp>(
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
            require_constrained_contacts(model, batch, "CUDA constrained_aba (kept factors)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, false);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.tau = batch.tau_data();
            arguments.a = a;
            arguments.lambda = lambda;
            arguments.references = references;
            arguments.external_forces = ConstraintAccess<T>::external_forces(batch);
            arguments.kept = kept;
            if (settings.solver == ConstraintSolver::Direct) {
                arguments.direct_layout = direct_factor_layout(model, batch);
                attach_constraint_matrices(
                    arguments, prepare_constraint_matrices(model, batch, stream, true));
                launch_constrained_direct<constraint_dynamics_direct_keep>(model, batch,
                    batch.v_data(), arguments, stream,
                    "CUDA constrained_aba (direct kept factors)");
            } else {
                arguments.layout = aba_factor_layout(batch);
                launch_constrained_recursive<constraint_dynamics_keep>(model, batch, batch.v_data(),
                    arguments, stream, "CUDA constrained_aba (kept factors)");
            }
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void constrained_aba_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar,
            const T* lambda, T* q_bar, T* v_bar, T* tau_bar, const T* references, const T* kept,
            cudaStream_t stream)
        {
            require_constrained_contacts(model, batch, "CUDA constrained_aba_vjp (kept factors)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.tau = batch.tau_data();
            arguments.a_bar = a_bar;
            arguments.lambda_bar = lambda_bar;
            // Only the factor loads read through kept, and only the forward writes a and lambda.
            arguments.kept = const_cast<T*>(kept);
            arguments.lambda = const_cast<T*>(lambda);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.tau_bar = tau_bar;
            arguments.references = references;
            arguments.external_forces = ConstraintAccess<T>::external_forces(batch);
            if (settings.solver == ConstraintSolver::Direct) {
                prepare_constraint_dense_only(batch);
                arguments.direct_layout = direct_factor_layout(model, batch);
                arguments.a = arguments.direct_layout.a(arguments.kept);
                launch_constrained_direct<constraint_dynamics_direct_vjp_kept>(model, batch,
                    batch.v_data(), arguments, stream,
                    "CUDA constrained_aba_vjp (direct kept factors)");
            } else {
                arguments.layout = aba_factor_layout(batch);
                arguments.a = arguments.layout.a(arguments.kept);
                launch_constrained_recursive_vjp<constraint_dynamics_vjp_kept>(
                    model, batch, arguments, stream, "CUDA constrained_aba_vjp (kept factors)");
            }
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void impulse_dynamics_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
            T restitution, const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* kept,
            cudaStream_t stream)
        {
            require_constrained_contacts(model, batch, "CUDA impulse_dynamics (kept factors)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, false);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.restitution = restitution;
            arguments.a = v_plus;
            arguments.lambda = impulse;
            arguments.kept = kept;
            if (settings.solver == ConstraintSolver::Direct) {
                arguments.direct_layout = direct_factor_layout(model, batch);
                attach_constraint_matrices(
                    arguments, prepare_constraint_matrices(model, batch, stream, true));
                launch_constrained_direct<constraint_impulses_direct_keep>(model, batch,
                    batch.v_data(), arguments, stream,
                    "CUDA impulse_dynamics (direct kept factors)");
            } else {
                arguments.layout = aba_factor_layout(batch);
                launch_constrained_recursive<constraint_impulses_keep>(model, batch, batch.v_data(),
                    arguments, stream, "CUDA impulse_dynamics (kept factors)");
            }
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void impulse_dynamics_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
            T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
            const T* impulse_bar, const T* impulse, T* q_bar, T* v_bar, const T* kept,
            cudaStream_t stream)
        {
            require_constrained_contacts(model, batch, "CUDA impulse_dynamics_vjp (kept factors)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.restitution = restitution;
            arguments.a_bar = v_plus_bar;
            arguments.lambda_bar = impulse_bar;
            // The kept array is only read: the jump and the factors.
            arguments.kept = const_cast<T*>(kept);
            arguments.lambda = const_cast<T*>(impulse);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            if (settings.solver == ConstraintSolver::Direct) {
                prepare_constraint_dense_only(batch);
                arguments.direct_layout = direct_factor_layout(model, batch);
                arguments.a = arguments.direct_layout.a(arguments.kept);
                launch_constrained_direct<constraint_impulses_direct_vjp_kept>(model, batch,
                    batch.v_data(), arguments, stream,
                    "CUDA impulse_dynamics_vjp (direct kept factors)");
            } else {
                arguments.layout = aba_factor_layout(batch);
                arguments.a = arguments.layout.a(arguments.kept);
                launch_constrained_recursive_vjp<constraint_impulses_vjp_kept>(
                    model, batch, arguments, stream, "CUDA impulse_dynamics_vjp (kept factors)");
            }
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void direct_constrained_aba_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, const T* a,
            const T* lambda, T* q_bar, T* v_bar, T* tau_bar, const T* references,
            cudaStream_t stream)
        {
            require_constrained_contacts(
                model, batch, "CUDA constrained_aba_vjp (direct from solution)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.tau = batch.tau_data();
            arguments.a_bar = a_bar;
            arguments.lambda_bar = lambda_bar;
            arguments.a = const_cast<T*>(a);
            arguments.lambda = const_cast<T*>(lambda);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            arguments.tau_bar = tau_bar;
            arguments.references = references;
            arguments.external_forces = ConstraintAccess<T>::external_forces(batch);
            attach_constraint_matrices(
                arguments, prepare_constraint_matrices(model, batch, stream, true));
            launch_constrained_direct<constraint_dynamics_vjp_solution>(model, batch,
                batch.v_data(), arguments, stream, "CUDA constrained_aba_vjp (direct solution)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template <class T>
        void direct_impulse_dynamics_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
            T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
            const T* impulse_bar, const T* v_plus, const T* impulse, T* q_bar, T* v_bar,
            cudaStream_t stream)
        {
            require_constrained_contacts(
                model, batch, "CUDA impulse_dynamics_vjp (direct from solution)");
            validate_constrained_settings(settings);
            if (batch.batch_size() == 0) {
                return;
            }
            ConstraintAccess<T>::prepare(batch, true);
            ConstraintArguments<T> arguments;
            arguments.settings = settings;
            arguments.restitution = restitution;
            arguments.a_bar = v_plus_bar;
            arguments.lambda_bar = impulse_bar;
            arguments.a = const_cast<T*>(v_plus);
            arguments.lambda = const_cast<T*>(impulse);
            arguments.q_bar = q_bar;
            arguments.v_bar = v_bar;
            attach_constraint_matrices(
                arguments, prepare_constraint_matrices(model, batch, stream, true));
            launch_constrained_direct<constraint_impulses_vjp_solution>(model, batch,
                batch.v_data(), arguments, stream, "CUDA impulse_dynamics_vjp (direct solution)");
            ConstraintAccess<T>::invalidate(batch);
        }

        template void direct_constrained_aba_vjp_from_solution<float>(const DeviceModel<float>&,
            Batch<float>&, const ConstraintSettings<float>&, const float*, const float*,
            const float*, const float*, float*, float*, float*, const float*, cudaStream_t);
        template void direct_constrained_aba_vjp_from_solution<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, const double*, const double*,
            const double*, const double*, double*, double*, double*, const double*, cudaStream_t);
        template void direct_impulse_dynamics_vjp_from_solution<float>(const DeviceModel<float>&,
            Batch<float>&, float, const ConstraintSettings<float>&, const float*, const float*,
            const float*, const float*, float*, float*, cudaStream_t);
        template void direct_impulse_dynamics_vjp_from_solution<double>(const DeviceModel<double>&,
            Batch<double>&, double, const ConstraintSettings<double>&, const double*, const double*,
            const double*, const double*, double*, double*, cudaStream_t);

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
        detail::require_constrained_contacts(model, batch, "CUDA impulse_dynamics");
        detail::validate_constrained_settings(settings);
        articulus::detail::require_restitution(restitution, "CUDA impulse_dynamics: restitution");
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.a = v_plus;
        arguments.lambda = impulse;
        if (settings.solver == ConstraintSolver::Direct) {
            detail::attach_constraint_matrices(
                arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
            detail::launch_constrained_direct<detail::constraint_impulses>(
                model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics (direct)");
        } else {
            detail::launch_constrained_recursive<detail::constraint_impulses>(
                model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse,
        cudaStream_t stream)
    {
        impulse_dynamics_jvp(model, batch, restitution, settings,
            TangentGroup<T>(1).with_dq(batch.dq_data()).with_dv(batch.dv_data()), v_plus, impulse,
            dv_plus, dimpulse, stream);
    }

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const ParameterTangents<T>& param_tangents,
        T* v_plus, T* impulse, T* dv_plus, T* dimpulse, cudaStream_t stream)
    {
        TangentGroup<T> tangents
            = TangentGroup<T>(1).with_dq(batch.dq_data()).with_dv(batch.dv_data());
        tangents.parameters = param_tangents;
        impulse_dynamics_jvp(model, batch, restitution, settings, tangents, v_plus, impulse,
            dv_plus, dimpulse, stream);
    }

    template <class T>
    void impulse_dynamics_jvp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const TangentGroup<T>& tangents, T* v_plus,
        T* impulse, T* dv_plus, T* dimpulse, cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA impulse_dynamics_jvp");
        detail::validate_constrained_settings(settings);
        articulus::detail::require_restitution(
            restitution, "CUDA impulse_dynamics_jvp: restitution");
        if (tangents.count < 1) {
            throw std::invalid_argument(
                "CUDA impulse_dynamics_jvp: the tangent count must be >= 1");
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!tangents.parameters.empty()) {
            detail::validate_cuda_parameter_tangents(
                batch.model_view(), tangents.parameters, false);
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.da = dv_plus;
        arguments.dlambda = dimpulse;
        arguments.param_tangents = tangents.parameters;
        if (tangents.count == 1) {
            detail::ConstraintAccess<T>::prepare(batch, false);
            arguments.a = v_plus;
            arguments.lambda = impulse;
            if (settings.solver == ConstraintSolver::Direct) {
                detail::attach_constraint_matrices(
                    arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
                detail::launch_constrained_direct<detail::constraint_impulses_jvp>(model, batch,
                    batch.v_data(), arguments, stream, "CUDA impulse_dynamics_jvp (direct)");
            } else {
                detail::launch_constrained_recursive<detail::constraint_impulses_jvp>(
                    model, batch, batch.v_data(), arguments, stream, "CUDA impulse_dynamics_jvp");
            }
            detail::ConstraintAccess<T>::invalidate(batch);
            return;
        }
        const bool direct = settings.solver == ConstraintSolver::Direct;
        const int count = tangents.count;
        const int robots = batch.batch_size();
        const int nv = batch.nv();
        const int m = batch.contact_force_dimension();
        Batch<T>& tangent = batch.tangent_batch(count);
        detail::AbaFactorLayout<T> layout { };
        articulus::detail::DirectFactorLayout<T> direct_layout { };
        std::size_t kept_entries = 0;
        if (direct) {
            direct_layout = detail::direct_factor_layout(model, batch);
            kept_entries = direct_layout.entries();
        } else {
            layout = detail::aba_factor_layout(batch);
            kept_entries = layout.entries() + static_cast<std::size_t>(robots);
        }
        T* kept = tangent.scratch_device(detail::tangent_group_kept_slot, kept_entries);
        detail::impulse_dynamics_keep_factors(
            model, batch, restitution, settings, v_plus, impulse, kept, stream);
        const std::size_t rows = static_cast<std::size_t>(robots) * count;
        T* jump_rows = tangent.scratch_device(detail::tangent_group_a_slot, rows * nv);
        T* impulse_rows = tangent.scratch_device(detail::tangent_group_lambda_slot, rows * m);
        const T* kept_jump = direct ? direct_layout.a(kept) : layout.a(kept);
        detail::repeat_rows(batch.q_data(), tangent.q_data(), robots, batch.nq(), count, stream);
        detail::repeat_rows(batch.v_data(), tangent.v_data(), robots, nv, count, stream);
        detail::repeat_rows(kept_jump, jump_rows, robots, nv, count, stream);
        detail::repeat_rows(static_cast<const T*>(impulse), impulse_rows, robots, m, count, stream);
        detail::ConstraintAccess<T>::prepare(tangent, false);
        arguments.a = jump_rows;
        arguments.lambda = impulse_rows;
        arguments.kept = kept;
        arguments.kept_group = count;
        if (direct) {
            detail::prepare_constraint_dense_only(tangent);
            arguments.direct_layout = direct_layout;
            detail::launch_constrained_direct<detail::constraint_impulses_direct_jvp_kept>(model,
                tangent, tangent.v_data(), arguments, stream,
                "CUDA impulse_dynamics_jvp (direct tangent group)");
        } else {
            arguments.layout = layout;
            detail::launch_constrained_recursive<detail::constraint_impulses_jvp_kept>(model,
                tangent, tangent.v_data(), arguments, stream,
                "CUDA impulse_dynamics_jvp (tangent group)");
        }
        detail::ConstraintAccess<T>::invalidate(tangent);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void impulse_dynamics_vjp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const T* v_plus_bar, const T* impulse_bar, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, cudaStream_t stream)
    {
        impulse_dynamics_vjp(model, batch, restitution, settings, v_plus_bar, impulse_bar, v_plus,
            impulse, q_bar, v_bar, ParameterCotangents<T> { }, stream);
    }

    template <class T>
    void impulse_dynamics_vjp(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, const T* v_plus_bar, const T* impulse_bar, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, ParameterCotangents<T> param_cotangents,
        cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA impulse_dynamics_vjp");
        detail::validate_constrained_settings(settings);
        articulus::detail::require_restitution(
            restitution, "CUDA impulse_dynamics_vjp: restitution");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!param_cotangents.empty()) {
            detail::validate_cuda_parameter_cotangents(batch.model_view(), param_cotangents, false);
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, true);
        const auto mv = batch.model_view();
        detail::zero_cuda_parameter_cotangents(
            param_cotangents, batch.batch_size(), mv.njoints, mv.nv, stream);
        detail::ConstraintArguments<T> arguments;
        arguments.settings = settings;
        arguments.restitution = restitution;
        arguments.a_bar = v_plus_bar;
        arguments.lambda_bar = impulse_bar;
        arguments.a = v_plus;
        arguments.lambda = impulse;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.param_cotangents = param_cotangents;
        if (settings.solver == ConstraintSolver::Direct) {
            detail::attach_constraint_matrices(
                arguments, detail::prepare_constraint_matrices(model, batch, stream, true));
            detail::launch_constrained_direct<detail::constraint_impulses_vjp>(model, batch,
                batch.v_data(), arguments, stream, "CUDA impulse_dynamics_vjp (direct)");
        } else {
            detail::launch_constrained_recursive_vjp<detail::constraint_impulses_vjp>(
                model, batch, arguments, stream, "CUDA impulse_dynamics_vjp");
        }
        detail::ConstraintAccess<T>::invalidate(batch);
    }

    template <class T>
    void delassus(
        const DeviceModel<T>& model, Batch<T>& batch, T* G, T damping, cudaStream_t stream)
    {
        detail::require_constrained_contacts(model, batch, "CUDA delassus");
        if (batch.batch_size() == 0) {
            return;
        }
        detail::ConstraintAccess<T>::prepare(batch, false);
        const auto m = detail::prepare_constraint_matrices(model, batch, stream, true);
        detail::ConstraintArguments<T> arguments;
        detail::attach_constraint_matrices(arguments, m);
        arguments.damping = damping;
        arguments.outputs[0] = G;
        const bool mimic = batch.model_view().nmimic > 0;
        const auto maps = mimic ? maps_kernel<T, true> : maps_kernel<T, false>;
        detail::launch_kernel(batch, maps,
            detail::ConstraintAccess<T>::threads(batch, detail::constraint_delassus_matrix), stream,
            "CUDA delassus", batch.model_view(), batch.workspace_view(), batch.q_data(), arguments,
            true);
        detail::ConstraintAccess<T>::invalidate(batch);
    }

#define ARTICULUS_CONSTRAINED_INSTANTIATIONS(T)                                                    \
    template void constrained_aba<T>(const DeviceModel<T>&, Batch<T>&,                             \
        const ConstraintSettings<T>&, T*, T*, const T*, cudaStream_t);                             \
    template void constrained_aba_jvp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, T*, T*, T*, T*, const T*, cudaStream_t);                     \
    template void constrained_aba_jvp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, const ParameterTangents<T>&, T*, T*, T*, T*, const T*,       \
        cudaStream_t);                                                                             \
    template void constrained_aba_jvp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, const TangentGroup<T>&, T*, T*, T*, T*, const T*,            \
        cudaStream_t);                                                                             \
    template void constrained_aba_vjp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, T*, const T*,            \
        cudaStream_t);                                                                             \
    template void constrained_aba_vjp<T>(const DeviceModel<T>&, Batch<T>&,                         \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, T*,                      \
        ParameterCotangents<T>, const T*, cudaStream_t);                                           \
    template void impulse_dynamics<T>(                                                             \
        const DeviceModel<T>&, Batch<T>&, T, const ConstraintSettings<T>&, T*, T*, cudaStream_t);  \
    template void impulse_dynamics_jvp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, T*, T*, T*, T*, cudaStream_t);                               \
    template void impulse_dynamics_jvp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, const ParameterTangents<T>&, T*, T*, T*, T*, cudaStream_t);  \
    template void impulse_dynamics_jvp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, const TangentGroup<T>&, T*, T*, T*, T*, cudaStream_t);       \
    template void impulse_dynamics_vjp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, cudaStream_t);           \
    template void impulse_dynamics_vjp<T>(const DeviceModel<T>&, Batch<T>&, T,                     \
        const ConstraintSettings<T>&, const T*, const T*, T*, T*, T*, T*, ParameterCotangents<T>,  \
        cudaStream_t);                                                                             \
    template void delassus<T>(const DeviceModel<T>&, Batch<T>&, T*, T, cudaStream_t);

    template void detail::repeat_rows<float>(const float*, float*, int, int, int, cudaStream_t);
    template void detail::repeat_rows<double>(const double*, double*, int, int, int, cudaStream_t);

    ARTICULUS_CONSTRAINED_INSTANTIATIONS(float)
    ARTICULUS_CONSTRAINED_INSTANTIATIONS(double)
#undef ARTICULUS_CONSTRAINED_INSTANTIATIONS

} // namespace articulus::cuda
