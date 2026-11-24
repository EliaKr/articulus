#include <articulus/algorithm/cuda/detail/aba_factors.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>

#include "detail/block_scratch.hpp"
#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace
    {

        // The dynamics context with only the factors (and the factor accessors' own reset) in the
        // kept array.
        template <class T, bool HasMimic, bool PrecomputedInertia>
        struct KeptFactorsContext : detail::DynamicsContext<T, HasMimic, PrecomputedInertia>
        {
            using Base = detail::DynamicsContext<T, HasMimic, PrecomputedInertia>;

            detail::AbaFactorLayout<T> layout { };
            T* kept { nullptr };

            __device__ std::size_t entry(std::size_t index) const
            {
                return index * static_cast<std::size_t>(layout.batch) + this->environment;
            }

            // A joint's coordinates are v_index .. v_index + dimension; its U columns and D rows
            // are kept per coordinate.
            __device__ std::size_t coordinate(int body, int index) const
            {
                return static_cast<std::size_t>(this->model.v_index[body] + index);
            }

            __device__ SpatialForce<T>& articulated_U(int body, int column)
            {
                return layout.U(kept)[entry(coordinate(body, column))];
            }

            __device__ void set_articulated_U(int body, int column, const SpatialForce<T>& value)
            {
                articulated_U(body, column) = value;
            }

            __device__ T articulated_D_factor(int body, int row, int column) const
            {
                return layout.D_factor(kept)[entry(coordinate(body, row) * 6 + column)];
            }

            __device__ void set_articulated_D_factor(int body, int row, int column, T value)
            {
                layout.D_factor(kept)[entry(coordinate(body, row) * 6 + column)] = value;
            }

            __device__ T articulated_D_inverse_scalar(int body) const
            {
                return layout.D_inverse_scalar(kept)[entry(static_cast<std::size_t>(body))];
            }

            __device__ void set_articulated_D_inverse_scalar(int body, T value)
            {
                layout.D_inverse_scalar(kept)[entry(static_cast<std::size_t>(body))] = value;
            }

            // The base's reset_aba_joint, through the accessors above; it also clears the D rows'
            // columns past the joint's dimension, which the factor leaves unwritten.
            __device__ void reset_aba_joint(int body)
            {
                const int dimension = this->joint_dimension(body);
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < 6; ++column) {
                        set_articulated_D_factor(body, row, column, T(0));
                    }
                    set_articulated_U(body, row, SpatialForce<T> { });
                    this->set_articulated_u(body, row, T(0));
                }
                set_articulated_D_inverse_scalar(body, T(0));
            }

            __device__ SpatialForce<T>* mimic_ub() const
            {
                return layout.mimic_forces(kept)
                    + static_cast<std::size_t>(this->environment) * 2 * layout.k;
            }

            __device__ SpatialForce<T>* mimic_ustar() const { return mimic_ub() + layout.k; }

            __device__ T* mimic_dstar() const
            {
                return layout.mimic_dstar(kept)
                    + static_cast<std::size_t>(this->environment) * layout.k2;
            }
        };

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            return SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) };
        }

        // BlockScratch: the per-body scratch other than the kept factors in shared memory, as in
        // aba_kernel / aba_vjp_kernel (detail/block_scratch.hpp).
        template <class T, bool HasMimic, bool PrecomputedInertia, bool BlockScratch>
        __global__ void aba_keep_factors_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            detail::AbaFactorLayout<T> layout, T* kept, const T* q, const T* v, const T* tau,
            const T* external_forces, T* a)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            [[maybe_unused]] const auto scratch
                = detail::BlockScratch<T> { }.carve(workspace, block_scratch, model.njoints);
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            KeptFactorsContext<T, HasMimic, PrecomputedInertia> context { { model, workspace, v,
                nullptr, env, external_forces, nullptr, tau, a } };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            context.layout = layout;
            context.kept = kept;
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_clustered(
                    context, root_acceleration(model, env));
            } else {
                articulus::detail::algorithm_core::aba(context, root_acceleration(model, env));
            }
            T* kept_a = layout.a(kept) + static_cast<std::size_t>(env) * model.nv;
            const T* robot_a = a + static_cast<std::size_t>(env) * model.nv;
            for (int coordinate = 0; coordinate < model.nv; ++coordinate) {
                kept_a[coordinate] = robot_a[coordinate];
            }
        }

        template <class T, bool HasMimic, bool PrecomputedInertia, bool BlockScratch>
        __global__ void aba_vjp_from_factors_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> layout, const T* kept,
            const T* q, const T* v, const T* tau, const T* a_bar, const T* external_forces,
            T* tau_bar, T* q_bar, T* v_bar, T* discard)
        {
            extern __shared__ __align__(16) unsigned char block_scratch[];
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            [[maybe_unused]] const auto scratch = detail::BlockScratch<T> { true, true }.carve(
                workspace, block_scratch, model.njoints);
            // Only the factor accessors' setters write through it, and the backward calls none.
            T* factors = const_cast<T*>(kept);
            const T* a = layout.a(factors);
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            if constexpr (BlockScratch) {
                kinematics_context.scratch = scratch;
            }
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            KeptFactorsContext<T, HasMimic, PrecomputedInertia> context { { model, workspace, v, a,
                env, external_forces, nullptr, tau, nullptr } };
            if constexpr (BlockScratch) {
                context.scratch = scratch;
            }
            context.layout = layout;
            context.kept = factors;
            detail::attach_contacts(context);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            // A robot the forward poisoned (a NaN a) stays poisoned.
            bool failed = false;
            for (int coordinate = 0; coordinate < model.nv; ++coordinate) {
                const T value = a[static_cast<std::size_t>(env) * model.nv + coordinate];
                failed = failed || !(value == value);
            }
#endif
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::contact_wrenches_hook(context);
            articulus::detail::algorithm_core::forward_accelerations(
                context, root_acceleration(model, env));

            context.acceleration_bar_input = a_bar;
            context.tau_output = tau_bar;
            context.dtau_output = tau_bar;
            context.ddq_output = tau_bar;
            context.tau_bar_input = tau_bar;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            // See aba_vjp_kernel: read and updated, so it must not alias a real output.
            context.a_bar_output = discard;
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity_cotangent(body) = SpatialForce<T> { };
                context.acceleration_cotangent(body) = SpatialForce<T> { };
                context.force_cotangent(body) = SpatialMotion<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
            } else {
                articulus::detail::algorithm_core::aba_vjp_reverse(context);
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (failed) {
                context.poison(tau_bar);
                context.poison(q_bar);
                context.poison(v_bar);
            }
#endif
        }

    } // namespace

    namespace detail
    {

        template <class T> AbaFactorLayout<T> aba_factor_layout(Batch<T>& batch)
        {
            const ModelView<T>& model = batch.model_view();
            const MimicLayout<T>& clusters = batch.workspace_view().mimic_layout;
            const bool mimic = model.nmimic > 0;
            return { batch.batch_size(), model.njoints, mimic ? clusters.k : 0,
                mimic ? clusters.k2 : 0, model.nv };
        }

        template <class T>
        void aba_keep_factors(
            const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                batch.ensure_mimic_cluster_storage();
            }
            const bool shared = batch.model_view().inertia_stride == 0;
            if (!mimic && batch.launch_config().block_scratch) {
                const auto scratch_kernel = shared ? aba_keep_factors_kernel<T, false, true, true>
                                                   : aba_keep_factors_kernel<T, false, false, true>;
                const std::size_t bytes
                    = BlockScratch<T> { }.bytes_per_robot(batch.model_view().njoints);
                int& robots = batch.block_scratch_aba_factor_robots_[0];
                if (robots < 0) {
                    robots = block_scratch_robots(scratch_kernel, batch.batch_size(), bytes);
                }
                if (robots > 0) {
                    launch_block_scratch_kernel(batch.batch_size(), robots, bytes, scratch_kernel,
                        stream, "kept-factor ABA kernel launch", batch.model_view(),
                        batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                        batch.v_data(), batch.tau_data(), batch.external_forces_device(),
                        batch.a_data());
                    batch.invalidate_computed_state();
                    batch.mark_generalized_accelerations();
                    return;
                }
            }
            const auto kernel = mimic ? aba_keep_factors_kernel<T, true, false, false>
                                      : (shared ? aba_keep_factors_kernel<T, false, true, false>
                                                : aba_keep_factors_kernel<T, false, false, false>);
            launch_kernel(batch, kernel, batch.automatic_aba_factor_threads_[0], stream,
                "kept-factor ABA kernel launch", batch.model_view(), batch.workspace_view(),
                aba_factor_layout(batch), kept, batch.q_data(), batch.v_data(), batch.tau_data(),
                batch.external_forces_device(), batch.a_data());
            batch.invalidate_computed_state();
            batch.mark_generalized_accelerations();
        }

        template <class T>
        void aba_vjp_from_factors(
            const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            batch.ensure_vjp_scratch_storage();
            batch.ensure_jvp_scratch_storage();
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                batch.ensure_mimic_cluster_storage();
            }
            const std::size_t n
                = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size();
            T* q_bar = batch.aba_vjp_q_bar_device();
            T* v_bar = batch.aba_vjp_v_bar_device();
            check(cudaMemsetAsync(q_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp q_bar");
            check(cudaMemsetAsync(v_bar, 0, n * sizeof(T), stream),
                "cudaMemsetAsync kept-factor aba_vjp v_bar");
            const bool shared = batch.model_view().inertia_stride == 0;
            if (!mimic && batch.launch_config().block_scratch) {
                const auto scratch_kernel = shared
                    ? aba_vjp_from_factors_kernel<T, false, true, true>
                    : aba_vjp_from_factors_kernel<T, false, false, true>;
                const std::size_t bytes
                    = BlockScratch<T> { true, true }.bytes_per_robot(batch.model_view().njoints);
                int& robots = batch.block_scratch_aba_factor_robots_[1];
                if (robots < 0) {
                    robots = block_scratch_robots(scratch_kernel, batch.batch_size(), bytes);
                }
                if (robots > 0) {
                    launch_block_scratch_kernel(batch.batch_size(), robots, bytes, scratch_kernel,
                        stream, "kept-factor ABA-VJP kernel launch", batch.model_view(),
                        batch.workspace_view(), aba_factor_layout(batch), kept, batch.q_data(),
                        batch.v_data(), batch.tau_data(), batch.vjp_a_bar_data(),
                        batch.external_forces_device(), batch.aba_vjp_tau_bar_device(), q_bar,
                        v_bar, batch.vjp_discard_device());
                    batch.invalidate_computed_state();
                    return;
                }
            }
            const auto kernel = mimic
                ? aba_vjp_from_factors_kernel<T, true, false, false>
                : (shared ? aba_vjp_from_factors_kernel<T, false, true, false>
                          : aba_vjp_from_factors_kernel<T, false, false, false>);
            launch_kernel(batch, kernel, batch.automatic_aba_factor_threads_[1], stream,
                "kept-factor ABA-VJP kernel launch", batch.model_view(), batch.workspace_view(),
                aba_factor_layout(batch), kept, batch.q_data(), batch.v_data(), batch.tau_data(),
                batch.vjp_a_bar_data(), batch.external_forces_device(),
                batch.aba_vjp_tau_bar_device(), q_bar, v_bar, batch.vjp_discard_device());
            batch.invalidate_computed_state();
        }

        template AbaFactorLayout<float> aba_factor_layout<float>(Batch<float>&);
        template AbaFactorLayout<double> aba_factor_layout<double>(Batch<double>&);
        template void aba_keep_factors<float>(
            const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
        template void aba_keep_factors<double>(
            const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
        template void aba_vjp_from_factors<float>(
            const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
        template void aba_vjp_from_factors<double>(
            const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

    } // namespace detail

} // namespace articulus::cuda
