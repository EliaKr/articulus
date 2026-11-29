#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matrix.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>

#include <articulus/algorithm/detail/core/aba_derivatives.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix_mimic.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

#include <type_traits>

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            const Vec3<T> gravity = model.gravity_of(env);
            return SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } };
        }

        // out_q = -Minv * dtau_q and out_v = -Minv * dtau_v for one robot,
        // over the structural nonzeros of dtau (see the scalar backend in
        // algorithm/aba_derivatives.hpp). Eight result rows at a time keep the
        // sixteen accumulators in registers across the k loop.
        //
        // This is intentionally not shared with the scalar or SIMD (algorithm/simd/
        // aba_derivatives.hpp) versions of the same accumulation: each backend spends its
        // available vector width on a different axis. Here, there is neither a free row axis
        // (one robot per thread) nor a Pack<T, Width> lane axis, so the `Rows` unrolling below
        // is left to the compiler (#pragma unroll) rather than explicit intrinsics, and reads
        // go through the context.matrix_element() accessor (each robot's block) instead.
        template <class Context, class T>
        __device__ void negated_sparse_products(
            Context& context, const T* minv, T* ddq_dq, T* ddq_dv)
        {
            constexpr int Rows = 8;
            const ModelView<T>& model = context.model;
            const int nv = model.nv;
            for (int body = 0; body < model.njoints; ++body) {
                const int dimension = model.joint_nv[body];
                const int ancestor_begin = model.ancestor_column_offset[body];
                const int ancestor_end = model.ancestor_column_offset[body + 1];
                const int subtree_begin = model.subtree_column_offset[body] + dimension;
                const int subtree_end = model.subtree_column_offset[body + 1];
                for (int c = 0; c < dimension; ++c) {
                    const int column = model.v_index[body] + c;
                    for (int start = 0; start < nv; start += Rows) {
                        const int count = nv - start < Rows ? nv - start : Rows;
                        T acc_q[Rows] { };
                        T acc_v[Rows] { };
                        const auto accumulate = [&](int k) {
                            const T value_q = context.matrix_element(
                                context.dtau_dq_output, static_cast<std::size_t>(k) * nv + column);
                            const T value_v = context.matrix_element(
                                context.dtau_dv_output, static_cast<std::size_t>(k) * nv + column);
#pragma unroll
                            for (int i = 0; i < Rows; ++i) {
                                if (i < count) {
                                    const T m = context.matrix_element(const_cast<T*>(minv),
                                        static_cast<std::size_t>(k) * nv + start + i);
                                    acc_q[i] += value_q * m;
                                    acc_v[i] += value_v * m;
                                }
                            }
                        };
                        for (int index = ancestor_begin; index < ancestor_end; ++index) {
                            accumulate(model.ancestor_columns[index]);
                        }
                        for (int index = subtree_begin; index < subtree_end; ++index) {
                            accumulate(model.subtree_columns[index]);
                        }
#pragma unroll
                        for (int i = 0; i < Rows; ++i) {
                            if (i < count) {
                                context.store_mass_matrix_entry(
                                    ddq_dq, start + i, column, -acc_q[i]);
                                context.store_mass_matrix_entry(
                                    ddq_dv, start + i, column, -acc_v[i]);
                            }
                        }
                    }
                }
            }
        }

        // With AtRest, v must be zero, gravity is left out and dtau_dv is not written.
        // With WithMass, M = dtau/da is written symmetrically from the same composite inertia.
        template <class T, bool AtRest = false, bool WithMass = false>
        __global__ void rnea_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
            T* mass_matrix = nullptr)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            // dtau_dq, dtau_dv and (when WithMass) mass_matrix are coordinate-major staging.
            detail::DynamicsContext<T, false, false, false, true> context { model, workspace, v, a,
                env, external_forces, nullptr, nullptr, nullptr };
            detail::attach_contacts(context);
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            context.mass_matrix_output = mass_matrix;
            // The recursion only writes structurally nonzero entries; the
            // outputs are dense.
            for (int entry = 0; entry < model.nv * model.nv; ++entry) {
                context.matrix_element(dtau_dq, entry) = T(0);
                if constexpr (!AtRest) {
                    context.matrix_element(dtau_dv, entry) = T(0);
                }
                if constexpr (WithMass) {
                    context.matrix_element(mass_matrix, entry) = T(0);
                }
            }
            if constexpr (AtRest) {
                articulus::detail::algorithm_core::rnea_derivatives<true>(
                    context, SpatialMotion<T> { });
            } else {
                articulus::detail::algorithm_core::rnea_derivatives<false, WithMass>(
                    context, root_acceleration(model, env));
            }
        }

        // Staged: Minv in coordinate-major staging (detail/staged_matrices.hpp), transposed after.
        template <class T, bool Staged, bool HasMultiDof = true>
        __global__ void inverse_mass_matrix_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, Staged, false, HasMultiDof> context {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            if (!articulus::detail::algorithm_core::inverse_mass_matrix(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        // Constraint-embedding Minv (algorithm/detail/core/inverse_mass_matrix_mimic.hpp).
        template <class T, bool Staged>
        __global__ void inverse_mass_matrix_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true, false, false, Staged> context { model, workspace,
                nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr };
            if (!articulus::detail::algorithm_core::inverse_mass_matrix_clustered(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        template <class T>
        __global__ void aba_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* external_forces, T* a, T* dtau_dq,
            T* dtau_dv, T* ddq_dq, T* ddq_dv, T* ddq_dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            // In double this kernel is at the register limit. With its context in local memory
            // (the address of the context's own contact set, below) and without the ScratchArrays
            // copy of the scratch pointers, a 29-DoF robot runs 5-15% faster from 64 robots on and
            // an 18-DoF one up to 8% slower below 4096. In float, and in every other kernel, the
            // context in registers is faster.
            constexpr bool local_context = std::is_same_v<T, double>;
            detail::KinematicsContext<T, false, local_context> kinematics_context { model,
                workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            // All five matrices are coordinate-major staging.
            detail::DynamicsContext<T, false, false, local_context, true> context { model,
                workspace, v, nullptr, env, external_forces, nullptr, tau, a };
            detail::attach_contacts(context);
            if constexpr (local_context) {
                if (context.workspace.has_contacts) {
                    context.contact_set = &context.workspace.contact_set;
                }
            }
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            if (!articulus::detail::algorithm_core::aba_derivatives(
                    context, root_acceleration(model, env), ddq_dtau)) {
                context.poison_matrix(ddq_dtau);
                context.poison_matrix(ddq_dq);
                context.poison_matrix(ddq_dv);
                return;
            }
            negated_sparse_products(context, ddq_dtau, ddq_dq, ddq_dv);
        }

    } // namespace

    namespace
    {

        // Derivatives of the tree layout at the public (q, v, a), projected onto the independent
        // coordinates into batch.dtau_dq_ / dtau_dv_ (and mass_matrix_ when WithMass; dtau_dq_
        // alone with AtRest).
        template <bool AtRest, bool WithMass = false, class T>
        void rnea_derivatives_mimic(
            const DeviceModel<T>& model, Batch<T>& batch, const T* a, cudaStream_t stream)
        {
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                batch.v_data(), a, tree.q_data(), tree.v_data(), tree.a_data(), stream);
            batch.copy_external_forces_to(tree, stream);
            batch.copy_contacts_to(tree, stream);
            if constexpr (AtRest) {
                rnea_derivatives_at_rest(*model.tree_model(), tree, stream);
            } else {
                rnea_derivatives(*model.tree_model(), tree, WithMass, stream);
            }
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.dtau_dq_device(), batch.dtau_dq_device(), stream);
            if constexpr (!AtRest) {
                detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                    batch.batch_size(), tree.dtau_dv_device(), batch.dtau_dv_device(), stream);
                detail::add_mimic_passive_slope(batch.model_view(), batch.batch_size(),
                    batch.v_data(), batch.dtau_dv_device(), stream);
                if constexpr (WithMass) {
                    detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                        batch.batch_size(), tree.mass_matrix_device(), batch.mass_matrix_device(),
                        stream);
                    detail::add_mimic_armature(
                        batch.model_view(), batch.batch_size(), batch.mass_matrix_device(), stream);
                }
            }
        }

    } // namespace

    template <class T>
    void rnea_derivatives(
        const DeviceModel<T>& model, Batch<T>& batch, bool with_mass_matrix, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_derivative_storage();
        if (with_mass_matrix) {
            batch.ensure_mass_matrix_storage();
        }
        if (model.has_mimic()) {
            if (with_mass_matrix) {
                rnea_derivatives_mimic<false, true>(model, batch, batch.a_data(), stream);
            } else {
                rnea_derivatives_mimic<false, false>(model, batch, batch.a_data(), stream);
            }
            const bool keep_minv = batch.minv_valid_;
            const bool keep_aba = batch.aba_derivatives_valid_;
            batch.invalidate_computed_state();
            batch.minv_valid_ = keep_minv;
            batch.aba_derivatives_valid_ = keep_aba;
            batch.mark_rnea_derivatives();
            if (with_mass_matrix) {
                batch.mark_mass_matrix();
            }
            return;
        }
        T* stage = batch.ensure_matrix_stage();
        if (with_mass_matrix) {
            // Staged: dtau/dq -> stage, dtau/dv -> dtau_dq_, M -> dtau_dv_, then transpose each
            // into its robot-major output (freeing dtau_dv_ and dtau_dq_ in turn).
            detail::launch_kernel(batch, rnea_derivatives_kernel<T, false, true>,
                batch.automatic_rnea_derivatives_mass_threads_, stream,
                "RNEA derivatives with mass kernel launch", batch.model_view(),
                batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(),
                batch.external_forces_device(), stage, batch.dtau_dq_.get(), batch.dtau_dv_.get());
            detail::stage_to_robot_major(
                batch, batch.mass_matrix_device(), batch.dtau_dv_.get(), stream);
            detail::stage_to_robot_major(batch, batch.dtau_dv_.get(), batch.dtau_dq_.get(), stream);
            detail::stage_to_robot_major(batch, batch.dtau_dq_.get(), stage, stream);
        } else {
            // Staged: dtau/dv to dtau_dq_ and dtau/dq to the stage, each then transposed into an
            // output buffer already free (dtau/dv first).
            detail::launch_kernel(batch, rnea_derivatives_kernel<T, false, false>,
                batch.automatic_rnea_derivatives_threads_, stream, "RNEA derivatives kernel launch",
                batch.model_view(), batch.workspace_view(), batch.q_data(), batch.v_data(),
                batch.a_data(), batch.external_forces_device(), stage, batch.dtau_dq_.get(),
                static_cast<T*>(nullptr));
            detail::stage_to_robot_major(batch, batch.dtau_dv_.get(), batch.dtau_dq_.get(), stream);
            detail::stage_to_robot_major(batch, batch.dtau_dq_.get(), stage, stream);
        }
        const bool keep_minv = batch.minv_valid_;
        const bool keep_aba = batch.aba_derivatives_valid_;
        batch.invalidate_computed_state();
        // Independent output buffers: the other derivative results stay valid.
        batch.minv_valid_ = keep_minv;
        batch.aba_derivatives_valid_ = keep_aba;
        batch.mark_rnea_derivatives();
        if (with_mass_matrix) {
            batch.mark_mass_matrix();
        }
    }

    template <class T>
    void rnea_derivatives(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        rnea_derivatives(model, batch, false, stream);
    }

    template <class T>
    void rnea_derivatives_at_rest(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_derivative_storage();
        if (model.has_mimic()) {
            rnea_derivatives_mimic<true>(model, batch, batch.a_data(), stream);
        } else {
            T* stage = batch.ensure_matrix_stage();
            detail::launch_kernel(batch, rnea_derivatives_kernel<T, true>,
                batch.automatic_rnea_derivatives_at_rest_threads_, stream,
                "RNEA derivatives at rest kernel launch", batch.model_view(),
                batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(),
                batch.external_forces_device(), stage, batch.dtau_dv_.get(),
                static_cast<T*>(nullptr));
            detail::stage_to_robot_major(batch, batch.dtau_dq_.get(), stage, stream);
        }
        // Not the derivatives of the batch's state: nothing is marked valid.
        const bool keep_minv = batch.minv_valid_;
        const bool keep_aba = batch.aba_derivatives_valid_;
        batch.invalidate_computed_state();
        batch.minv_valid_ = keep_minv;
        batch.aba_derivatives_valid_ = keep_aba;
    }

    template <class T>
    void inverse_mass_matrix(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_minv_storage();
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            batch.ensure_mimic_cluster_storage();
        }
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        if (detail::stage_matrices(batch)) {
            T* stage = batch.ensure_matrix_stage();
            const auto kernel = mimic ? inverse_mass_matrix_mimic_kernel<T, true>
                                      : (multi_dof ? inverse_mass_matrix_kernel<T, true, true>
                                                   : inverse_mass_matrix_kernel<T, true, false>);
            detail::launch_kernel(batch, kernel, batch.automatic_inverse_mass_matrix_threads_,
                stream, "Minv kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), stage);
            detail::stage_to_robot_major(batch, batch.minv_.get(), stage, stream);
        } else {
            const auto kernel = mimic ? inverse_mass_matrix_mimic_kernel<T, false>
                                      : (multi_dof ? inverse_mass_matrix_kernel<T, false, true>
                                                   : inverse_mass_matrix_kernel<T, false, false>);
            detail::launch_kernel(batch, kernel, batch.automatic_inverse_mass_matrix_threads_,
                stream, "Minv kernel launch", batch.model_view(), batch.workspace_view(),
                batch.q_data(), batch.minv_.get());
        }
        const bool keep_rnea = batch.rnea_derivatives_valid_;
        const bool keep_aba = batch.aba_derivatives_valid_;
        batch.invalidate_computed_state();
        batch.rnea_derivatives_valid_ = keep_rnea;
        batch.aba_derivatives_valid_ = keep_aba;
        batch.mark_inverse_mass_matrix();
    }

    template <class T>
    void aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_derivative_storage();
        if (model.has_mimic()) {
            // Cluster ABA and Minv, tree RNEA derivatives projected onto the independent
            // coordinates, and da/dx = -Minv dtau/dx.
            aba(model, batch, stream);
            inverse_mass_matrix(model, batch, stream);
            rnea_derivatives_mimic<false>(model, batch, batch.a_data(), stream);
            detail::mimic_chain_rule(batch.model_view().nv, batch.batch_size(), batch.minv_.get(),
                batch.dtau_dq_.get(), batch.dtau_dv_.get(), batch.ddq_dq_.get(),
                batch.ddq_dv_.get(), stream);
            batch.invalidate_computed_state();
            batch.mark_generalized_accelerations();
            batch.mark_aba_derivatives();
            batch.mark_inverse_mass_matrix();
            return;
        }
        // dtau/dq and dtau/dv are scratch here (overwriting any RNEA result): they stay staged in
        // their own buffers. The outputs are staged one buffer along (da/dq in ddq_dv_, da/dv in
        // minv_, da/dtau in the stage), each then transposed into the buffer its predecessor freed.
        T* stage = batch.ensure_matrix_stage();
        detail::launch_kernel(batch, aba_derivatives_kernel<T>,
            batch.automatic_aba_derivatives_threads_, stream, "ABA derivatives kernel launch",
            batch.model_view(), batch.workspace_view(), batch.q_data(), batch.v_data(),
            batch.tau_data(), batch.external_forces_device(), batch.a_data(), batch.dtau_dq_.get(),
            batch.dtau_dv_.get(), batch.ddq_dv_.get(), batch.minv_.get(), stage);
        detail::stage_to_robot_major(batch, batch.ddq_dq_.get(), batch.ddq_dv_.get(), stream);
        detail::stage_to_robot_major(batch, batch.ddq_dv_.get(), batch.minv_.get(), stream);
        detail::stage_to_robot_major(batch, batch.minv_.get(), stage, stream);
        batch.invalidate_computed_state();
        batch.mark_generalized_accelerations();
        batch.mark_aba_derivatives();
        batch.mark_inverse_mass_matrix();
    }

    template void rnea_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void rnea_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, bool, cudaStream_t);
    template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, bool, cudaStream_t);
    template void rnea_derivatives_at_rest<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_derivatives_at_rest<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void inverse_mass_matrix<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void inverse_mass_matrix<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba_derivatives<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
