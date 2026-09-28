#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/mass_matrix_inverse.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>

#include <articulus/algorithm/detail/core/aba_derivatives.hpp>
#include <articulus/algorithm/detail/core/mass_matrix_inverse_mimic.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T> __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model)
        {
            return SpatialMotion<T> { { },
                { -model.gravity.x, -model.gravity.y, -model.gravity.z } };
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
        // go through the batch-strided context.element() accessor instead of flat pointers.
        template <class T, bool HasMimic>
        __device__ void negated_sparse_products(
            detail::DynamicsContext<T, HasMimic>& context, const T* minv, T* ddq_dq, T* ddq_dv)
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
                            const T value_q = context.element(
                                context.dtau_dq_output, static_cast<std::size_t>(k) * nv + column);
                            const T value_v = context.element(
                                context.dtau_dv_output, static_cast<std::size_t>(k) * nv + column);
#pragma unroll
                            for (int i = 0; i < Rows; ++i) {
                                if (i < count) {
                                    const T m = context.element(const_cast<T*>(minv),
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

        template <class T>
        __global__ void rnea_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq,
            T* dtau_dv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, v, a, env,
                external_forces, nullptr, nullptr, nullptr };
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            // The recursion only writes structurally nonzero entries; the
            // outputs are dense.
            for (int entry = 0; entry < model.nv * model.nv; ++entry) {
                context.element(dtau_dq, entry) = T(0);
                context.element(dtau_dv, entry) = T(0);
            }
            articulus::detail::algorithm_core::rnea_derivatives(context, root_acceleration(model));
        }

        template <class T>
        __global__ void mass_matrix_inverse_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            if (!articulus::detail::algorithm_core::mass_matrix_inverse(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        // Constraint-embedding Minv (algorithm/detail/core/mass_matrix_inverse_mimic.hpp).
        template <class T>
        __global__ void mass_matrix_inverse_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            if (!articulus::detail::algorithm_core::mass_matrix_inverse_clustered(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        template <class T>
        __global__ void aba_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a,
            T* dtau_dq, T* dtau_dv, T* ddq_dq, T* ddq_dv, T* ddq_dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false> context { model, workspace, v, nullptr, env,
                external_forces, nullptr, tau, a };
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            if (!articulus::detail::algorithm_core::aba_derivatives(
                    context, root_acceleration(model), ddq_dtau)) {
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
        // coordinates into batch.dtau_dq_ / dtau_dv_.
        template <class T>
        void rnea_derivatives_mimic(
            const DeviceModel<T>& model, Batch<T>& batch, const T* a, cudaStream_t stream)
        {
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(model.view(), batch.batch_size(), batch.q_data(),
                batch.v_data(), a, tree.q_data(), tree.v_data(), tree.a_data(), stream);
            batch.copy_external_forces_to(tree, stream);
            rnea_derivatives(*model.tree_model(), tree, stream);
            detail::project_mimic_matrix(model.view(), model.mimic_layout(), batch.batch_size(),
                tree.dtau_dq_device(), batch.dtau_dq_device(), stream);
            detail::project_mimic_matrix(model.view(), model.mimic_layout(), batch.batch_size(),
                tree.dtau_dv_device(), batch.dtau_dv_device(), stream);
        }

    } // namespace

    template <class T>
    void rnea_derivatives(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_derivative_storage();
        if (model.has_mimic()) {
            rnea_derivatives_mimic(model, batch, batch.a_data(), stream);
            const bool keep_minv = batch.minv_valid_;
            const bool keep_aba = batch.aba_derivatives_valid_;
            batch.invalidate_computed_state();
            batch.minv_valid_ = keep_minv;
            batch.aba_derivatives_valid_ = keep_aba;
            batch.mark_rnea_derivatives();
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_rnea_derivatives_threads_ == 0) {
                batch.automatic_rnea_derivatives_threads_ = detail::automatic_threads_per_block(
                    rnea_derivatives_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_rnea_derivatives_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        rnea_derivatives_kernel<<<blocks, block_size, 0, stream>>>(model.view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_device(), batch.dtau_dq_, batch.dtau_dv_);
        detail::check(cudaGetLastError(), "RNEA derivatives kernel launch");
        const bool keep_minv = batch.minv_valid_;
        const bool keep_aba = batch.aba_derivatives_valid_;
        batch.invalidate_computed_state();
        // Independent output buffers: the other derivative results stay valid.
        batch.minv_valid_ = keep_minv;
        batch.aba_derivatives_valid_ = keep_aba;
        batch.mark_rnea_derivatives();
    }

    template <class T>
    void mass_matrix_inverse(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        batch.ensure_minv_storage();
        const bool mimic = model.view().nmimic > 0;
        if (mimic) {
            batch.ensure_mimic_cluster_storage();
        }
        const auto kernel
            = mimic ? mass_matrix_inverse_mimic_kernel<T> : mass_matrix_inverse_kernel<T>;
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_mass_matrix_inverse_threads_ == 0) {
                batch.automatic_mass_matrix_inverse_threads_
                    = detail::automatic_threads_per_block(kernel, batch.batch_size());
            }
            block_size = batch.automatic_mass_matrix_inverse_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        kernel<<<blocks, block_size, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_data(), batch.minv_);
        detail::check(cudaGetLastError(), "Minv kernel launch");
        const bool keep_rnea = batch.rnea_derivatives_valid_;
        const bool keep_aba = batch.aba_derivatives_valid_;
        batch.invalidate_computed_state();
        batch.rnea_derivatives_valid_ = keep_rnea;
        batch.aba_derivatives_valid_ = keep_aba;
        batch.mark_mass_matrix_inverse();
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
            mass_matrix_inverse(model, batch, stream);
            rnea_derivatives_mimic(model, batch, batch.a_data(), stream);
            detail::mimic_chain_rule(model.view().nv, batch.batch_size(), batch.minv_,
                batch.dtau_dq_, batch.dtau_dv_, batch.ddq_dq_, batch.ddq_dv_, stream);
            batch.invalidate_computed_state();
            batch.mark_generalized_accelerations();
            batch.mark_aba_derivatives();
            batch.mark_mass_matrix_inverse();
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_aba_derivatives_threads_ == 0) {
                batch.automatic_aba_derivatives_threads_ = detail::automatic_threads_per_block(
                    aba_derivatives_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_aba_derivatives_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        // dtau/dq and dtau/dv are scratch here (overwriting any RNEA result).
        aba_derivatives_kernel<<<blocks, block_size, 0, stream>>>(model.view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_device(), batch.a_data(), batch.dtau_dq_, batch.dtau_dv_,
            batch.ddq_dq_, batch.ddq_dv_, batch.minv_);
        detail::check(cudaGetLastError(), "ABA derivatives kernel launch");
        batch.invalidate_computed_state();
        batch.mark_generalized_accelerations();
        batch.mark_aba_derivatives();
        batch.mark_mass_matrix_inverse();
    }

    template void rnea_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void mass_matrix_inverse<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void mass_matrix_inverse<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba_derivatives<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
