#pragma once

#include <articulus/algorithm/detail/core/dynamics_context_helpers.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/batch.hpp>

#include "launch.hpp"
#include "parameter_tangents.hpp"
#include "scratch_arrays.hpp"

#include <cstddef>
#include <limits>
#include <type_traits>

namespace articulus::cuda::detail
{

    // HasMimic == false compiles the mimic branches away for kernels that never see a mimic model.
    // PrecomputedInertia reads the model's own inertias and 6x6 matrices, for the kernel that is
    // only launched without per-robot inertias, instead of rebuilding them from the compact form.
    // WorkspaceScratch keeps no ScratchArrays copy of the per-body scratch pointers and reads them
    // from the workspace view (always the workspace's arrays, never shared memory), for a kernel
    // that runs faster that way (aba_derivatives_kernel in double). It covers the scratch of the
    // forward/inverse dynamics and their derivatives, not the JVP/VJP tangents and cotangents.
    // CoordinateMajorMatrices makes every matrix_element() array coordinate-major staging instead
    // of the caller's robot-major array (detail/staged_matrices.hpp).
    // CompactBlockScratch indexes articulated_U and articulated_u by velocity coordinate (nv
    // entries instead of 6 * njoints) and articulated_D_factor by multi_dof_d_factor_offset
    // (0 entries for 1-DoF-only models, 6 * dim per multi-DoF body), matching BlockScratch.
    // HasMultiDof == false compiles multi-DoF Cholesky/reduction branches away for 1-DoF-only
    // models, dropping the 36-element local stack arrays from the ABA / Minv / JVP / VJP kernels.
    template <class T, bool HasMimic = false, bool PrecomputedInertia = false,
        bool WorkspaceScratch = false, bool CoordinateMajorMatrices = false,
        bool CompactBlockScratch = false, bool HasMultiDof = true, bool LocalMatrixOutput = false>
    struct DynamicsContext
    {
        static constexpr bool has_mimic = HasMimic;
        static constexpr bool has_multi_dof = HasMultiDof;
        static constexpr bool compact_block_scratch = CompactBlockScratch;
        using value_type = T;
        using scalar_type = T;

        ModelView<T> model;
        BatchWorkspaceView<T> workspace;
        const T* v_input;
        const T* a_input;
        int environment;
        // Optional body-local forces, robot-major:
        // external_forces[(environment * bodies + body) * 6 + component].
        const T* external_forces;
        T* tau_output;
        const T* tau_input;
        T* acceleration_output;
        // Derivative outputs (see Batch::dtau_dq_device and friends); each robot's nv x nv
        // matrix row-major and contiguous.
        T* dtau_dq_output { nullptr };
        T* dtau_dv_output { nullptr };
        T* mass_matrix_output { nullptr };

        // JVP (rnea_jvp/mass_matvec/aba_jvp/inverse_mass_matvec) tangent inputs and
        // scratch; only set by those kernels. dq_input/dv_input/da_input and
        // external_force_tangents are batch-layout like v_input/tau_input/external_forces;
        // dtau_output/ddq_output are batch-layout like tau_output/acceleration_output.
        const T* dq_input { nullptr };
        const T* dv_input { nullptr };
        const T* da_input { nullptr };
        const T* external_force_tangents { nullptr };
        T* dtau_output { nullptr };
        T* ddq_output { nullptr };

        // VJP (rnea_vjp/aba_vjp) cotangent inputs and scratch; only set by those
        // kernels. tau_bar_input/acceleration_bar_input are batch-layout like
        // tau_input/a_input; q_bar_output/v_bar_output/a_bar_output are batch-layout
        // like tau_output and must be zero-initialized by the caller (every stage
        // accumulates onto them with +=).
        const T* tau_bar_input { nullptr };
        const T* acceleration_bar_input { nullptr };
        T* q_bar_output { nullptr };
        T* v_bar_output { nullptr };
        T* a_bar_output { nullptr };

        // Contacts (core/contacts.hpp), set by attach_contacts for the kernels that take them:
        // the set, and its forces, tangents and cotangents (environment * force_dimension +
        // entry). With a set, the external wrenches include its contacts'.
        const ContactSetView<T>* contact_set { nullptr };
        const T* contact_forces { nullptr };
        const T* contact_force_tangents { nullptr };
        T* contact_force_cotangents { nullptr };
        // The constrained dynamics (core/constrained_aba.hpp), set by attach_constraints: the
        // solve's step and base, robot-major like dtau_output; the mu of the current factors;
        // the references, (environment * contacts + contact) * 7 + entry.
        T* constraint_step_data { nullptr };
        T* constraint_base_data { nullptr };
        T constraint_mu { };
        const T* constraint_references { nullptr };

        // Optional multi-tangent group redirection: when primal_group > 1, primal_Xup is read at
        // primal_env() = environment / primal_group, and any input matching
        // primal_v/primal_x/primal_f is indexed at primal_env() instead of environment (avoiding
        // repeat_rows and Xup copies).
        SpatialTransform<T>* primal_Xup { nullptr };
        int primal_batch_size { 0 };
        int primal_group { 1 };
        const T* primal_v { nullptr };
        const T* primal_x { nullptr };
        const T* primal_f { nullptr };

        // Optional model parameter tangents/cotangents (null when unused -> zero overhead).
        const ParameterTangents<T>* param_tangents { nullptr };
        const ParameterCotangents<T>* param_cotangents { nullptr };
        bool parameter_gravity_active { true };
        bool parameter_passive_active { true };

        __device__ int primal_env() const
        {
            return primal_group > 1 ? environment / primal_group : environment;
        }

        __device__ int env_for_input(const T* array) const
        {
            if (primal_group > 1 && array != nullptr
                && (array == primal_v || array == primal_x || array == primal_f)) {
                return environment / primal_group;
            }
            return environment;
        }

        // This robot's per-body scratch: the workspace's arrays, or a block's shared memory.
        using Scratch = std::conditional_t<WorkspaceScratch, NoScratchArrays<T>, ScratchArrays<T>>;
        Scratch scratch { Scratch::of(workspace, environment) };

        // Entry i of a workspace array (WorkspaceScratch).
        __device__ std::size_t workspace_entry(std::size_t entry) const
        {
            return entry * static_cast<std::size_t>(workspace.batch_size) + environment;
        }

        __device__ int body_count() const { return model.njoints; }
        __device__ int frame_count() const { return model.nframes; }
        __device__ int velocity_dimension() const { return model.nv; }
        __device__ int parent(int body) const { return model.parent[body]; }
        __device__ int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        __device__ const SpatialTransform<T>& xup(int body) const
        {
            if (primal_Xup != nullptr) {
                return primal_Xup[static_cast<std::size_t>(body)
                        * static_cast<std::size_t>(primal_batch_size)
                    + static_cast<std::size_t>(primal_env())];
            }
            if constexpr (WorkspaceScratch) {
                return workspace.Xup[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.Xup[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialTransform<T>& xup(int body)
        {
            if (primal_Xup != nullptr) {
                return primal_Xup[static_cast<std::size_t>(body)
                        * static_cast<std::size_t>(primal_batch_size)
                    + static_cast<std::size_t>(primal_env())];
            }
            if constexpr (WorkspaceScratch) {
                return workspace.Xup[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.Xup[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMotion<T>& velocity(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.v[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.v[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMotion<T>& acceleration(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.a[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.a[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMotion<T>& c(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.c[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.c[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialForce<T>& force(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.f[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.f[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialInertia<T> inertia(int body) const
        {
            if constexpr (PrecomputedInertia) {
                return model.inertia[body];
            } else {
                return model.compact_inertia[model.inertia_index(body, environment)].expand();
            }
        }

        __device__ SpatialMatrix6<T> inertia_matrix(int body) const
        {
            if constexpr (PrecomputedInertia) {
                return model.inertia_matrix[body];
            } else {
                return SpatialMatrix6<T>::from_inertia(inertia(body));
            }
        }

        __device__ decltype(auto) articulated_inertia(int body)
        {
            if constexpr (WorkspaceScratch) {
                return (
                    workspace.articulated_inertia[workspace_entry(static_cast<std::size_t>(body))]);
            } else if constexpr (CompactBlockScratch) {
                return scratch
                    .articulated_inertia_sym()[scratch.index(static_cast<std::size_t>(body))]
                    .to_matrix();
            } else {
                return (scratch.articulated_inertia[scratch.index(static_cast<std::size_t>(body))]);
            }
        }

        __device__ void set_articulated_inertia(int body, const SpatialMatrix6<T>& value)
        {
            if constexpr (CompactBlockScratch) {
                scratch.articulated_inertia_sym()[scratch.index(static_cast<std::size_t>(body))]
                    = SymmetricMatrix6<T>::from_matrix(value);
            } else {
                articulated_inertia(body) = value;
            }
        }

        __device__ void add_articulated_inertia(int body, const SpatialMatrix6<T>& delta)
        {
            if constexpr (CompactBlockScratch) {
                scratch.articulated_inertia_sym()[scratch.index(static_cast<std::size_t>(body))]
                    .add_matrix(delta);
            } else {
                articulated_inertia(body) += delta;
            }
        }

        __device__ bool has_external_forces() const
        {
            return external_forces != nullptr || contact_set != nullptr;
        }

        __device__ SpatialInertia<T>& crba_composite_inertia(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace
                    .crba_composite_inertia[static_cast<std::size_t>(body) * workspace.batch_size
                        + environment];
            } else {
                return scratch
                    .crba_composite_inertia[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ void set_crba_composite_inertia(int body, const SpatialInertia<T>& value)
        {
            crba_composite_inertia(body) = value;
        }

        __device__ SpatialForce<T>& articulated_bias(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.articulated_bias[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.articulated_bias[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ void set_articulated_bias(int body, const SpatialForce<T>& value)
        {
            articulated_bias(body) = value;
        }

        __device__ SpatialForce<T>& articulated_U(int body, int column)
        {
            if constexpr (WorkspaceScratch) {
                return workspace
                    .articulated_U[workspace_entry(static_cast<std::size_t>(body) * 6 + column)];
            } else if constexpr (CompactBlockScratch) {
                return scratch.articulated_U[scratch.index(
                    static_cast<std::size_t>(__ldg(&model.v_index[body]) + column))];
            } else {
                return scratch
                    .articulated_U[scratch.index(static_cast<std::size_t>(body) * 6 + column)];
            }
        }

        __device__ void set_articulated_U(int body, int column, const SpatialForce<T>& value)
        {
            articulated_U(body, column) = value;
        }

        __device__ T articulated_u(int body, int column) const
        {
            if constexpr (WorkspaceScratch) {
                return workspace
                    .articulated_u[workspace_entry(static_cast<std::size_t>(body) * 6 + column)];
            } else if constexpr (CompactBlockScratch) {
                return scratch.articulated_u[scratch.index(
                    static_cast<std::size_t>(__ldg(&model.v_index[body]) + column))];
            } else {
                return scratch
                    .articulated_u[scratch.index(static_cast<std::size_t>(body) * 6 + column)];
            }
        }

        __device__ void set_articulated_u(int body, int column, T value)
        {
            if constexpr (WorkspaceScratch) {
                workspace
                    .articulated_u[workspace_entry(static_cast<std::size_t>(body) * 6 + column)]
                    = value;
            } else if constexpr (CompactBlockScratch) {
                scratch.articulated_u[scratch.index(
                    static_cast<std::size_t>(__ldg(&model.v_index[body]) + column))] = value;
            } else {
                scratch.articulated_u[scratch.index(static_cast<std::size_t>(body) * 6 + column)]
                    = value;
            }
        }

        __device__ T articulated_D_factor(int body, int row, int column) const
        {
            if constexpr (WorkspaceScratch) {
                return workspace.articulated_D_factor[workspace_entry(
                    static_cast<std::size_t>(body) * 36 + row * 6 + column)];
            } else if constexpr (CompactBlockScratch) {
                return scratch.articulated_D_factor[scratch.index(
                    static_cast<std::size_t>(__ldg(&model.multi_dof_d_factor_offset[body]))
                    + row * 6 + column)];
            } else {
                return scratch.articulated_D_factor[scratch.index(
                    static_cast<std::size_t>(body) * 36 + row * 6 + column)];
            }
        }

        __device__ void set_articulated_D_factor(int body, int row, int column, T value)
        {
            if constexpr (WorkspaceScratch) {
                workspace.articulated_D_factor[workspace_entry(
                    static_cast<std::size_t>(body) * 36 + row * 6 + column)] = value;
            } else if constexpr (CompactBlockScratch) {
                scratch.articulated_D_factor[scratch.index(
                    static_cast<std::size_t>(__ldg(&model.multi_dof_d_factor_offset[body]))
                    + row * 6 + column)] = value;
            } else {
                scratch.articulated_D_factor[scratch.index(
                    static_cast<std::size_t>(body) * 36 + row * 6 + column)] = value;
            }
        }

        __device__ T articulated_D_inverse_scalar(int body) const
        {
            if constexpr (WorkspaceScratch) {
                return workspace
                    .articulated_D_inverse_scalar[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch
                    .articulated_D_inverse_scalar[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ void set_articulated_D_inverse_scalar(int body, T value)
        {
            if constexpr (WorkspaceScratch) {
                workspace
                    .articulated_D_inverse_scalar[workspace_entry(static_cast<std::size_t>(body))]
                    = value;
            } else {
                scratch.articulated_D_inverse_scalar[scratch.index(static_cast<std::size_t>(body))]
                    = value;
            }
        }

        __device__ int joint_dimension(int body) const { return model.joint_nv[body]; }
        __device__ int velocity_index(int body) const { return model.v_index[body]; }

        // See the scalar context: the parent's own v_index/dimension,
        // indexed by the child body, for CRBA's ancestor walk.
        __device__ int parent_v_index(int body) const { return model.parent_v_index[body]; }
        __device__ int parent_dimension(int body) const { return model.parent_dimension[body]; }

        // --- Minv / analytical-derivative scratch ---
        template <class U> __device__ U& element(U* base, std::size_t index) const
        {
            return base[index * workspace.batch_size + environment];
        }

        // --- The caller's batch arrays: robot-major, each robot's values contiguous ---
        // Entry `entry` of this robot in an array of `entries` values per robot.
        __device__ std::size_t robot_entry(std::size_t entry, std::size_t entries) const
        {
            return static_cast<std::size_t>(environment) * entries + entry;
        }

        // Coordinate `coordinate` of this robot in an nv-vector array.
        __device__ std::size_t coordinate_entry(int coordinate) const
        {
            return robot_entry(static_cast<std::size_t>(coordinate), model.nv);
        }

        // Entry `index` of this robot's nv x nv matrix (row-major): robot-major, or
        // coordinate-major staging with CoordinateMajorMatrices.
        template <class U> __device__ U& matrix_element(U* base, std::size_t index) const
        {
            if constexpr (CoordinateMajorMatrices) {
                return element(base, index);
            } else if constexpr (LocalMatrixOutput) {
                return base[index];
            } else {
                return base[robot_entry(index, static_cast<std::size_t>(model.nv) * model.nv)];
            }
        }

        __device__ int ancestor_column_begin(int body) const
        {
            return model.ancestor_column_offset[body];
        }

        __device__ int ancestor_column_end(int body) const
        {
            return model.ancestor_column_offset[body + 1];
        }

        __device__ int ancestor_column(int index) const { return model.ancestor_columns[index]; }

        __device__ int crba_subtree_column_begin(int body) const
        {
            return model.subtree_column_offset[body];
        }

        __device__ int crba_subtree_column_end(int body) const
        {
            return model.subtree_column_offset[body + 1];
        }

        __device__ int crba_subtree_column(int index) const { return model.subtree_columns[index]; }

        __device__ int crba_subtree_child_offset(int body) const
        {
            return model.subtree_child_offset[body];
        }

        __device__ SpatialTransform<T>& minv_world_transform(int body)
        {
            if constexpr (!WorkspaceScratch) {
                if (scratch.world_transform != nullptr) {
                    return scratch.world_transform[scratch.index(static_cast<std::size_t>(body))];
                }
            }
            return element(workspace.world_transform, body);
        }

        __device__ SpatialMotion<T>& world_subspace(int velocity_index)
        {
            if constexpr (!WorkspaceScratch) {
                if (scratch.world_subspace != nullptr) {
                    return scratch
                        .world_subspace[scratch.index(static_cast<std::size_t>(velocity_index))];
                }
            }
            return element(workspace.world_subspace, velocity_index);
        }

        __device__ SpatialForce<T>& crba_subtree_force(int body, int local_column)
        {
            const std::size_t idx
                = static_cast<std::size_t>(model.subtree_column_offset[body]) + local_column;
            if constexpr (WorkspaceScratch) {
                return element(workspace.subtree_force, idx);
            } else {
                return scratch.subtree_force[scratch.index(idx)];
            }
        }

        __device__ int crba_subtree_total() const
        {
            return model.subtree_column_offset[model.njoints];
        }

        __device__ void clear_crba_subtree_force_at(int index)
        {
            if constexpr (WorkspaceScratch) {
                element(workspace.subtree_force, index) = SpatialForce<T> { };
            } else {
                scratch.subtree_force[scratch.index(static_cast<std::size_t>(index))]
                    = SpatialForce<T> { };
            }
        }

        __device__ void clear_crba_subtree_forces()
        {
            const int total = crba_subtree_total();
            for (int index = 0; index < total; ++index) {
                clear_crba_subtree_force_at(index);
            }
        }

        __device__ SpatialForce<T>& minv_world_u(int velocity_index)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.minv_u, velocity_index);
            } else {
                return scratch.minv_u[scratch.index(static_cast<std::size_t>(velocity_index))];
            }
        }

        __device__ SpatialForce<T>& minv_world_udinv(int velocity_index)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.minv_udinv, velocity_index);
            } else {
                return scratch.minv_udinv[scratch.index(static_cast<std::size_t>(velocity_index))];
            }
        }

        __device__ SpatialForce<T>& minv_fcrb(int body, int column)
        {
            const std::size_t idx
                = static_cast<std::size_t>(model.minv_carry_slot[body]) * model.nv + column;
            if constexpr (WorkspaceScratch) {
                return element(workspace.minv_fcrb, idx);
            } else {
                return scratch.minv_fcrb[scratch.index(idx)];
            }
        }

        __device__ const articulus::detail::TreeScheduleView& tree_schedule() const
        {
            return *workspace.tree_schedule;
        }

        __device__ SpatialForce<T>& minv_fcrb_level(int body, int column)
        {
            const std::size_t idx
                = static_cast<std::size_t>(workspace.tree_schedule->level_slot[body]) * model.nv
                + column;
            if constexpr (WorkspaceScratch) {
                return element(workspace.minv_fcrb, idx);
            } else {
                return scratch.minv_fcrb[scratch.index(idx)];
            }
        }

        // Minv works directly in its output.
        __device__ void minv_clear(T* Minv) const { clear_mass_matrix(Minv); }

        __device__ T& minv_entry(T* Minv, int row, int column) const
        {
            return matrix_element(Minv, static_cast<std::size_t>(row) * model.nv + column);
        }

        __device__ void minv_finish(T*) const { }

        __device__ SpatialMotion<T>& world_v(int body)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.world_v, body);
            } else {
                return scratch.world_v[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMotion<T>& world_a(int body)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.world_a, body);
            } else {
                return scratch.world_a[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMatrix6<T>& inertia6(int body)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.inertia6, body);
            } else {
                return scratch.inertia6[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMatrix6<T>& coriolis6(int body)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.coriolis6, body);
            } else {
                return scratch.coriolis6[scratch.index(static_cast<std::size_t>(body))];
            }
        }

        __device__ SpatialMatrix6<T>& tangent_inertia6(int body)
        {
            return element(workspace.tangent_inertia6, body);
        }

        __device__ SpatialMatrix6<T>& tangent_coriolis6(int body)
        {
            return element(workspace.tangent_coriolis6, body);
        }

        __device__ SpatialMotion<T>& coord_c0(int k)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.coord_c0, k);
            } else {
                return scratch.coord_c0[scratch.index(static_cast<std::size_t>(k))];
            }
        }

        __device__ SpatialMotion<T>& coord_dv(int k)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.coord_dv, k);
            } else {
                return scratch.coord_dv[scratch.index(static_cast<std::size_t>(k))];
            }
        }

        __device__ SpatialMotion<T>& coord_e(int k)
        {
            if constexpr (WorkspaceScratch) {
                return element(workspace.coord_e, k);
            } else {
                return scratch.coord_e[scratch.index(static_cast<std::size_t>(k))];
            }
        }

        __device__ void store_dtau_dq_entry(int row, int k, T value)
        {
            matrix_element(dtau_dq_output, static_cast<std::size_t>(row) * model.nv + k) = value;
        }

        __device__ void store_dtau_dv_entry(int row, int k, T value)
        {
            matrix_element(dtau_dv_output, static_cast<std::size_t>(row) * model.nv + k) = value;
        }

        __device__ void store_rnea_mass_entry(int row, int k, T value)
        {
            matrix_element(mass_matrix_output, static_cast<std::size_t>(row) * model.nv + k)
                = value;
            if (k != row) {
                matrix_element(mass_matrix_output, static_cast<std::size_t>(k) * model.nv + row)
                    = value;
            }
        }

        __device__ void add_rnea_mass_diagonal(int coordinate, T value)
        {
            matrix_element(mass_matrix_output,
                static_cast<std::size_t>(coordinate) * model.nv + coordinate) += value;
        }

        __device__ void store_dtau_dq(int body, int column, int k, T value)
        {
            store_dtau_dq_entry(model.v_index[body] + column, k, value);
        }

        __device__ void store_dtau_dv(int body, int column, int k, T value)
        {
            store_dtau_dv_entry(model.v_index[body] + column, k, value);
        }

        // A kernel cannot throw: fill this robot's entries of a dense output
        // with NaN.
        __device__ void poison_matrix(T* output) const
        {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (int entry = 0; entry < model.nv * model.nv; ++entry) {
                matrix_element(output, entry) = nan;
            }
        }

        // CRBA's dense mass-matrix output. Row-major per robot (matching the scalar backend),
        // robot-major across robots: M[(environment * nv + row) * nv + column].
        __device__ void clear_mass_matrix(T* M) const
        {
            const int nv = model.nv;
            for (int entry = 0; entry < nv * nv; ++entry) {
                matrix_element(M, static_cast<std::size_t>(entry)) = T(0);
            }
        }

        __device__ void store_mass_matrix_entry(T* M, int row, int column, T value) const
        {
            matrix_element(M, static_cast<std::size_t>(row) * model.nv + column) = value;
        }

        __device__ T tau(int body, int column) const
        {
            const int vi = model.v_index[body];
            return (vi >= 0 && tau_input != nullptr) ? tau_input[coordinate_entry(vi + column)]
                                                     : T(0);
        }

        __device__ void store_acceleration(int body, int column, T value)
        {
            const int vi = model.v_index[body];
            if (vi >= 0) {
                acceleration_output[coordinate_entry(vi + column)] = value;
            }
        }

        __device__ void reset_aba_joint(int body)
        {
            const int dimension = joint_dimension(body);
            if (dimension > 1) {
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        set_articulated_D_factor(body, row, column, T(0));
                    }
                }
            }
            for (int row = 0; row < dimension; ++row) {
                set_articulated_U(body, row, SpatialForce<T> { });
                set_articulated_u(body, row, T(0));
            }
            set_articulated_D_inverse_scalar(body, T(0));
        }

        // See the scalar context: the tolerance is a per-body, subtree-scaled
        // value computed by Model, so it holds for any unit system.
        // Gated by ARTICULUS_ENABLE_RUNTIME_VALIDATION like the host backends.
        __device__ bool valid_joint_inertia(int body, T value) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            return value > model.joint_inertia_tolerance[model.tolerance_index(body, environment)];
#else
            (void)body;
            (void)value;
            return true;
#endif
        }

        template <int N = 0, class Get, class Set>
        __device__ bool factor_joint_matrix_in_place(
            int body, int dimension, Get&& get, Set&& set) const
        {
#if !ARTICULUS_ENABLE_RUNTIME_VALIDATION
            (void)body;
            return articulus::detail::algorithm_core::unchecked_factor_joint_matrix_in_place<T, N>(
                dimension, get, set);
#else
            return articulus::detail::algorithm_core::checked_factor_joint_matrix_in_place<T, N>(
                dimension, get, set,
                model.joint_inertia_tolerance[model.tolerance_index(body, environment)]);
#endif
        }

        __device__ bool factor_joint_matrix(
            int body, const T* matrix, int dimension, T* factor) const
        {
#if !ARTICULUS_ENABLE_RUNTIME_VALIDATION
            (void)body;
            return articulus::detail::algorithm_core::unchecked_factor_joint_matrix(
                matrix, dimension, factor);
#else
            return articulus::detail::algorithm_core::checked_factor_joint_matrix(matrix, dimension,
                factor, model.joint_inertia_tolerance[model.tolerance_index(body, environment)]);
#endif
        }

        // A kernel cannot throw. Poison this robot's whole acceleration vector
        // (not only the failing joint, which would leave the other joints
        // looking valid) and leave every other robot untouched.
        __device__ void handle_aba_failure(int) const
        {
            if (acceleration_output == nullptr) {
                return;
            }
            for (int dof = 0; dof < model.nv; ++dof) {
                acceleration_output[coordinate_entry(dof)] = std::numeric_limits<T>::quiet_NaN();
            }
        }

        __device__ void finish_aba() const { }

        __device__ SpatialMotion<T> joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        __device__ SubspaceKind subspace_kind(int body, int column) const
        {
            return model.joint_subspace_kind[body * 6 + column];
        }

        __device__ SpatialMotion<T> joint_motion(int body, const T* input) const
        {
            const std::size_t base = static_cast<std::size_t>(env_for_input(input))
                * static_cast<std::size_t>(model.nv);
            return articulus::detail::algorithm_core::joint_motion_of<HasMimic>(model, body, input,
                [base](const T* array, int index) { return array[base + index]; });
        }

        __device__ SpatialMotion<T> joint_velocity(int body) const
        {
            return joint_motion(body, v_input);
        }

        __device__ SpatialMotion<T> joint_acceleration(int body) const
        {
            return joint_motion(body, a_input);
        }

        __device__ SpatialForce<T> external_force(int body)
        {
            if (contact_set != nullptr) {
                return body_external_force(body) + contact_wrench(body);
            }
            return body_external_force(body);
        }

        __device__ SpatialForce<T>& contact_wrench(int body)
        {
            return element(workspace.contact_wrench, body);
        }

        __device__ SpatialForce<T>& contact_tangent(int body)
        {
            return element(workspace.contact_tangent, body);
        }

        __device__ SpatialMotion<T>& contact_motion(int body)
        {
            return element(workspace.contact_motion, body);
        }

        __device__ SpatialForce<T>& constraint_force(int contact)
        {
            return element(workspace.constraint_force, contact);
        }

        __device__ SpatialForce<T>& constraint_base_force(int contact)
        {
            return element(workspace.constraint_base_force, contact);
        }

        __device__ SpatialMotion<T>& constraint_offset(int contact)
        {
            return element(workspace.constraint_offset, contact);
        }

        __device__ T constraint_reference(int contact, int entry) const
        {
            return constraint_references[robot_entry(
                static_cast<std::size_t>(contact * 7 + entry), contact_set->count * 7)];
        }

        __device__ T& coordinate(T* array, int index) const
        {
            return array[coordinate_entry(index)];
        }

        // The mass solve's residual is the step buffer, b (null is zero), and so is its result.
        __device__ void constraint_step_begin(const T* b)
        {
            for (int i = 0; i < model.nv; ++i) {
                coordinate(constraint_step_data, i)
                    = b != nullptr ? coordinate(const_cast<T*>(b), i) : T(0);
            }
            dtau_output = constraint_step_data;
            ddq_output = constraint_step_data;
        }

        __device__ void constraint_step_store(T* x) const
        {
            for (int i = 0; i < model.nv; ++i) {
                coordinate(x, i) = coordinate(constraint_step_data, i);
            }
        }

        __device__ void constraint_step_from(T* x, const T* base) const
        {
            for (int i = 0; i < model.nv; ++i) {
                coordinate(x, i)
                    = coordinate(const_cast<T*>(base), i) + coordinate(constraint_step_data, i);
            }
        }

        __device__ void constraint_copy(T* target, const T* source) const
        {
            for (int i = 0; i < model.nv; ++i) {
                coordinate(target, i) = coordinate(const_cast<T*>(source), i);
            }
        }

        // rhs = x - rhs (null x is zero).
        __device__ void constraint_subtract_from(T* rhs, const T* x) const
        {
            for (int i = 0; i < model.nv; ++i) {
                coordinate(rhs, i)
                    = (x != nullptr ? coordinate(const_cast<T*>(x), i) : T(0)) - coordinate(rhs, i);
            }
        }

        __device__ bool constraint_converged(T norm, T tolerance) const
        {
            return norm <= tolerance;
        }

        __device__ bool constraint_stalled(T norm, T previous, T stall, T tolerance) const
        {
            return norm > tolerance && norm > stall * previous;
        }

        // Contact `contact`'s frame transform from the world, 12 values (E row by row, then r),
        // `frames[(contact * 12 + entry) * batch_size + environment]`.
        __device__ void store_constraint_frame(
            T* frames, int contact, const SpatialTransform<T>& W) const
        {
            const std::size_t base = static_cast<std::size_t>(contact * 12);
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size);
            for (int k = 0; k < 9; ++k) {
                frames[(base + k) * B + environment] = W.E.v[k];
            }
            for (int k = 0; k < 3; ++k) {
                frames[(base + 9 + k) * B + environment] = W.r[k];
            }
        }

        __device__ T contact_value(const T* array, int entry) const
        {
            return array[static_cast<std::size_t>(env_for_input(array))
                    * static_cast<std::size_t>(contact_set->force_dimension)
                + static_cast<std::size_t>(entry)];
        }

        __device__ T& contact_value(T* array, int entry) const
        {
            return array[robot_entry(
                static_cast<std::size_t>(entry), contact_set->force_dimension)];
        }

        __device__ void store_contact_value(T* array, int entry, T value) const
        {
            array[robot_entry(static_cast<std::size_t>(entry), contact_set->force_dimension)]
                = value;
        }

        // Jc[(environment * nv + coordinate) * force_dimension + row] += value, a mimic column onto
        // its source's.
        __device__ void add_contact_jacobian_entry(
            T* Jc, int row, int body, int column, T value) const
        {
            int coordinate = model.v_index[body] + column;
            if constexpr (HasMimic) {
                if (model.mimic_source[body] >= 0) {
                    coordinate = model.v_index[model.mimic_source[body]];
                    value *= model.mimic_multiplier[body];
                }
            }
            const std::size_t entry
                = static_cast<std::size_t>(coordinate) * contact_set->force_dimension + row;
            Jc[robot_entry(
                entry, static_cast<std::size_t>(model.nv) * contact_set->force_dimension)] += value;
        }

        __device__ void add_dtau_dq_entry(int row, int k, T value)
        {
            matrix_element(dtau_dq_output, static_cast<std::size_t>(row) * model.nv + k) += value;
        }

        __device__ SpatialForce<T> body_external_force(int body) const
        {
            if (external_forces == nullptr) {
                return SpatialForce<T> { };
            }
            const T* f = external_forces
                + robot_entry(static_cast<std::size_t>(body) * 6,
                    static_cast<std::size_t>(model.njoints) * 6);
            return { { f[0], f[1], f[2] }, { f[3], f[4], f[5] } };
        }

        // Mimic hooks (see core/rnea.hpp project_mimic_torques).
        __device__ int mimic_count() const { return model.nmimic; }

        __device__ void accumulate_mimic_torque(int index)
        {
            const int body = model.mimic_bodies[index];
            tau_output[coordinate_entry(model.v_index[model.mimic_source[body]])]
                += model.mimic_multiplier[body]
                * articulus::detail::algorithm_core::motion_force_dot(
                    model.joint_subspaces[body * 6], force(body));
        }

        // Mimic clusters (see the scalar context): one contiguous scratch region per robot.
        __device__ const ModelView<T>& mimic_view() const { return model; }

        __device__ SpatialForce<T>* mimic_ub() const
        {
            return workspace.mimic_force
                + static_cast<std::size_t>(environment) * 2 * workspace.mimic_layout.k;
        }

        __device__ SpatialForce<T>* mimic_ustar() const
        {
            return mimic_ub() + workspace.mimic_layout.k;
        }

        __device__ T* mimic_scalars() const
        {
            const std::size_t per_robot = 2 * static_cast<std::size_t>(workspace.mimic_layout.k2)
                + 2 * static_cast<std::size_t>(workspace.mimic_layout.k) + model.ncluster
                + workspace.mimic_layout.tmp + workspace.mimic_layout.e + workspace.mimic_layout.y;
            return workspace.mimic_scalar + static_cast<std::size_t>(environment) * per_robot;
        }

        __device__ T* mimic_dacc() const { return mimic_scalars(); }
        __device__ T* mimic_dstar() const { return mimic_scalars() + workspace.mimic_layout.k2; }
        __device__ T* mimic_eacc() const { return mimic_scalars() + 2 * workspace.mimic_layout.k2; }

        __device__ T* mimic_estar() const
        {
            return mimic_scalars() + 2 * workspace.mimic_layout.k2 + workspace.mimic_layout.k;
        }

        __device__ T* mimic_value() const
        {
            return mimic_scalars() + 2 * workspace.mimic_layout.k2 + 2 * workspace.mimic_layout.k;
        }

        __device__ T* mimic_tmp() const { return mimic_value() + model.ncluster; }
        __device__ T* mimic_minv_e() const { return mimic_tmp() + workspace.mimic_layout.tmp; }
        __device__ T* mimic_minv_y() const { return mimic_minv_e() + workspace.mimic_layout.e; }
        __device__ const int* mimic_sq_offset() const { return workspace.mimic_layout.sq_offset; }

        __device__ const int* mimic_minv_e_offset() const
        {
            return workspace.mimic_layout.e_offset;
        }

        __device__ const int* mimic_minv_start() const { return workspace.mimic_layout.start; }

        // With validation off nothing is checked, as valid_joint_inertia(): a pivot that is not
        // positive then gives a NaN factor rather than a half-factored block.
        __device__ bool cluster_positive(T value) const
        {
            return articulus::detail::algorithm_core::cluster_pivot_positive(value);
        }

        __device__ T cluster_sqrt(T value) const { return math::sqrt(value); }

        __device__ void store_torque(int body, int column, T value)
        {
            tau_output[coordinate_entry(model.v_index[body] + column)] = value;
        }

        // See core/joint_dynamics.hpp.
        __device__ T coordinate_value(const T* input, int coordinate) const
        {
            return input[static_cast<std::size_t>(env_for_input(input))
                    * static_cast<std::size_t>(model.nv)
                + static_cast<std::size_t>(coordinate)];
        }

        __device__ T aba_torque(int body, int column) const
        {
            T value = tau(body, column);
            if (model.damping != nullptr || model.friction != nullptr) {
                const int vi = model.v_index[body] + column;
                value -= model.joint_passive_torque(vi, environment, coordinate_value(v_input, vi));
            }
            return value;
        }

        __device__ bool has_joint_dynamics() const { return model.has_joint_dynamics(); }
        __device__ bool has_armature() const { return model.armature != nullptr; }

        __device__ T joint_armature(int body, int column) const
        {
            return model.joint_armature(model.v_index[body] + column, environment);
        }

        __device__ T joint_passive_slope(int body, int column) const
        {
            const int vi = model.v_index[body] + column;
            return v_input != nullptr
                ? model.joint_passive_slope(vi, environment, coordinate_value(v_input, vi))
                : T(0);
        }

        __device__ T joint_dynamics_torque(int body, int column) const
        {
            return articulus::detail::algorithm_core::joint_dynamics_torque_of(model, body, column,
                environment, v_input, a_input,
                [this](const T* array, int index) { return coordinate_value(array, index); });
        }

        __device__ T joint_dynamics_torque_tangent(int body, int column) const
        {
            return articulus::detail::algorithm_core::joint_dynamics_torque_tangent_of(model, body,
                column, environment, dv_input, da_input,
                dv_input != nullptr ? joint_passive_slope(body, column) : T(0),
                [this](const T* array, int index) { return coordinate_value(array, index); });
        }

        __device__ void add_torque(int body, int column, T value)
        {
            tau_output[coordinate_entry(model.v_index[body] + column)] += value;
        }

        __device__ void add_torque_tangent(int body, int column, T value)
        {
            dtau_output[coordinate_entry(model.v_index[body] + column)] += value;
        }

        __device__ void add_mass_matrix_diagonal(T* M, int coordinate, T value) const
        {
            const int nv = model.nv;
            matrix_element(M, static_cast<std::size_t>(coordinate) * nv + coordinate) += value;
        }

        __device__ void add_dtau_dv_diagonal(int coordinate, T value)
        {
            matrix_element(dtau_dv_output,
                static_cast<std::size_t>(coordinate) * model.nv + coordinate) += value;
        }

        // Frame arrays of frame_kinematics, robot-major with frame_blocks blocks of `entries`
        // values per robot: array[environment * frame_blocks * entries + index * entries + entry].
        int frame_blocks { 0 };

        __device__ std::size_t frame_array_index(int index, int entries, int entry) const
        {
            return robot_entry(static_cast<std::size_t>(index) * entries + entry,
                static_cast<std::size_t>(frame_blocks) * entries);
        }

        __device__ int jacobian_coordinate(int body, int column) const
        {
            return articulus::detail::algorithm_core::jacobian_coordinate_of<HasMimic>(
                model.mimic_source, model.v_index, body, column);
        }

        __device__ T jacobian_weight(int body) const
        {
            return articulus::detail::algorithm_core::jacobian_weight_of<HasMimic, T>(
                model.mimic_source, model.mimic_multiplier, body);
        }

        __device__ void add_frame_motion(T* array, int index, const SpatialMotion<T>& motion)
        {
            array[frame_array_index(index, 6, 0)] += motion.angular.x;
            array[frame_array_index(index, 6, 1)] += motion.angular.y;
            array[frame_array_index(index, 6, 2)] += motion.angular.z;
            array[frame_array_index(index, 6, 3)] += motion.linear.x;
            array[frame_array_index(index, 6, 4)] += motion.linear.y;
            array[frame_array_index(index, 6, 5)] += motion.linear.z;
        }

        __device__ void add_frame_vector(T* array, int index, const Vec3<T>& value)
        {
            array[frame_array_index(index, 3, 0)] += value.x;
            array[frame_array_index(index, 3, 1)] += value.y;
            array[frame_array_index(index, 3, 2)] += value.z;
        }

        __device__ Vec3<T> load_frame_vector(const T* array, int index) const
        {
            return { array[frame_array_index(index, 3, 0)], array[frame_array_index(index, 3, 1)],
                array[frame_array_index(index, 3, 2)] };
        }

        __device__ T load_vector_entry(const T* array, int entry) const
        {
            return array[frame_array_index(0, 3, entry)];
        }

        __device__ T load_frame_entry(const T* array, int index, int entries, int entry) const
        {
            return array[frame_array_index(index, entries, entry)];
        }

        __device__ void add_frame_entry(T* array, int index, int entries, int entry, T value) const
        {
            array[frame_array_index(index, entries, entry)] += value;
        }

        __device__ void store_frame_entry(
            T* array, int index, int entries, int entry, T value) const
        {
            array[frame_array_index(index, entries, entry)] = value;
        }

        // One coordinate of a coordinate array laid out as v_input.
        __device__ T input_coordinate(const T* input, int body, int column) const
        {
            return coordinate_value(input, model.v_index[body] + column);
        }

        __device__ SpatialForce<T> load_frame_force(const T* array, int index) const
        {
            const std::size_t base = (static_cast<std::size_t>(env_for_input(array))
                                             * static_cast<std::size_t>(frame_blocks)
                                         + static_cast<std::size_t>(index))
                * 6;
            return { { array[base + 0], array[base + 1], array[base + 2] },
                { array[base + 3], array[base + 4], array[base + 5] } };
        }

        __device__ void store_frame_motion(T* array, int index, const SpatialMotion<T>& motion)
        {
            array[frame_array_index(index, 6, 0)] = motion.angular.x;
            array[frame_array_index(index, 6, 1)] = motion.angular.y;
            array[frame_array_index(index, 6, 2)] = motion.angular.z;
            array[frame_array_index(index, 6, 3)] = motion.linear.x;
            array[frame_array_index(index, 6, 4)] = motion.linear.y;
            array[frame_array_index(index, 6, 5)] = motion.linear.z;
        }

        __device__ void store_frame_pose(T* array, int index, const SE3<T>& pose)
        {
            const Mat3<T>& rotation = pose.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                array[frame_array_index(index, 12, entry)] = rotation.v[entry];
            }
            array[frame_array_index(index, 12, 9)] = pose.translation.x;
            array[frame_array_index(index, 12, 10)] = pose.translation.y;
            array[frame_array_index(index, 12, 11)] = pose.translation.z;
        }

        __device__ SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        __device__ SpatialMotion<T>& frame_velocity(int frame)
        {
            return workspace
                .frame_v[static_cast<std::size_t>(frame) * workspace.batch_size + environment];
        }

        __device__ SpatialMotion<T>& frame_acceleration(int frame)
        {
            return workspace
                .frame_a[static_cast<std::size_t>(frame) * workspace.batch_size + environment];
        }

        // rnea_jvp() tangent companions (Batch::ensure_jvp_scratch_storage), one spatial
        // quantity per body, indexed exactly like velocity()/acceleration()/force() above.
        __device__ SpatialMotion<T>& tangent_velocity(int body)
        {
            return scratch.jvp_tangent_velocity[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialMotion<T>& tangent_acceleration(int body)
        {
            return scratch.jvp_tangent_acceleration[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialForce<T>& tangent_force(int body)
        {
            return scratch.jvp_tangent_force[scratch.index(static_cast<std::size_t>(body))];
        }

        // joint_motion()'s mimic-aware subspace contraction, reused verbatim for the
        // tangent inputs (see the scalar context).
        __device__ SpatialMotion<T> joint_motion_tangent(int body) const
        {
            return dq_input != nullptr ? joint_motion(body, dq_input) : SpatialMotion<T> { };
        }

        __device__ SpatialMotion<T> joint_velocity_tangent(int body) const
        {
            return dv_input != nullptr ? joint_motion(body, dv_input) : SpatialMotion<T> { };
        }

        // nullptr reads as a zero tangent (aba_jvp()/inverse_mass_matvec() use this:
        // da = 0 there by construction).
        __device__ SpatialMotion<T> joint_acceleration_tangent(int body) const
        {
            return da_input != nullptr ? joint_motion(body, da_input) : SpatialMotion<T> { };
        }

        __device__ SpatialForce<T> external_force_tangent(int body)
        {
            if (contact_set != nullptr) {
                return body_external_force_tangent(body) + contact_tangent(body);
            }
            return body_external_force_tangent(body);
        }

        __device__ SpatialForce<T> body_external_force_tangent(int body) const
        {
            if (external_force_tangents == nullptr) {
                return SpatialForce<T> { };
            }
            const T* f = external_force_tangents
                + robot_entry(static_cast<std::size_t>(body) * 6,
                    static_cast<std::size_t>(model.njoints) * 6);
            return { { f[0], f[1], f[2] }, { f[3], f[4], f[5] } };
        }

        __device__ void store_torque_tangent(int body, int column, T value)
        {
            dtau_output[coordinate_entry(model.v_index[body] + column)] = value;
        }

        // Mimic hook, mirroring accumulate_mimic_torque() above: the tangent of the
        // generalized force on an independent coordinate is its own joint force
        // tangent plus multiplier * (s_m . tangent_force_m) of each mimic body it
        // drives (see algorithm_core::project_mimic_torques_jvp).
        __device__ void accumulate_mimic_torque_tangent(int index)
        {
            const int body = model.mimic_bodies[index];
            dtau_output[coordinate_entry(model.v_index[model.mimic_source[body]])]
                += model.mimic_multiplier[body]
                * articulus::detail::algorithm_core::motion_force_dot(
                    model.joint_subspaces[body * 6], tangent_force(body));
        }

        // aba_jvp()'s matrix-free mass solve reads its residual r = dtau - g back out
        // of dtau_output, which rnea_jvp's tangent pass left holding g and the
        // *_jvp_tangent() entry point then overwrites in place with r (see the scalar
        // context).
        __device__ T residual_component(int body, int column) const
        {
            return dtau_output[coordinate_entry(model.v_index[body] + column)];
        }

        __device__ void store_ddq(int body, int column, T value)
        {
            const int vi = model.v_index[body];
            if (vi >= 0) {
                ddq_output[coordinate_entry(vi + column)] = value;
            }
        }

        // A kernel cannot throw: like handle_aba_failure(), but for a caller-given
        // nv-length batch buffer (aba_jvp()/inverse_mass_matvec()'s own da/Mx
        // output) instead of acceleration_output -- that buffer is poisoned already by
        // the time the JVP's own matrix-free solve runs, but the JVP answer computed
        // from it needs its own, separate poisoning pass over its own buffer.
        __device__ void poison(T* buffer) const
        {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (int dof = 0; dof < model.nv; ++dof) {
                buffer[coordinate_entry(dof)] = nan;
            }
        }

        // rnea_vjp()/aba_vjp() reverse-mode accessors (Batch::ensure_vjp_scratch_storage),
        // one spatial quantity per body, indexed exactly like tangent_velocity()/
        // tangent_acceleration()/tangent_force() above. A mimic body has no
        // independent coordinate of its own, so every configuration/velocity/
        // acceleration cotangent it would otherwise write to its own column instead
        // scales by its multiplier and lands on its source's column (the adjoint of
        // q_mimic = multiplier * q_source + offset); `column` is always 0 for a mimic
        // body (mimic joints are always scalar).
        __device__ SpatialMotion<T>& force_cotangent(int body)
        {
            return scratch.vjp_force_cotangent[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialForce<T>& velocity_cotangent(int body)
        {
            return scratch.vjp_velocity_cotangent[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialForce<T>& acceleration_cotangent(int body)
        {
            return scratch
                .vjp_acceleration_cotangent[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ T tau_bar(int body, int column) const
        {
            return tau_bar_input[coordinate_entry(model.v_index[body] + column)];
        }

        // aba_vjp() only: the cotangent on aba()'s own output a.
        __device__ T acceleration_bar(int body, int column) const
        {
            return acceleration_bar_input[coordinate_entry(model.v_index[body] + column)];
        }

        // The number of columns the reverse traversal's cross-product
        // (configuration-dependence) terms iterate over at `body`: 1 for a mimic body
        // (it still has one real scalar joint, just no independent slot),
        // joint_dimension(body) otherwise.
        __device__ int vjp_dimension(int body) const
        {
            if constexpr (HasMimic) {
                if (model.mimic_source[body] >= 0) {
                    return 1;
                }
            }
            return joint_dimension(body);
        }

        __device__ void accumulate_coordinate_cotangent(
            T* output, int body, int column, T value) const
        {
            if (output == nullptr) {
                return;
            }
            if constexpr (HasMimic) {
                if (model.mimic_source[body] >= 0) {
                    output[coordinate_entry(model.v_index[model.mimic_source[body]])]
                        += model.mimic_multiplier[body] * value;
                    return;
                }
            }
            output[coordinate_entry(model.v_index[body] + column)] += value;
        }

        __device__ void accumulate_q_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(q_bar_output, body, column, value);
        }

        __device__ void accumulate_v_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(v_bar_output, body, column, value);
        }

        __device__ void accumulate_a_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(a_bar_output, body, column, value);
        }

        // aba_vjp() only: negates an already-accumulated q_bar_output/v_bar_output
        // entry in place (see detail/core/aba_vjp.hpp). Only ever called for an
        // ordinary (non-mimic) body/column, so a direct index is safe here.
        __device__ void negate_q_bar(int body, int column)
        {
            if (q_bar_output == nullptr) {
                return;
            }
            const std::size_t index = coordinate_entry(model.v_index[body] + column);
            q_bar_output[index] = -q_bar_output[index];
        }

        __device__ void negate_v_bar(int body, int column)
        {
            if (v_bar_output == nullptr) {
                return;
            }
            const std::size_t index = coordinate_entry(model.v_index[body] + column);
            v_bar_output[index] = -v_bar_output[index];
        }

        __device__ void negate_a_bar(int body, int column)
        {
            if (a_bar_output == nullptr) {
                return;
            }
            const std::size_t index = coordinate_entry(model.v_index[body] + column);
            a_bar_output[index] = -a_bar_output[index];
        }

        // Seeds a mimic body's own force_cotangent from its source's tau_bar (the
        // reverse of accumulate_mimic_torque's tau_output[source] += multiplier *
        // S_m . f_m): run once, before the main reverse pass, so the mimic body's own
        // seed is present when the main pass reaches it.
        __device__ void expand_mimic_force_cotangent(int index)
        {
            const int body = model.mimic_bodies[index];
            force_cotangent(body) += model.joint_subspaces[body * 6]
                * (model.mimic_multiplier[body] * tau_bar(model.mimic_source[body], 0));
        }

        // --- Parameter regressor & differentiation hooks ---

        __device__ T body_mass(int body) const
        {
            if constexpr (PrecomputedInertia) {
                return model.inertia[body].mass;
            } else {
                return model.compact_inertia[model.inertia_index(body, environment)].mass;
            }
        }

        __device__ Vec3<T> body_first_moment(int body) const
        {
            if constexpr (PrecomputedInertia) {
                return model.inertia[body].center * model.inertia[body].mass;
            } else {
                const auto& I = model.compact_inertia[model.inertia_index(body, environment)];
                return I.center * I.mass;
            }
        }

        __device__ SpatialTransform<T> body_xtree(int body) const
        {
            return model.xtree_of(body, environment);
        }

        __device__ bool has_parameter_tangents() const
        {
            return param_tangents != nullptr && !param_tangents->empty();
        }

        __device__ void set_parameter_gravity_and_passive(bool gravity_active, bool passive_active)
        {
            parameter_gravity_active = gravity_active;
            parameter_passive_active = passive_active;
        }

        __device__ bool has_placement_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_placement();
        }

        __device__ bool has_inertia_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_inertia();
        }

        __device__ bool has_gravity_tangent() const
        {
            return parameter_gravity_active && param_tangents != nullptr
                && param_tangents->gravity != nullptr;
        }

        __device__ bool has_parameter_joint_dynamics_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_joint_dynamics();
        }

        __device__ SpatialMotion<T> placement_motion_tangent(int body) const
        {
            return parameter_placement_motion_tangent(
                model, *param_tangents, environment, body, xup(body), body_xtree(body));
        }

        __device__ SpatialMotion<T> root_acceleration_tangent_value() const
        {
            return parameter_gravity_root_tangent(*param_tangents, environment);
        }

        __device__ SpatialForce<T> inertia_tangent_force(
            int body, const SpatialMotion<T>& velocity, const SpatialMotion<T>& acceleration) const
        {
            return parameter_inertia_tangent_force<PrecomputedInertia>(
                model, *param_tangents, environment, environment, body, velocity, acceleration);
        }

        __device__ void add_parameter_joint_dynamics_tangents()
        {
            detail::add_parameter_joint_dynamics_tangents(model, *param_tangents,
                parameter_passive_active, v_input, env_for_input(v_input), a_input,
                env_for_input(a_input), environment, environment, dtau_output);
        }

        __device__ bool has_parameter_cotangents() const
        {
            return param_cotangents != nullptr && !param_cotangents->empty();
        }

        __device__ bool has_placement_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_placement();
        }

        __device__ bool has_inertia_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_inertia();
        }

        __device__ bool has_gravity_cotangent() const
        {
            return parameter_gravity_active && param_cotangents != nullptr
                && param_cotangents->gravity != nullptr;
        }

        __device__ bool has_parameter_joint_dynamics_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_joint_dynamics();
        }

        __device__ void accumulate_inertia_cotangent(int body, const SpatialMotion<T>& velocity,
            const SpatialMotion<T>& acceleration, const SpatialMotion<T>& force_bar)
        {
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t e = static_cast<std::size_t>(environment);
            T pi_bar[10];
            body_regressor_transpose_mul(velocity, acceleration, force_bar, pi_bar);
            if (param_cotangents->inertial_params != nullptr) {
                T* dst = param_cotangents->inertial_params + (e * nb + body) * 10;
                for (int k = 0; k < 10; ++k) {
                    dst[k] += pi_bar[k];
                }
            }
            if (param_cotangents->has_physical_inertia()) {
                const T mass = body_mass(body);
                const Vec3<T> center = [&]() {
                    if constexpr (PrecomputedInertia) {
                        return model.inertia[body].center;
                    } else {
                        return model.compact_inertia[model.inertia_index(body, environment)].center;
                    }
                }();
                T m_bar { };
                Vec3<T> c_bar { };
                T ic_bar[6] { };
                standard_to_physical_cotangent(mass, center, pi_bar, m_bar, c_bar, ic_bar);
                if (param_cotangents->mass != nullptr) {
                    param_cotangents->mass[e * nb + body] += m_bar;
                }
                if (param_cotangents->com != nullptr) {
                    T* dst = param_cotangents->com + (e * nb + body) * 3;
                    dst[0] += c_bar.x;
                    dst[1] += c_bar.y;
                    dst[2] += c_bar.z;
                }
                if (param_cotangents->inertia_com != nullptr) {
                    T* dst = param_cotangents->inertia_com + (e * nb + body) * 6;
                    for (int k = 0; k < 6; ++k) {
                        dst[k] += ic_bar[k];
                    }
                }
            }
        }

        __device__ void accumulate_placement_cotangent(int body, const SpatialForce<T>& xi_bar)
        {
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t e = static_cast<std::size_t>(environment);
            SpatialForce<T> eta_bar { };
            Vec3<T> p0_bar { };
            const bool want_eta = param_cotangents->placements != nullptr;
            const bool want_p0 = param_cotangents->translations != nullptr;
            body_wrench_to_placement_cotangent(xup(body), body_xtree(body), xi_bar,
                want_eta ? &eta_bar : nullptr, want_p0 ? &p0_bar : nullptr);
            if (want_eta) {
                T* dst = param_cotangents->placements + (e * nb + body) * 6;
                dst[0] += eta_bar.torque.x;
                dst[1] += eta_bar.torque.y;
                dst[2] += eta_bar.torque.z;
                dst[3] += eta_bar.force.x;
                dst[4] += eta_bar.force.y;
                dst[5] += eta_bar.force.z;
            }
            if (want_p0) {
                T* dst = param_cotangents->translations + (e * nb + body) * 3;
                dst[0] += p0_bar.x;
                dst[1] += p0_bar.y;
                dst[2] += p0_bar.z;
            }
        }

        __device__ void accumulate_gravity_cotangent(int body, const SpatialForce<T>& accel_bar)
        {
            const SpatialForce<T> parent_bar = xup(body).apply_force_to_parent(accel_bar);
            T* dst = param_cotangents->gravity + static_cast<std::size_t>(environment) * 3;
            dst[0] -= parent_bar.force.x;
            dst[1] -= parent_bar.force.y;
            dst[2] -= parent_bar.force.z;
        }

        __device__ void accumulate_parameter_joint_dynamics_cotangents()
        {
            const int nv = model.nv;
            const bool do_armature = param_cotangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_cotangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active
                && param_cotangents->friction != nullptr && v_input != nullptr
                && model.friction_velocity != nullptr;
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            const std::size_t nv_sz = static_cast<std::size_t>(nv);
            const std::size_t e = static_cast<std::size_t>(environment);
            const std::size_t v_env = static_cast<std::size_t>(env_for_input(v_input));
            const std::size_t a_env = static_cast<std::size_t>(env_for_input(a_input));
            const int param_robot = model.parameter_robot(environment);
            for (int k = 0; k < nv; ++k) {
                const T tb = tau_bar_input[e * nv_sz + k];
                if (do_armature) {
                    param_cotangents->armature[e * nv_sz + k] += a_input[a_env * nv_sz + k] * tb;
                }
                if (do_damping) {
                    param_cotangents->damping[e * nv_sz + k] += v_input[v_env * nv_sz + k] * tb;
                }
                if (do_friction) {
                    const T vel = v_input[v_env * nv_sz + k];
                    const T scale = model.friction_velocity[static_cast<std::size_t>(param_robot)
                            * model.friction_stride
                        + k];
                    param_cotangents->friction[e * nv_sz + k]
                        += (vel / math::sqrt(vel * vel + scale * scale)) * tb;
                }
            }
        }

        __device__ void negate_all_parameter_cotangents()
        {
            if (param_cotangents == nullptr) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t e = static_cast<std::size_t>(environment);
            const auto neg = [e](T* ptr, std::size_t stride) {
                if (ptr == nullptr) {
                    return;
                }
                T* row = ptr + e * stride;
                for (std::size_t i = 0; i < stride; ++i) {
                    row[i] = -row[i];
                }
            };
            neg(param_cotangents->mass, nb);
            neg(param_cotangents->com, nb * 3);
            neg(param_cotangents->inertia_com, nb * 6);
            neg(param_cotangents->inertial_params, nb * 10);
            neg(param_cotangents->placements, nb * 6);
            neg(param_cotangents->translations, nb * 3);
            neg(param_cotangents->gravity, 3);
            neg(param_cotangents->armature, nv);
            neg(param_cotangents->damping, nv);
            neg(param_cotangents->friction, nv);
        }

        __device__ void fill_parameter_cotangents_for_env(T value)
        {
            if (param_cotangents == nullptr) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t e = static_cast<std::size_t>(environment);
            const auto fill = [e, value](T* ptr, std::size_t stride) {
                if (ptr == nullptr) {
                    return;
                }
                T* row = ptr + e * stride;
                for (std::size_t i = 0; i < stride; ++i) {
                    row[i] = value;
                }
            };
            fill(param_cotangents->mass, nb);
            fill(param_cotangents->com, nb * 3);
            fill(param_cotangents->inertia_com, nb * 6);
            fill(param_cotangents->inertial_params, nb * 10);
            fill(param_cotangents->placements, nb * 6);
            fill(param_cotangents->translations, nb * 3);
            fill(param_cotangents->gravity, 3);
            fill(param_cotangents->armature, nv);
            fill(param_cotangents->damping, nv);
            fill(param_cotangents->friction, nv);
        }
    };

    template <class T>
    inline void validate_cuda_parameter_tangents(const ModelView<T>& model,
        const ParameterTangents<T>& tangents, bool require_friction_scale = true)
    {
        if (tangents.inertial_params != nullptr && tangents.has_physical_inertia()) {
            throw std::invalid_argument(
                "ParameterTangents: inertial_params is mutually exclusive with physical "
                "(mass, com, inertia_com) tangent pointers");
        }
        if (require_friction_scale && tangents.friction != nullptr
            && model.friction_velocity == nullptr) {
            throw std::invalid_argument(
                "ParameterTangents: friction tangent requires friction velocity scale on model or "
                "batch");
        }
    }

    template <class T>
    inline void validate_cuda_parameter_cotangents(const ModelView<T>& model,
        const ParameterCotangents<T>& cotangents, bool require_friction_scale = true)
    {
        if (require_friction_scale && cotangents.friction != nullptr
            && model.friction_velocity == nullptr) {
            throw std::invalid_argument(
                "ParameterCotangents: friction cotangent requires friction velocity scale on model "
                "or batch");
        }
    }

    template <class T>
    inline void zero_cuda_parameter_cotangents(const ParameterCotangents<T>& cotangents,
        int batch_size, int nb, int nv, cudaStream_t stream)
    {
        if (batch_size <= 0 || cotangents.empty()) {
            return;
        }
        const std::size_t B = static_cast<std::size_t>(batch_size);
        const auto z = [&](T* ptr, std::size_t per_robot) {
            if (ptr != nullptr && per_robot > 0) {
                check(cudaMemsetAsync(ptr, 0, B * per_robot * sizeof(T), stream),
                    "cudaMemsetAsync parameter cotangents");
            }
        };
        z(cotangents.mass, static_cast<std::size_t>(nb));
        z(cotangents.com, static_cast<std::size_t>(nb) * 3);
        z(cotangents.inertia_com, static_cast<std::size_t>(nb) * 6);
        z(cotangents.inertial_params, static_cast<std::size_t>(nb) * 10);
        z(cotangents.placements, static_cast<std::size_t>(nb) * 6);
        z(cotangents.translations, static_cast<std::size_t>(nb) * 3);
        z(cotangents.gravity, 3);
        z(cotangents.armature, static_cast<std::size_t>(nv));
        z(cotangents.damping, static_cast<std::size_t>(nv));
        z(cotangents.friction, static_cast<std::size_t>(nv));
    }

    // Points a kernel's context at the constrained dynamics' scratch.
    template <class Context>
    __device__ void attach_constraints(
        Context& context, const typename Context::scalar_type* references)
    {
        context.constraint_step_data = context.workspace.constraint_step;
        context.constraint_base_data = context.workspace.constraint_base;
        context.constraint_references = references;
    }

    // Points a kernel's context at the batch's contacts, when it has a set.
    template <class Context> __device__ void attach_contacts(Context& context)
    {
        if (!context.workspace.has_contacts) {
            return;
        }
        context.contact_set = context.workspace.contact_set_device;
        context.contact_forces = context.workspace.contact_forces;
        context.contact_force_tangents = context.workspace.contact_force_tangents;
        context.contact_force_cotangents = context.workspace.contact_force_cotangents;
    }

    // The root's spatial acceleration, -g, that puts robot `env`'s gravity into the recursions.
    template <class T>
    inline __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
    {
        return SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) };
    }

} // namespace articulus::cuda::detail
