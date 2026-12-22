#pragma once

#include <articulus/algorithm/detail/core/dynamics_context_helpers.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/workspace.hpp>
#include <articulus/model/contacts.hpp>

#include <limits>
#include <stdexcept>

namespace articulus::detail
{

    template <class T, bool HasMimic = false> struct DynamicsContext
    {
        static constexpr bool has_mimic = HasMimic;
        static constexpr bool maps_pairs = HasMimic;
        using value_type = T;
        using scalar_type = T;

        const ModelView<T>& model;
        const T* v_input;
        const T* a_input;
        SpatialTransform<T>* xup_data;
        SpatialMotion<T>* velocity_data;
        SpatialMotion<T>* acceleration_data;
        SpatialMotion<T>* c_data;
        SpatialMotion<T>* frame_velocity_data;
        SpatialMotion<T>* frame_acceleration_data;
        SpatialForce<T>* force_data { nullptr };
        const SpatialForce<T>* external_forces { nullptr };
        T* tau_output { nullptr };
        const T* tau_input { nullptr };
        T* acceleration_output { nullptr };
        SpatialMatrix6<T>* articulated_inertia_data { nullptr };
        SpatialForce<T>* articulated_U_data { nullptr };
        SpatialForce<T>* articulated_bias_data { nullptr };
        T* articulated_D_factor_data { nullptr };
        T* articulated_D_inverse_scalar_data { nullptr };
        T* articulated_u_data { nullptr };
        SpatialForce<T>* crba_subtree_force_data { nullptr };
        const int* crba_subtree_column_offset_data { nullptr };
        const int* crba_subtree_columns_data { nullptr };
        const int* crba_subtree_child_offset_data { nullptr };
        SpatialInertia<T>* crba_composite_inertia_data { nullptr };
        // inverse_mass_matrix() pass-3 scratch: rows of nv, body `b` in row
        // inverse_mass_matrix_carry_slot_data[b] (see Workspace::inverse_mass_matrix_fcrb).
        SpatialForce<T>* inverse_mass_matrix_fcrb_data { nullptr };
        const int* inverse_mass_matrix_carry_slot_data { nullptr };
        SpatialTransform<T>* minv_world_transform_data { nullptr };
        SpatialMotion<T>* world_subspace_data { nullptr };
        // Per velocity coordinate, world frame: U and U * Dinv (Minv only).
        SpatialForce<T>* minv_world_u_data { nullptr };
        SpatialForce<T>* minv_world_udinv_data { nullptr };
        // CRBA of a mimic model (see mimic_tree.hpp): the tree-layout pairs are
        // accumulated straight into the public matrix through this map.
        const int* crba_map_data { nullptr };
        const T* crba_weight_data { nullptr };
        int crba_public_nv { 0 };
        // Mimic-cluster ABA scratch (Workspace::mimic_aba); null otherwise.
        SpatialForce<T>* mimic_ub_data { nullptr };
        SpatialForce<T>* mimic_ustar_data { nullptr };
        T* mimic_dacc_data { nullptr };
        T* mimic_dstar_data { nullptr };
        T* mimic_eacc_data { nullptr };
        T* mimic_estar_data { nullptr };
        T* mimic_value_data { nullptr };
        T* mimic_tmp_data { nullptr };
        const int* mimic_sq_offset_data { nullptr };
        // Mimic clusters: the core algorithms (core/aba_mimic.hpp,
        // core/inverse_mass_matrix_mimic.hpp) reach the model's cluster tables and their
        // per-robot scratch through these accessors, which every backend provides.
        ARTICULUS_HD const ModelView<T>& mimic_view() const { return model; }
        ARTICULUS_HD SpatialForce<T>* mimic_ub() const { return mimic_ub_data; }
        ARTICULUS_HD SpatialForce<T>* mimic_ustar() const { return mimic_ustar_data; }
        ARTICULUS_HD T* mimic_dacc() const { return mimic_dacc_data; }
        ARTICULUS_HD T* mimic_dstar() const { return mimic_dstar_data; }
        ARTICULUS_HD T* mimic_eacc() const { return mimic_eacc_data; }
        ARTICULUS_HD T* mimic_estar() const { return mimic_estar_data; }
        ARTICULUS_HD T* mimic_value() const { return mimic_value_data; }
        ARTICULUS_HD T* mimic_tmp() const { return mimic_tmp_data; }
        ARTICULUS_HD const int* mimic_sq_offset() const { return mimic_sq_offset_data; }
        ARTICULUS_HD T* mimic_minv_e() const { return mimic_minv_e_data; }
        ARTICULUS_HD T* mimic_minv_y() const { return mimic_minv_y_data; }
        ARTICULUS_HD const int* mimic_minv_e_offset() const { return mimic_minv_e_offset_data; }
        ARTICULUS_HD const int* mimic_minv_start() const { return mimic_minv_start_data; }

        // Whether a pivot of the open-variable blocks is clearly positive.
        // With validation off nothing is checked, as valid_joint_inertia(): a pivot that is not
        // positive then gives a NaN factor rather than a half-factored block.
        ARTICULUS_HD bool cluster_positive(T value) const
        {
            return algorithm_core::cluster_pivot_positive(value);
        }

        ARTICULUS_HD T cluster_sqrt(T value) const { return math::sqrt(value); }

        // Mimic-cluster Minv scratch (Workspace::mimic_minv); null otherwise.
        T* mimic_minv_e_data { nullptr };
        T* mimic_minv_y_data { nullptr };
        const int* mimic_minv_e_offset_data { nullptr };
        const int* mimic_minv_start_data { nullptr };
        // rnea_derivatives()'s ancestor-chain column lists (see
        // Workspace::ancestor_column_offset / ancestor_columns).
        const int* ancestor_column_offset_data { nullptr };
        const int* ancestor_columns_data { nullptr };

        // rnea_derivatives() scratch (DerivativeWorkspace). Dense njoints x nv
        // per array; see DerivativeWorkspace for why dense storage is used.
        SpatialMotion<T>* world_v_data { nullptr };
        SpatialMotion<T>* world_a_data { nullptr };
        SpatialMatrix6<T>* inertia6_data { nullptr };
        SpatialMatrix6<T>* coriolis6_data { nullptr };
        SpatialMatrix6<T>* tangent_inertia6_data { nullptr };
        SpatialMatrix6<T>* tangent_coriolis6_data { nullptr };
        SpatialMotion<T>* coord_c0_data { nullptr };
        SpatialMotion<T>* coord_dv_data { nullptr };
        SpatialMotion<T>* coord_e_data { nullptr };
        // Row-major, model.nv columns: d(tau_row)/d(q_col or v_col), same
        // layout convention as the CRBA mass-matrix output.
        T* dtau_dq_output { nullptr };
        T* dtau_dv_output { nullptr };
        T* mass_matrix_output { nullptr };

        // rnea_jvp() scratch (JvpWorkspace): forward-mode (JVP) tangent inputs
        // and companions, one spatial quantity per body, set only by
        // rnea_jvp(). nv-length, same convention as v_input/a_input/tau_input.
        const T* dq_input { nullptr };
        const T* dv_input { nullptr };
        const T* da_input { nullptr };
        SpatialMotion<T>* tangent_velocity_data { nullptr };
        SpatialMotion<T>* tangent_acceleration_data { nullptr };
        SpatialForce<T>* tangent_force_data { nullptr };
        const SpatialForce<T>* external_force_tangents { nullptr };
        // Contacts (core/contacts.hpp): the set, its forces, their tangents and cotangents, and
        // the per-body scratch. With a set, the external wrenches include its contacts'.
        const ContactSetView<T>* contact_set { nullptr };
        const T* contact_forces { nullptr };
        const T* contact_force_tangents { nullptr };
        T* contact_force_cotangents { nullptr };
        SpatialForce<T>* contact_wrench_data { nullptr };
        SpatialForce<T>* contact_tangent_data { nullptr };
        SpatialMotion<T>* contact_motion_data { nullptr };
        // The constrained dynamics (core/constrained_aba.hpp): per contact its frame force and
        // offset, the solve's nv-length step buffer, and the contacts' reference placements.
        SpatialForce<T>* constraint_force_data { nullptr };
        SpatialForce<T>* constraint_base_force_data { nullptr };
        SpatialMotion<T>* constraint_offset_data { nullptr };
        // The mu of the current factors.
        T constraint_mu { };
        T* constraint_step_data { nullptr };
        T* constraint_base_data { nullptr };
        const T* constraint_references { nullptr };
        T* dtau_output { nullptr };

        // rnea_vjp()/aba_vjp() scratch (VjpWorkspace): reverse-mode (VJP)
        // cotangent companions, one spatial quantity per body, set only by
        // rnea_vjp()/aba_vjp(). velocity_cotangent/acceleration_cotangent are
        // SpatialForce-typed (the cotangent of a SpatialMotion primal
        // quantity); force_cotangent is SpatialMotion-typed (the cotangent of
        // a SpatialForce primal quantity) -- see detail/core/rnea_vjp.hpp.
        // tau_bar_input is nv-length, same convention as tau_input; q_bar_
        // output/v_bar_output/a_bar_output are nv-length outputs the caller
        // must zero-initialize (every stage accumulates onto them with +=).
        const T* tau_bar_input { nullptr };
        // aba_vjp() only: the cotangent on aba()'s own output a (the
        // "a_bar" ABA takes as an argument, as opposed to q_bar_output/
        // v_bar_output/a_bar_output above, which are rnea_vjp()'s own
        // outputs reused internally by aba_vjp_reverse()).
        const T* acceleration_bar_input { nullptr };
        SpatialForce<T>* velocity_cotangent_data { nullptr };
        SpatialForce<T>* acceleration_cotangent_data { nullptr };
        SpatialMotion<T>* force_cotangent_data { nullptr };
        T* q_bar_output { nullptr };
        T* v_bar_output { nullptr };
        T* a_bar_output { nullptr };

        // aba_jvp() scratch: the matrix-free M(q)^{-1} r solve's own output
        // (the final JVP ddq), set only by aba_jvp(). Its inputs reuse other
        // scratch that is free by the time the solve runs: the residual r
        // reuses tau_input/tau() (the primal tau is already consumed by
        // forward_aba() by then), the per-joint eliminated "u" reuses
        // articulated_u/set_articulated_u (the primal u is likewise spent),
        // and the solve's own p_i / delta-a^sp reuse tangent_force /
        // tangent_acceleration (rnea_jvp's backward/forward passes are done
        // with them by then too). See detail/core/aba_jvp.hpp.
        T* ddq_output { nullptr };
        // The batched backends' robot-major marker for frame arrays; never set here.
        int frame_blocks { 0 };

        ARTICULUS_HD int body_count() const { return model.njoints; }
        ARTICULUS_HD int frame_count() const { return model.nframes; }
        ARTICULUS_HD int velocity_dimension() const { return model.nv; }
        ARTICULUS_HD int parent(int body) const { return model.parent[body]; }
        ARTICULUS_HD int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        ARTICULUS_HD SpatialTransform<T>& xup(int body) { return xup_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& velocity(int body) { return velocity_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& acceleration(int body) { return acceleration_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& c(int body) { return c_data[body]; }
        ARTICULUS_HD SpatialForce<T>& force(int body) { return force_data[body]; }

        ARTICULUS_HD SpatialMotion<T>& tangent_velocity(int body)
        {
            return tangent_velocity_data[body];
        }

        ARTICULUS_HD SpatialMotion<T>& tangent_acceleration(int body)
        {
            return tangent_acceleration_data[body];
        }

        ARTICULUS_HD SpatialForce<T>& tangent_force(int body) { return tangent_force_data[body]; }

        ARTICULUS_HD SpatialInertia<T> inertia(int body) const { return model.inertia[body]; }

        ARTICULUS_HD SpatialMatrix6<T> inertia_matrix(int body) const
        {
            return model.inertia_matrix[body];
        }

        ARTICULUS_HD SpatialMatrix6<T>& articulated_inertia(int body)
        {
            return articulated_inertia_data[body];
        }

        ARTICULUS_HD void set_articulated_inertia(int body, const SpatialMatrix6<T>& value)
        {
            articulated_inertia_data[body] = value;
        }

        ARTICULUS_HD SpatialForce<T>& articulated_bias(int body)
        {
            return articulated_bias_data[body];
        }

        ARTICULUS_HD void set_articulated_bias(int body, const SpatialForce<T>& value)
        {
            articulated_bias_data[body] = value;
        }

        ARTICULUS_HD SpatialForce<T>& articulated_U(int body, int column)
        {
            return articulated_U_data[body * 6 + column];
        }

        ARTICULUS_HD void set_articulated_U(int body, int column, const SpatialForce<T>& value)
        {
            articulated_U_data[body * 6 + column] = value;
        }

        ARTICULUS_HD T articulated_u(int body, int column) const
        {
            return articulated_u_data[body * 6 + column];
        }

        ARTICULUS_HD void set_articulated_u(int body, int column, T value)
        {
            articulated_u_data[body * 6 + column] = value;
        }

        ARTICULUS_HD T articulated_D_factor(int body, int row, int column) const
        {
            return articulated_D_factor_data[body * 36 + row * 6 + column];
        }

        ARTICULUS_HD void set_articulated_D_factor(int body, int row, int column, T value)
        {
            articulated_D_factor_data[body * 36 + row * 6 + column] = value;
        }

        ARTICULUS_HD T articulated_D_inverse_scalar(int body) const
        {
            return articulated_D_inverse_scalar_data[body];
        }

        ARTICULUS_HD void set_articulated_D_inverse_scalar(int body, T value)
        {
            articulated_D_inverse_scalar_data[body] = value;
        }

        ARTICULUS_HD int joint_dimension(int body) const { return model.joint_nv[body]; }
        ARTICULUS_HD int velocity_index(int body) const { return model.v_index[body]; }

        // The parent's own v_index/dimension, indexed by the CHILD body.
        // CRBA's ancestor walk uses these instead of parent(child) followed
        // by a second, dependent lookup into velocity_index/joint_dimension:
        // both values are already known once `child` is known (from the
        // previous loop iteration), so they no longer have to wait on this
        // iteration's own parent(child) result.
        ARTICULUS_HD int parent_v_index(int body) const { return model.parent_v_index[body]; }
        ARTICULUS_HD int parent_dimension(int body) const { return model.parent_dimension[body]; }

        ARTICULUS_HD void clear_crba_subtree_forces()
        {
            for (int body = 0; body < model.njoints; ++body) {
                const int begin = crba_subtree_column_offset_data[body];
                const int end = crba_subtree_column_offset_data[body + 1];
                for (int column = begin; column < end; ++column) {
                    crba_subtree_force_data[column] = SpatialForce<T> { };
                }
            }
        }

        ARTICULUS_HD SpatialForce<T>& crba_subtree_force(int body, int local_column)
        {
            return crba_subtree_force_data[crba_subtree_column_offset_data[body] + local_column];
        }

        ARTICULUS_HD SpatialInertia<T>& crba_composite_inertia(int body)
        {
            return crba_composite_inertia_data[body];
        }

        ARTICULUS_HD void set_crba_composite_inertia(int body, const SpatialInertia<T>& value)
        {
            crba_composite_inertia_data[body] = value;
        }

        ARTICULUS_HD int crba_subtree_column_begin(int body) const
        {
            return crba_subtree_column_offset_data[body];
        }

        ARTICULUS_HD int crba_subtree_column_end(int body) const
        {
            return crba_subtree_column_offset_data[body + 1];
        }

        ARTICULUS_HD int crba_subtree_column(int index) const
        {
            return crba_subtree_columns_data[index];
        }

        ARTICULUS_HD int ancestor_column_begin(int body) const
        {
            return ancestor_column_offset_data[body];
        }

        ARTICULUS_HD int ancestor_column_end(int body) const
        {
            return ancestor_column_offset_data[body + 1];
        }

        ARTICULUS_HD int ancestor_column(int index) const { return ancestor_columns_data[index]; }

        // Where body's subtree block starts inside its parent's subtree
        // column list / force storage.
        ARTICULUS_HD int crba_subtree_child_offset(int body) const
        {
            return crba_subtree_child_offset_data[body];
        }

        // CRBA's dense mass-matrix output. Row-major, model.nv columns.
        ARTICULUS_HD void clear_mass_matrix(T* M) const
        {
            const int nv = crba_map_data != nullptr ? crba_public_nv : model.nv;
            for (int i = 0; i < nv * nv; ++i) {
                M[i] = T(0);
            }
        }

        // One unordered pair of tree coordinates: adds w_i w_j value to (map i, map j)
        // and, for i != j, to the transposed entry.
        ARTICULUS_HD void store_mass_matrix_pair(T* M, int i, int j, T value) const
        {
            const int pi = crba_map_data[i];
            const int pj = crba_map_data[j];
            const T scaled = crba_weight_data[i] * crba_weight_data[j] * value;
            M[pi * crba_public_nv + pj] += scaled;
            if (i != j) {
                M[pj * crba_public_nv + pi] += scaled;
            }
        }

        ARTICULUS_HD void store_mass_matrix_entry(T* M, int row, int column, T value) const
        {
            M[row * model.nv + column] = value;
        }

        // Minv's working access (see inverse_mass_matrix.hpp): the scalar
        // backend works directly in the output; batched backends keep a
        // packed scratch and write the output once in minv_finish().
        ARTICULUS_HD void minv_clear(T* Minv) const { clear_mass_matrix(Minv); }

        ARTICULUS_HD T& minv_entry(T* Minv, int row, int column) const
        {
            return Minv[row * model.nv + column];
        }

        ARTICULUS_HD void minv_finish(T*) const { }

        // rnea_derivatives() scratch accessors. `k` is a global velocity
        // coordinate index (0..nv-1), independent of `body`'s own dimension.
        ARTICULUS_HD SpatialMotion<T>& world_v(int body) { return world_v_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& world_a(int body) { return world_a_data[body]; }
        ARTICULUS_HD SpatialMatrix6<T>& inertia6(int body) { return inertia6_data[body]; }
        ARTICULUS_HD SpatialMatrix6<T>& coriolis6(int body) { return coriolis6_data[body]; }

        ARTICULUS_HD SpatialMatrix6<T>& tangent_inertia6(int body)
        {
            return tangent_inertia6_data[body];
        }

        ARTICULUS_HD SpatialMatrix6<T>& tangent_coriolis6(int body)
        {
            return tangent_coriolis6_data[body];
        }

        ARTICULUS_HD SpatialMotion<T>& coord_c0(int k) { return coord_c0_data[k]; }
        ARTICULUS_HD SpatialMotion<T>& coord_dv(int k) { return coord_dv_data[k]; }
        ARTICULUS_HD SpatialMotion<T>& coord_e(int k) { return coord_e_data[k]; }

        ARTICULUS_HD SpatialForce<T>& minv_world_u(int velocity_index)
        {
            return minv_world_u_data[velocity_index];
        }

        ARTICULUS_HD SpatialForce<T>& minv_world_udinv(int velocity_index)
        {
            return minv_world_udinv_data[velocity_index];
        }

        ARTICULUS_HD SpatialMotion<T>& world_subspace(int velocity_index)
        {
            return world_subspace_data[velocity_index];
        }

        ARTICULUS_HD SpatialTransform<T>& minv_world_transform(int body)
        {
            return minv_world_transform_data[body];
        }

        // Minv pass-3 scratch entry for (body, global column).
        ARTICULUS_HD SpatialForce<T>& minv_fcrb(int body, int column)
        {
            return inverse_mass_matrix_fcrb_data[static_cast<std::size_t>(
                                                     inverse_mass_matrix_carry_slot_data[body])
                    * model.nv
                + column];
        }

        // Derivative outputs. With HasMimic they belong to the tree layout of a mimic
        // model and are accumulated onto the public coordinates (crba_map/weight, see
        // mimic_tree.hpp): d tau_r / dx = G^T (d tau / dx_tree) G.
        ARTICULUS_HD void add_mapped(T* output, int row, int k, T value) const
        {
            output[crba_map_data[row] * crba_public_nv + crba_map_data[k]]
                += crba_weight_data[row] * crba_weight_data[k] * value;
        }

        ARTICULUS_HD void store_dtau_dq_entry(int row, int k, T value)
        {
            if constexpr (HasMimic) {
                add_mapped(dtau_dq_output, row, k, value);
            } else {
                dtau_dq_output[row * model.nv + k] = value;
            }
        }

        ARTICULUS_HD void store_rnea_mass_entry(int row, int k, T value)
        {
            if constexpr (HasMimic) {
                store_mass_matrix_pair(mass_matrix_output, row, k, value);
            } else {
                mass_matrix_output[row * model.nv + k] = value;
                if (k != row) {
                    mass_matrix_output[k * model.nv + row] = value;
                }
            }
        }

        ARTICULUS_HD void add_rnea_mass_diagonal(int coordinate, T value)
        {
            mass_matrix_output[coordinate * model.nv + coordinate] += value;
        }

        ARTICULUS_HD void add_dtau_dq_entry(int row, int k, T value)
        {
            if constexpr (HasMimic) {
                add_mapped(dtau_dq_output, row, k, value);
            } else {
                dtau_dq_output[row * model.nv + k] += value;
            }
        }

        ARTICULUS_HD void store_dtau_dv_entry(int row, int k, T value)
        {
            if constexpr (HasMimic) {
                add_mapped(dtau_dv_output, row, k, value);
            } else {
                dtau_dv_output[row * model.nv + k] = value;
            }
        }

        ARTICULUS_HD void store_dtau_dq(int body, int column, int k, T value)
        {
            store_dtau_dq_entry(model.v_index[body] + column, k, value);
        }

        ARTICULUS_HD void store_dtau_dv(int body, int column, int k, T value)
        {
            store_dtau_dv_entry(model.v_index[body] + column, k, value);
        }

        // nullptr tau_input reads as zero everywhere (same convention as
        // external_force() below) - inverse_mass_matrix() relies on this to
        // avoid allocating a throwaway zero-filled buffer on every call: it
        // does not need tau at all (only the geometric D/U pieces
        // backward_aba() also produces), but backward_aba() itself always
        // dereferences tau() unconditionally.
        ARTICULUS_HD T tau(int body, int column) const
        {
            const int vi = model.v_index[body];
            return (vi >= 0 && tau_input != nullptr) ? tau_input[vi + column] : T(0);
        }

        // aba_jvp()'s matrix-free mass solve reads its residual r = dtau - g
        // back out of dtau_output, which rnea_jvp's tangent pass left
        // holding g and aba_jvp_tangent() then overwrites in place with r.
        ARTICULUS_HD T residual_component(int body, int column) const
        {
            return dtau_output[model.v_index[body] + column];
        }

        ARTICULUS_HD void store_acceleration(int body, int column, T value)
        {
            const int vi = model.v_index[body];
            if (vi >= 0) {
                acceleration_output[vi + column] = value;
            }
        }

        ARTICULUS_HD void store_ddq(int body, int column, T value)
        {
            const int vi = model.v_index[body];
            if (vi >= 0) {
                ddq_output[vi + column] = value;
            }
        }

        ARTICULUS_HD void reset_aba_joint(int body)
        {
            const int dimension = joint_dimension(body);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    articulated_D_factor_data[body * 36 + row * 6 + column] = T(0);
                }
                articulated_U_data[body * 6 + row] = SpatialForce<T> { };
                articulated_u_data[body * 6 + row] = T(0);
            }
            articulated_D_inverse_scalar_data[body] = T(0);
        }

        // The per-body tolerance is precomputed by Model from the size of the
        // body's own subtree (see Model::accumulate_joint_inertia_scale), so
        // it does not assume any particular unit system. A non-finite value
        // fails the comparison and is rejected.
        //
        // Like every per-call check this is gated by
        // ARTICULUS_ENABLE_RUNTIME_VALIDATION: with validation off, a
        // non-positive-definite model is the caller's responsibility and the
        // result is unspecified (typically inf/NaN).
        ARTICULUS_HD bool valid_joint_inertia(int body, T value) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            return checked_joint_inertia(body, value);
#else
            (void)body;
            (void)value;
            return true;
#endif
        }

        ARTICULUS_HD bool factor_joint_matrix(
            int body, const T* matrix, int dimension, T* factor) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            return checked_factor_joint_matrix(body, matrix, dimension, factor);
#else
            (void)body;
            return algorithm_core::unchecked_factor_joint_matrix(matrix, dimension, factor);
#endif
        }

        template <int N = 0, class Get, class Set>
        ARTICULUS_HD bool factor_joint_matrix_in_place(
            int body, int dimension, Get&& get, Set&& set) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            return algorithm_core::checked_factor_joint_matrix_in_place<T, N>(
                dimension, get, set, model.joint_inertia_tolerance[body]);
#else
            (void)body;
            return algorithm_core::unchecked_factor_joint_matrix_in_place<T, N>(
                dimension, get, set);
#endif
        }

        // The checks themselves, also used whatever the build by the load-time check
        // (check_joint_space_inertia).
        ARTICULUS_HD bool checked_joint_inertia(int body, T value) const
        {
            return value > model.joint_inertia_tolerance[body];
        }

        // The block is also judged against its own largest entry, which
        // catches an ill-conditioned block (a pivot far below its neighbours)
        // even when the subtree bound is loose.
        ARTICULUS_HD bool checked_factor_joint_matrix(
            int body, const T* matrix, int dimension, T* factor) const
        {
            return algorithm_core::checked_factor_joint_matrix(
                matrix, dimension, factor, model.joint_inertia_tolerance[body]);
        }

        // Host execution only; the device branch exists so nvcc can parse the
        // shared host/device core. The output is poisoned before throwing so a
        // caller that catches the error cannot read stale accelerations.
        ARTICULUS_HD void handle_aba_failure(int) const
        {
#if !defined(__CUDA_ARCH__)
            // Minv has no acceleration output: its wrapper poisons its own
            // matrix before calling this.
            if (acceleration_output != nullptr) {
                for (int dof = 0; dof < model.nv; ++dof) {
                    acceleration_output[dof] = std::numeric_limits<T>::quiet_NaN();
                }
            }
            throw std::domain_error(
                "ABA joint-space inertia is not positive definite (or the state is not finite)");
#endif
        }

        // Nothing to finish: this context stops at the first bad joint.
        ARTICULUS_HD void finish_aba() const { }

        ARTICULUS_HD SpatialMotion<T> joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        ARTICULUS_HD SubspaceKind subspace_kind(int body, int column) const
        {
            return model.joint_subspace_kind[body * 6 + column];
        }

        ARTICULUS_HD SpatialMotion<T> joint_motion(int body, const T* input) const
        {
            return algorithm_core::joint_motion_of<HasMimic>(
                model, body, input, [](const T* array, int index) { return array[index]; });
        }

        ARTICULUS_HD SpatialMotion<T> joint_velocity(int body) const
        {
            return joint_motion(body, v_input);
        }

        ARTICULUS_HD SpatialMotion<T> joint_acceleration(int body) const
        {
            return joint_motion(body, a_input);
        }

        ARTICULUS_HD SpatialForce<T> external_force(int body) const
        {
            SpatialForce<T> result
                = external_forces != nullptr ? external_forces[body] : SpatialForce<T> { };
            if (contact_set != nullptr) {
                result += contact_wrench_data[body];
            }
            return result;
        }

        ARTICULUS_HD SpatialForce<T>& contact_wrench(int body) { return contact_wrench_data[body]; }

        ARTICULUS_HD SpatialForce<T>& contact_tangent(int body)
        {
            return contact_tangent_data[body];
        }

        ARTICULUS_HD SpatialMotion<T>& contact_motion(int body)
        {
            return contact_motion_data[body];
        }

        ARTICULUS_HD T contact_value(const T* array, int entry) const { return array[entry]; }

        // Value `entry` of contact `contact`'s reference: 7 values per contact.
        ARTICULUS_HD T constraint_reference(int contact, int entry) const
        {
            return constraint_references[contact * 7 + entry];
        }

        ARTICULUS_HD SpatialForce<T>& constraint_force(int contact)
        {
            return constraint_force_data[contact];
        }

        ARTICULUS_HD SpatialMotion<T>& constraint_offset(int contact)
        {
            return constraint_offset_data[contact];
        }

        ARTICULUS_HD SpatialForce<T>& constraint_base_force(int contact)
        {
            return constraint_base_force_data[contact];
        }

        // The residual did not shrink by the stall ratio (all squared).
        ARTICULUS_HD bool constraint_stalled(T norm, T previous, T stall, T tolerance) const
        {
            return norm > tolerance && norm > stall * previous;
        }

        // The mass solve's residual is the step buffer, b (null is zero), and so is its result.
        ARTICULUS_HD void constraint_step_begin(const T* b)
        {
            for (int i = 0; i < model.nv; ++i) {
                constraint_step_data[i] = b != nullptr ? b[i] : T(0);
            }
            dtau_output = constraint_step_data;
            ddq_output = constraint_step_data;
        }

        ARTICULUS_HD void constraint_step_store(T* x) const
        {
            for (int i = 0; i < model.nv; ++i) {
                x[i] = constraint_step_data[i];
            }
        }

        // x = base + the step.
        ARTICULUS_HD void constraint_step_from(T* x, const T* base) const
        {
            for (int i = 0; i < model.nv; ++i) {
                x[i] = base[i] + constraint_step_data[i];
            }
        }

        ARTICULUS_HD void constraint_copy(T* target, const T* source) const
        {
            for (int i = 0; i < model.nv; ++i) {
                target[i] = source[i];
            }
        }

        // Contact `contact`'s frame transform from the world, 12 values (E row by row, then r).
        ARTICULUS_HD void store_constraint_frame(
            T* frames, int contact, const SpatialTransform<T>& W) const
        {
            T* values = frames + 12 * contact;
            for (int k = 0; k < 9; ++k) {
                values[k] = W.E.v[k];
            }
            for (int k = 0; k < 3; ++k) {
                values[9 + k] = W.r[k];
            }
        }

        // rhs = x - rhs (null x is zero).
        ARTICULUS_HD void constraint_subtract_from(T* rhs, const T* x) const
        {
            for (int i = 0; i < model.nv; ++i) {
                rhs[i] = (x != nullptr ? x[i] : T(0)) - rhs[i];
            }
        }

        ARTICULUS_HD bool constraint_converged(T norm, T tolerance) const
        {
            return norm <= tolerance;
        }

        // Jc[coordinate * force_dimension + row] += value, a mimic column onto its source's.
        ARTICULUS_HD void add_contact_jacobian_entry(
            T* Jc, int row, int body, int column, T value) const
        {
            int coordinate = model.v_index[body] + column;
            if constexpr (HasMimic) {
                if (is_mimic(model, body)) {
                    coordinate = model.v_index[model.mimic_source[body]];
                    value *= model.mimic_multiplier[body];
                }
            }
            Jc[coordinate * contact_set->force_dimension + row] += value;
        }

        ARTICULUS_HD void store_contact_value(T* array, int entry, T value) const
        {
            array[entry] = value;
        }

        ARTICULUS_HD void store_torque(int body, int column, T value)
        {
            tau_output[model.v_index[body] + column] = value;
        }

        // See core/joint_dynamics.hpp.
        ARTICULUS_HD T aba_torque(int body, int column) const
        {
            T value = tau(body, column);
            if (model.damping != nullptr || model.friction != nullptr) {
                const int vi = model.v_index[body] + column;
                value -= model.joint_passive_torque(vi, 0, v_input[vi]);
            }
            return value;
        }

        ARTICULUS_HD bool has_joint_dynamics() const { return model.has_joint_dynamics(); }
        ARTICULUS_HD bool has_armature() const { return model.armature != nullptr; }

        ARTICULUS_HD T joint_armature(int body, int column) const
        {
            return model.joint_armature(model.v_index[body] + column, 0);
        }

        ARTICULUS_HD T joint_passive_slope(int body, int column) const
        {
            const int vi = model.v_index[body] + column;
            return v_input != nullptr ? model.joint_passive_slope(vi, 0, v_input[vi]) : T(0);
        }

        ARTICULUS_HD T joint_dynamics_torque(int body, int column) const
        {
            return algorithm_core::joint_dynamics_torque_of(model, body, column, 0, v_input,
                a_input, [](const T* array, int index) { return array[index]; });
        }

        ARTICULUS_HD T joint_dynamics_torque_tangent(int body, int column) const
        {
            return algorithm_core::joint_dynamics_torque_tangent_of(model, body, column, 0,
                dv_input, da_input, dv_input != nullptr ? joint_passive_slope(body, column) : T(0),
                [](const T* array, int index) { return array[index]; });
        }

        ARTICULUS_HD void add_torque(int body, int column, T value)
        {
            tau_output[model.v_index[body] + column] += value;
        }

        ARTICULUS_HD void add_torque_tangent(int body, int column, T value)
        {
            dtau_output[model.v_index[body] + column] += value;
        }

        ARTICULUS_HD void add_mass_matrix_diagonal(T* M, int coordinate, T value) const
        {
            M[coordinate * model.nv + coordinate] += value;
        }

        ARTICULUS_HD void add_dtau_dv_diagonal(int coordinate, T value)
        {
            dtau_dv_output[coordinate * model.nv + coordinate] += value;
        }

        // rnea_jvp() tangent counterparts. joint_motion_tangent is S_i . dq_i
        // (the perturbation direction itself, used as a cross-product
        // generator); joint_velocity_tangent/joint_acceleration_tangent are
        // S_i . dv_i / S_i . da_i, the tangent companions of
        // joint_velocity()/joint_acceleration(). All three reuse
        // joint_motion()'s mimic-aware subspace contraction, so a mimic
        // body's tangent is already the correctly weighted reflection of its
        // source coordinate's own tangent input, exactly like the primal.
        ARTICULUS_HD SpatialMotion<T> joint_motion_tangent(int body) const
        {
            return dq_input != nullptr ? joint_motion(body, dq_input) : SpatialMotion<T> { };
        }

        ARTICULUS_HD SpatialMotion<T> joint_velocity_tangent(int body) const
        {
            return dv_input != nullptr ? joint_motion(body, dv_input) : SpatialMotion<T> { };
        }

        // nullptr reads as a zero tangent (aba_jvp() uses this: da = 0 there
        // by construction, so it never allocates an nv-length zero buffer
        // just to say so).
        ARTICULUS_HD SpatialMotion<T> joint_acceleration_tangent(int body) const
        {
            return da_input != nullptr ? joint_motion(body, da_input) : SpatialMotion<T> { };
        }

        ARTICULUS_HD SpatialForce<T> external_force_tangent(int body) const
        {
            SpatialForce<T> result = external_force_tangents != nullptr
                ? external_force_tangents[body]
                : SpatialForce<T> { };
            if (contact_set != nullptr) {
                result += contact_tangent_data[body];
            }
            return result;
        }

        ARTICULUS_HD void store_torque_tangent(int body, int column, T value)
        {
            dtau_output[model.v_index[body] + column] = value;
        }

        // Mimic hooks. The generalized force on an independent coordinate is
        // its own joint force plus multiplier * (s_m . f_m) of each mimic
        // body it drives (G^T tau); see algorithm_core::project_mimic_torques.
        ARTICULUS_HD int mimic_count() const { return model.nmimic; }

        ARTICULUS_HD void accumulate_mimic_torque(int index)
        {
            const int body = model.mimic_bodies[index];
            tau_output[model.v_index[model.mimic_source[body]]] += model.mimic_multiplier[body]
                * algorithm_core::motion_force_dot(
                    model.joint_subspaces[body * 6], force_data[body]);
        }

        ARTICULUS_HD void accumulate_mimic_torque_tangent(int index)
        {
            const int body = model.mimic_bodies[index];
            dtau_output[model.v_index[model.mimic_source[body]]] += model.mimic_multiplier[body]
                * algorithm_core::motion_force_dot(
                    model.joint_subspaces[body * 6], tangent_force_data[body]);
        }

        // rnea_vjp()/aba_vjp() reverse-mode accessors. A mimic body has no
        // independent coordinate of its own, so every configuration/velocity/
        // acceleration cotangent it would otherwise write to its own column
        // instead scales by its multiplier and lands on its source's column
        // (the adjoint of q_mimic = multiplier * q_source + offset); `column`
        // is always 0 for a mimic body (mimic joints are always scalar).
        ARTICULUS_HD SpatialMotion<T>& force_cotangent(int body)
        {
            return force_cotangent_data[body];
        }

        ARTICULUS_HD SpatialForce<T>& velocity_cotangent(int body)
        {
            return velocity_cotangent_data[body];
        }

        ARTICULUS_HD SpatialForce<T>& acceleration_cotangent(int body)
        {
            return acceleration_cotangent_data[body];
        }

        ARTICULUS_HD T tau_bar(int body, int column) const
        {
            return tau_bar_input[model.v_index[body] + column];
        }

        ARTICULUS_HD T acceleration_bar(int body, int column) const
        {
            return acceleration_bar_input[model.v_index[body] + column];
        }

        // The number of columns the reverse traversal's cross-product
        // (configuration-dependence) terms iterate over at `body`: 1 for a
        // mimic body (it still has one real scalar joint, just no
        // independent slot), joint_dimension(body) otherwise.
        ARTICULUS_HD int vjp_dimension(int body) const
        {
            if constexpr (HasMimic) {
                if (is_mimic(model, body)) {
                    return 1;
                }
            }
            return joint_dimension(body);
        }

        ARTICULUS_HD void accumulate_coordinate_cotangent(
            T* output, int body, int column, T value) const
        {
            if (output == nullptr) {
                return;
            }
            if constexpr (HasMimic) {
                if (is_mimic(model, body)) {
                    output[model.v_index[model.mimic_source[body]]]
                        += model.mimic_multiplier[body] * value;
                    return;
                }
            }
            output[model.v_index[body] + column] += value;
        }

        ARTICULUS_HD void accumulate_q_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(q_bar_output, body, column, value);
        }

        ARTICULUS_HD void accumulate_v_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(v_bar_output, body, column, value);
        }

        ARTICULUS_HD void accumulate_a_bar(int body, int column, T value)
        {
            accumulate_coordinate_cotangent(a_bar_output, body, column, value);
        }

        // aba_vjp() only: negates an already-accumulated q_bar_output/v_bar_output
        // entry in place (see detail/core/aba_vjp.hpp). Only ever called for an
        // ordinary (non-mimic) body/column, so a direct index is safe here.
        ARTICULUS_HD void negate_q_bar(int body, int column)
        {
            if (q_bar_output != nullptr) {
                const int vi = model.v_index[body] + column;
                q_bar_output[vi] = -q_bar_output[vi];
            }
        }

        ARTICULUS_HD void negate_v_bar(int body, int column)
        {
            if (v_bar_output != nullptr) {
                const int vi = model.v_index[body] + column;
                v_bar_output[vi] = -v_bar_output[vi];
            }
        }

        ARTICULUS_HD void negate_a_bar(int body, int column)
        {
            if (a_bar_output != nullptr) {
                const int vi = model.v_index[body] + column;
                a_bar_output[vi] = -a_bar_output[vi];
            }
        }

        // Seeds a mimic body's own force_cotangent from its source's tau_bar
        // (the reverse of accumulate_mimic_torque's tau_output[source] +=
        // multiplier * S_m . f_m): run once, before the main reverse pass, so
        // the mimic body's own seed is present when the main pass reaches it.
        ARTICULUS_HD void expand_mimic_force_cotangent(int index)
        {
            const int body = model.mimic_bodies[index];
            const int source_vi = model.v_index[model.mimic_source[body]];
            force_cotangent_data[body] += model.joint_subspaces[body * 6]
                * (model.mimic_multiplier[body] * tau_bar_input[source_vi]);
        }

        // Frame arrays of frame_kinematics: `array[index * 6 + component]`, angular first, and
        // `array[index * 12 + entry]` for a pose, rotation row-major and then translation.
        ARTICULUS_HD T load_vector_entry(const T* array, int entry) const { return array[entry]; }

        ARTICULUS_HD T load_frame_entry(const T* array, int index, int entries, int entry) const
        {
            return array[index * entries + entry];
        }

        ARTICULUS_HD void add_frame_entry(
            T* array, int index, int entries, int entry, T value) const
        {
            array[index * entries + entry] += value;
        }

        ARTICULUS_HD void store_frame_entry(
            T* array, int index, int entries, int entry, T value) const
        {
            array[index * entries + entry] = value;
        }

        // One coordinate of a coordinate array laid out as v_input.
        ARTICULUS_HD T input_coordinate(const T* input, int body, int column) const
        {
            return input[model.v_index[body] + column];
        }

        ARTICULUS_HD int jacobian_coordinate(int body, int column) const
        {
            return algorithm_core::jacobian_coordinate_of<HasMimic>(
                model.mimic_source, model.v_index, body, column);
        }

        ARTICULUS_HD T jacobian_weight(int body) const
        {
            return algorithm_core::jacobian_weight_of<HasMimic, T>(
                model.mimic_source, model.mimic_multiplier, body);
        }

        ARTICULUS_HD void add_frame_motion(T* array, int index, const SpatialMotion<T>& motion)
        {
            T* values = array + index * 6;
            values[0] += motion.angular.x;
            values[1] += motion.angular.y;
            values[2] += motion.angular.z;
            values[3] += motion.linear.x;
            values[4] += motion.linear.y;
            values[5] += motion.linear.z;
        }

        ARTICULUS_HD void add_frame_vector(T* array, int index, const Vec3<T>& value) const
        {
            T* values = array + index * 3;
            values[0] += value.x;
            values[1] += value.y;
            values[2] += value.z;
        }

        ARTICULUS_HD Vec3<T> load_frame_vector(const T* array, int index) const
        {
            const T* values = array + index * 3;
            return { values[0], values[1], values[2] };
        }

        ARTICULUS_HD void store_vector(T* array, const Vec3<T>& value) const
        {
            array[0] = value.x;
            array[1] = value.y;
            array[2] = value.z;
        }

        ARTICULUS_HD SpatialForce<T> load_frame_force(const T* array, int index) const
        {
            const T* values = array + index * 6;
            return { { values[0], values[1], values[2] }, { values[3], values[4], values[5] } };
        }

        ARTICULUS_HD void store_frame_motion(T* array, int index, const SpatialMotion<T>& motion)
        {
            T* values = array + index * 6;
            values[0] = motion.angular.x;
            values[1] = motion.angular.y;
            values[2] = motion.angular.z;
            values[3] = motion.linear.x;
            values[4] = motion.linear.y;
            values[5] = motion.linear.z;
        }

        ARTICULUS_HD void store_frame_pose(T* array, int index, const SE3<T>& pose)
        {
            T* values = array + index * 12;
            const Mat3<T>& rotation = pose.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                values[entry] = rotation.v[entry];
            }
            values[9] = pose.translation.x;
            values[10] = pose.translation.y;
            values[11] = pose.translation.z;
        }

        ARTICULUS_HD SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        ARTICULUS_HD SpatialMotion<T>& frame_velocity(int frame)
        {
            return frame_velocity_data[frame];
        }

        ARTICULUS_HD SpatialMotion<T>& frame_acceleration(int frame)
        {
            return frame_acceleration_data[frame];
        }

        // Optional parameter differentiation bundles (null when unused -> zero overhead).
        const ParameterTangents<T>* param_tangents { nullptr };
        ParameterCotangents<T>* param_cotangents { nullptr };
        bool parameter_gravity_active { true };
        bool parameter_passive_active { true };

        ARTICULUS_HD void set_parameter_gravity_and_passive(
            bool gravity_active, bool passive_active)
        {
            parameter_gravity_active = gravity_active;
            parameter_passive_active = passive_active;
        }

        ARTICULUS_HD bool has_parameter_tangents() const { return param_tangents != nullptr; }
        ARTICULUS_HD bool has_parameter_cotangents() const { return param_cotangents != nullptr; }

        ARTICULUS_HD bool has_inertia_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_inertia();
        }

        ARTICULUS_HD bool has_placement_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_placement();
        }

        ARTICULUS_HD bool has_gravity_tangent() const
        {
            return parameter_gravity_active && param_tangents != nullptr
                && param_tangents->gravity != nullptr;
        }

        ARTICULUS_HD bool has_parameter_joint_dynamics_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_joint_dynamics();
        }

        ARTICULUS_HD SpatialMotion<T> root_acceleration_tangent_value() const
        {
            const T* dg = param_tangents->gravity;
            return { Vec3<T> { }, Vec3<T> { -dg[0], -dg[1], -dg[2] } };
        }

        ARTICULUS_HD SpatialMotion<T> placement_motion_tangent(int body) const
        {
            const bool has_eta = param_tangents->placements != nullptr;
            const bool has_p0 = param_tangents->translations != nullptr;
            SpatialMotion<T> delta_eta { };
            if (has_eta) {
                const T* e = param_tangents->placements + static_cast<std::size_t>(body) * 6;
                delta_eta = { { e[0], e[1], e[2] }, { e[3], e[4], e[5] } };
            }
            Vec3<T> delta_p0 { };
            if (has_p0) {
                const T* p = param_tangents->translations + static_cast<std::size_t>(body) * 3;
                delta_p0 = { p[0], p[1], p[2] };
            }
            return placement_twist_to_body(
                xup_data[body], model.Xtree[body], delta_eta, delta_p0, has_eta, has_p0);
        }

        ARTICULUS_HD SpatialForce<T> inertia_tangent_force(
            int body, const SpatialMotion<T>& velocity, const SpatialMotion<T>& acceleration) const
        {
            T d_pi[10] { };
            if (param_tangents->inertial_params != nullptr) {
                const T* src
                    = param_tangents->inertial_params + static_cast<std::size_t>(body) * 10;
                for (int k = 0; k < 10; ++k) {
                    d_pi[k] = src[k];
                }
            } else {
                const SpatialInertia<T>& I = model.inertia[body];
                const T dm = param_tangents->mass != nullptr ? param_tangents->mass[body] : T(0);
                Vec3<T> dc { };
                if (param_tangents->com != nullptr) {
                    const T* c = param_tangents->com + static_cast<std::size_t>(body) * 3;
                    dc = { c[0], c[1], c[2] };
                }
                T dI[6] { };
                if (param_tangents->inertia_com != nullptr) {
                    const T* ic = param_tangents->inertia_com + static_cast<std::size_t>(body) * 6;
                    for (int k = 0; k < 6; ++k) {
                        dI[k] = ic[k];
                    }
                }
                physical_to_standard_tangent(I.mass, I.center, dm, dc, dI, d_pi);
            }
            return body_regressor_mul(velocity, acceleration, d_pi);
        }

        ARTICULUS_HD void add_parameter_joint_dynamics_tangents()
        {
            const bool do_armature = param_tangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_tangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active && param_tangents->friction != nullptr
                && v_input != nullptr && model.friction_velocity != nullptr;
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            for (int body = 0; body < model.njoints; ++body) {
                const int dim = model.joint_nv[body];
                const int vi = model.v_index[body];
                for (int col = 0; col < dim; ++col) {
                    const int k = vi + col;
                    T delta = T(0);
                    if (do_armature) {
                        delta += param_tangents->armature[k] * a_input[k];
                    }
                    if (do_damping) {
                        delta += param_tangents->damping[k] * v_input[k];
                    }
                    if (do_friction) {
                        const T vel = v_input[k];
                        const T scale = model.friction_velocity[k];
                        delta += param_tangents->friction[k] * vel
                            / math::sqrt(vel * vel + scale * scale);
                    }
                    dtau_output[k] += delta;
                }
            }
        }

        ARTICULUS_HD T body_mass(int body) const { return model.inertia[body].mass; }

        ARTICULUS_HD Vec3<T> body_first_moment(int body) const
        {
            const SpatialInertia<T>& I = model.inertia[body];
            return I.center * I.mass;
        }

        ARTICULUS_HD SpatialTransform<T> body_xtree(int body) const
        {
            return model.xtree_of(body, 0);
        }

        ARTICULUS_HD bool has_inertia_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_inertia();
        }

        ARTICULUS_HD bool has_placement_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_placement();
        }

        ARTICULUS_HD bool has_gravity_cotangent() const
        {
            return parameter_gravity_active && param_cotangents != nullptr
                && param_cotangents->gravity != nullptr;
        }

        ARTICULUS_HD bool has_parameter_joint_dynamics_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_joint_dynamics();
        }

        ARTICULUS_HD void accumulate_inertia_cotangent(int body, const SpatialMotion<T>& velocity,
            const SpatialMotion<T>& acceleration, const SpatialMotion<T>& force_bar)
        {
            T pi_bar[10];
            body_regressor_transpose_mul(velocity, acceleration, force_bar, pi_bar);
            if (param_cotangents->inertial_params != nullptr) {
                T* dst = param_cotangents->inertial_params + static_cast<std::size_t>(body) * 10;
                for (int k = 0; k < 10; ++k) {
                    dst[k] += pi_bar[k];
                }
            }
            if (param_cotangents->has_physical_inertia()) {
                const SpatialInertia<T>& I = model.inertia[body];
                T m_bar { };
                Vec3<T> c_bar { };
                T ic_bar[6] { };
                standard_to_physical_cotangent(I.mass, I.center, pi_bar, m_bar, c_bar, ic_bar);
                if (param_cotangents->mass != nullptr) {
                    param_cotangents->mass[body] += m_bar;
                }
                if (param_cotangents->com != nullptr) {
                    T* dst = param_cotangents->com + static_cast<std::size_t>(body) * 3;
                    dst[0] += c_bar.x;
                    dst[1] += c_bar.y;
                    dst[2] += c_bar.z;
                }
                if (param_cotangents->inertia_com != nullptr) {
                    T* dst = param_cotangents->inertia_com + static_cast<std::size_t>(body) * 6;
                    for (int k = 0; k < 6; ++k) {
                        dst[k] += ic_bar[k];
                    }
                }
            }
        }

        ARTICULUS_HD void accumulate_placement_cotangent(int body, const SpatialForce<T>& xi_bar)
        {
            SpatialForce<T> eta_bar { };
            Vec3<T> p0_bar { };
            body_wrench_to_placement_cotangent(xup_data[body], model.Xtree[body], xi_bar,
                param_cotangents->placements != nullptr ? &eta_bar : nullptr,
                param_cotangents->translations != nullptr ? &p0_bar : nullptr);
            if (param_cotangents->placements != nullptr) {
                T* dst = param_cotangents->placements + static_cast<std::size_t>(body) * 6;
                dst[0] += eta_bar.torque.x;
                dst[1] += eta_bar.torque.y;
                dst[2] += eta_bar.torque.z;
                dst[3] += eta_bar.force.x;
                dst[4] += eta_bar.force.y;
                dst[5] += eta_bar.force.z;
            }
            if (param_cotangents->translations != nullptr) {
                T* dst = param_cotangents->translations + static_cast<std::size_t>(body) * 3;
                dst[0] += p0_bar.x;
                dst[1] += p0_bar.y;
                dst[2] += p0_bar.z;
            }
        }

        ARTICULUS_HD void accumulate_gravity_cotangent(
            int body, const SpatialForce<T>& acceleration_bar)
        {
            const SpatialForce<T> root_bar = xup_data[body].apply_force_to_parent(acceleration_bar);
            param_cotangents->gravity[0] -= root_bar.force.x;
            param_cotangents->gravity[1] -= root_bar.force.y;
            param_cotangents->gravity[2] -= root_bar.force.z;
        }

        ARTICULUS_HD void accumulate_parameter_joint_dynamics_cotangents()
        {
            const bool do_armature = param_cotangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_cotangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active
                && param_cotangents->friction != nullptr && v_input != nullptr
                && model.friction_velocity != nullptr;
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            for (int body = 0; body < model.njoints; ++body) {
                const int dim = model.joint_nv[body];
                const int vi = model.v_index[body];
                for (int col = 0; col < dim; ++col) {
                    const int k = vi + col;
                    const T tb = tau_bar_input[k];
                    if (do_armature) {
                        param_cotangents->armature[k] += a_input[k] * tb;
                    }
                    if (do_damping) {
                        param_cotangents->damping[k] += v_input[k] * tb;
                    }
                    if (do_friction) {
                        const T vel = v_input[k];
                        const T scale = model.friction_velocity[k];
                        param_cotangents->friction[k]
                            += (vel / math::sqrt(vel * vel + scale * scale)) * tb;
                    }
                }
            }
        }

        ARTICULUS_HD void negate_all_parameter_cotangents()
        {
            negate_parameter_cotangents(*param_cotangents, model.njoints, model.nv);
        }
    };

    // Points a mimic model's context at the constraint-embedding scratch of
    // algorithm/detail/core/aba_mimic.hpp.
    template <class Context, class Scratch>
    void attach_mimic_aba_scratch(Context& context, Scratch& scratch)
    {
        context.mimic_ub_data = scratch.ub.data();
        context.mimic_ustar_data = scratch.ustar.data();
        context.mimic_dacc_data = scratch.dacc.data();
        context.mimic_dstar_data = scratch.dstar.data();
        context.mimic_eacc_data = scratch.eacc.data();
        context.mimic_estar_data = scratch.estar.data();
        context.mimic_value_data = scratch.value.data();
        context.mimic_tmp_data = scratch.tmp.data();
        context.mimic_sq_offset_data = scratch.sq_offset.data();
    }

    // The ABA context on the workspace's buffers; a mimic model's also gets the
    // constraint-embedding scratch.
    template <bool HasMimic, class T>
    DynamicsContext<T, HasMimic> aba_context(const ModelView<T>& model, Workspace<T>& workspace,
        const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
        DynamicsContext<T, HasMimic> context { model, v, nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), external_forces, nullptr, tau, a,
            workspace.articulated_inertia.data(), workspace.articulated_U.data(),
            workspace.articulated_bias.data(), workspace.articulated_D_factor.data(),
            workspace.articulated_D_inverse_scalar.data(), workspace.articulated_u.data() };
        if constexpr (HasMimic) {
            attach_mimic_aba_scratch(context, workspace.mimic_aba);
        }
        return context;
    }

} // namespace articulus::detail
