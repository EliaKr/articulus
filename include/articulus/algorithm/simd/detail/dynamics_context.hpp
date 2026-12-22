#pragma once

#include <articulus/algorithm/detail/core/dynamics_context_helpers.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics.hpp>
#include <articulus/model/contacts.hpp>

#include <array>
#include <limits>
#include <stdexcept>

namespace articulus::simd::detail
{

    // WorkerScratch keeps the per-body scratch in the worker's block of the workspace: the dynamics
    // algorithms, which run for_each_dynamics_pack and read nothing back after the job. Without it,
    // transforms, velocities and accelerations stay in the pack's block, for the kinematics
    // queries.
    template <class T, int Width, bool HasMimic = false, bool WorkerScratch = false,
        bool FrameTiled = false>
    struct DynamicsContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = Pack<T, Width>;
        using scalar_type = T;
        using motion_type = SpatialMotion<value_type>;
        using transform_type = SpatialTransform<value_type>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* v_input;
        const T* a_input;
        int packed_robot;
        // Optional body/component/robot SoA forces:
        // external_forces[(robot * num_bodies + body) * 6 + component].
        const T* external_forces { nullptr };
        T* tau_output { nullptr };
        const T* tau_input { nullptr };
        T* acceleration_output { nullptr };
        // Lanes whose joint-space inertia was not clearly positive (ABA only).
        Mask<T, Width> aba_failed { };
        // Minv / derivative scratch (Workspace::minv_storage() or
        // derivative_storage()); only set by the algorithms that need it.
        typename Workspace<T, Width>::DerivativeStorage* storage { nullptr };
        T* rnea_mass_tile { nullptr };
        // Which of the storage's per-worker scratch slots this job uses.
        int slot { 0 };
        // Pack-local coordinate arrays (PackBlock) always have stride Width and base 0.
        static constexpr int io_batch_size = Width;
        static constexpr int io_base = 0;
        // Where the large outputs (matrices) are: the whole batch, or a worker's tile
        // (OutputTile).
        int out_batch_size { workspace.batch_size() };
        int out_base { packed_robot * Width };
        // Mimic-cluster ABA / Minv scratch (Workspace::mimic_storage()); same slot.
        typename Workspace<T, Width>::MimicStorage* mimic_storage { nullptr };

        // JVP (rnea_jvp/mass_matvec/aba_jvp/inverse_mass_matvec) scratch and tangent
        // inputs; only set by those algorithms. dq_input/dv_input/da_input and
        // external_force_tangents are batch-layout like v_input/tau_input/external_forces;
        // dtau_output/ddq_output are batch-layout like tau_output/acceleration_output.
        const T* dq_input { nullptr };
        const T* dv_input { nullptr };
        const T* da_input { nullptr };
        const T* external_force_tangents { nullptr };
        T* dtau_output { nullptr };
        T* ddq_output { nullptr };
        int tangent_group_count { 1 };
        int tangent_group_index { 0 };
        typename Workspace<T, Width>::JvpStorage* jvp_storage { nullptr };
        value_type* tangent_u_override { nullptr };

        // VJP (rnea_vjp/aba_vjp) scratch and cotangent inputs; only set by those
        // algorithms. tau_bar_input/acceleration_bar_input are batch-layout like
        // tau_input/a_input; q_bar_output/v_bar_output/a_bar_output are batch-layout
        // like tau_output and must be zero-initialized by the caller (every stage
        // accumulates onto them with +=).
        const T* tau_bar_input { nullptr };
        const T* acceleration_bar_input { nullptr };
        T* q_bar_output { nullptr };
        T* v_bar_output { nullptr };
        T* a_bar_output { nullptr };
        typename Workspace<T, Width>::VjpStorage* vjp_storage { nullptr };

        // Contacts (core/contacts.hpp): the set, its forces, their tangents and cotangents. The
        // force arrays hold the whole batch, robot-major, `array[robot * force_dimension +
        // entry]`. With a set, the external wrenches include its contacts'.
        const ContactSetView<T>* contact_set { nullptr };
        const T* contact_forces { nullptr };
        const T* contact_force_tangents { nullptr };
        T* contact_force_cotangents { nullptr };
        // The constrained dynamics (core/constrained_aba.hpp): the solve's step buffer, in the
        // coordinate arrays' layout, and the contacts' reference placements, in the force arrays'.
        T* constraint_step_data { nullptr };
        T* constraint_base_data { nullptr };
        // The mu of the current factors, shared by the pack.
        T constraint_mu { };
        const T* constraint_references { nullptr };
        // Optional model parameter tangents/cotangents (null when unused -> zero overhead).
        const ParameterTangents<T>* param_tangents { nullptr };
        ParameterCotangents<T>* param_cotangents { nullptr };
        bool parameter_gravity_active { true };
        bool parameter_passive_active { true };

        ARTICULUS_FORCEINLINE int scratch() const { return WorkerScratch ? slot : packed_robot; }

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int velocity_dimension() const { return model.nv(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }

        transform_type& xup(int body)
        {
            return workspace.Xup_data()[workspace.body_index(body, scratch())];
        }

        motion_type& velocity(int body)
        {
            return workspace.v_data()[workspace.body_index(body, scratch())];
        }

        motion_type& acceleration(int body)
        {
            return workspace.a_data()[workspace.body_index(body, scratch())];
        }

        motion_type& c(int body)
        {
            return workspace.c_data()[workspace.body_index(body, scratch())];
        }

        SpatialForce<value_type>& force(int body)
        {
            return workspace.f_data()[workspace.body_index(body, scratch())];
        }

        ARTICULUS_FORCEINLINE const CompactInertia<value_type>& inertia(int body) const
        {
            return workspace.compact_inertia(body, packed_robot);
        }

        ARTICULUS_FORCEINLINE SpatialMatrix6<value_type> inertia_matrix(int body) const
        {
            return workspace.inertia_matrix(body, packed_robot);
        }

        SpatialMatrix6<value_type>& articulated_inertia(int body)
        {
            return workspace.articulated_inertia_data()[workspace.body_index(body, scratch())];
        }

        void set_articulated_inertia(int body, const SpatialMatrix6<value_type>& value)
        {
            articulated_inertia(body) = value;
        }

        SpatialInertia<value_type>& crba_composite_inertia(int body)
        {
            return workspace.crba_composite_inertia(body, scratch());
        }

        void set_crba_composite_inertia(int body, const SpatialInertia<value_type>& value)
        {
            crba_composite_inertia(body) = value;
        }

        SpatialForce<value_type>& articulated_bias(int body)
        {
            return workspace.articulated_bias_data()[workspace.body_index(body, scratch())];
        }

        void set_articulated_bias(int body, const SpatialForce<value_type>& value)
        {
            articulated_bias(body) = value;
        }

        SpatialForce<value_type>& articulated_U(int body, int column)
        {
            return workspace
                .articulated_U_data()[workspace.articulated_U_index(body, column, scratch())];
        }

        void set_articulated_U(int body, int column, const SpatialForce<value_type>& value)
        {
            articulated_U(body, column) = value;
        }

        value_type articulated_u(int body, int column) const
        {
            if (tangent_u_override != nullptr) {
                return tangent_u_override[workspace.articulated_U_index(body, column, 0)];
            }
            return workspace
                .articulated_u_data()[workspace.articulated_U_index(body, column, scratch())];
        }

        void set_articulated_u(int body, int column, value_type value)
        {
            if (tangent_u_override != nullptr) {
                tangent_u_override[workspace.articulated_U_index(body, column, 0)] = value;
                return;
            }
            workspace.articulated_u_data()[workspace.articulated_U_index(body, column, scratch())]
                = value;
        }

        value_type articulated_D_factor(int body, int row, int column) const
        {
            return workspace.articulated_D_factor_data()[workspace.articulated_D_index(
                body, row, column, scratch())];
        }

        void set_articulated_D_factor(int body, int row, int column, value_type value)
        {
            workspace.articulated_D_factor_data()[workspace.articulated_D_index(
                body, row, column, scratch())] = value;
        }

        value_type articulated_D_inverse_scalar(int body) const
        {
            return workspace
                .articulated_D_inverse_scalar_data()[workspace.body_index(body, scratch())];
        }

        void set_articulated_D_inverse_scalar(int body, value_type value)
        {
            workspace.articulated_D_inverse_scalar_data()[workspace.body_index(body, scratch())]
                = value;
        }

        int joint_dimension(int body) const { return workspace.joint_nv_data()[body]; }
        int velocity_index(int body) const { return model.v_index()[body]; }

        // See the scalar context: the parent's own v_index/dimension,
        // indexed by the child body, for CRBA's ancestor walk.
        int parent_v_index(int body) const { return model.parent_v_index()[body]; }
        int parent_dimension(int body) const { return model.parent_dimension()[body]; }

        int ancestor_column_begin(int body) const { return model.ancestor_column_offset()[body]; }
        int ancestor_column_end(int body) const { return model.ancestor_column_offset()[body + 1]; }
        int ancestor_column(int index) const { return model.ancestor_columns()[index]; }

        transform_type& minv_world_transform(int body)
        {
            return workspace.world_transform(body, scratch());
        }

        motion_type& world_subspace(int velocity_index)
        {
            return workspace.world_subspace(velocity_index, scratch());
        }

        // --- Minv / analytical-derivative scratch (all per packed robot) ---
        int subtree_total() const { return storage->subtree_total; }
        int crba_subtree_column_begin(int body) const { return storage->subtree.offset[body]; }
        int crba_subtree_column_end(int body) const { return storage->subtree.offset[body + 1]; }
        int crba_subtree_column(int index) const { return storage->subtree.columns[index]; }

        int crba_subtree_child_offset(int body) const
        {
            return storage->subtree.child_offset[body];
        }

        SpatialForce<value_type>& crba_subtree_force(int body, int local_column)
        {
            return storage->subtree_force[static_cast<std::size_t>(slot) * subtree_total()
                + storage->subtree.offset[body] + local_column];
        }

        void clear_crba_subtree_forces()
        {
            SpatialForce<value_type>* begin
                = &storage->subtree_force[0] + static_cast<std::size_t>(slot) * subtree_total();
            for (int index = 0; index < subtree_total(); ++index) {
                begin[index] = SpatialForce<value_type> { };
            }
        }

        SpatialForce<value_type>& minv_world_u(int velocity_index)
        {
            return storage->minv_u[static_cast<std::size_t>(slot) * model.nv() + velocity_index];
        }

        SpatialForce<value_type>& minv_world_udinv(int velocity_index)
        {
            return storage
                ->minv_udinv[static_cast<std::size_t>(slot) * model.nv() + velocity_index];
        }

        SpatialForce<value_type>& minv_fcrb(int body, int column)
        {
            const auto& subtree = storage->subtree;
            return storage->minv_fcrb[(static_cast<std::size_t>(slot) * subtree.carry_slots
                                          + subtree.carry_slot[static_cast<std::size_t>(body)])
                    * model.nv()
                + column];
        }

        void minv_clear(T*)
        {
            const std::size_t count = static_cast<std::size_t>(model.nv()) * model.nv();
            value_type* block = &storage->minv[0] + static_cast<std::size_t>(slot) * count;
            for (std::size_t index = 0; index < count; ++index) {
                block[index] = value_type { };
            }
        }

        value_type& minv_entry(T*, int row, int column)
        {
            return storage->minv[static_cast<std::size_t>(slot) * model.nv() * model.nv()
                + static_cast<std::size_t>(row) * model.nv() + column];
        }

        value_type* minv_block()
        {
            return &storage->minv[0] + static_cast<std::size_t>(slot) * model.nv() * model.nv();
        }

        const value_type* minv_block() const
        {
            return &storage->minv[0] + static_cast<std::size_t>(slot) * model.nv() * model.nv();
        }

        // Write a packed nv x nv block out in the batch layout.
        void write_matrix(T* output, const value_type* block) const
        {
            const int nv = model.nv();
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    store_mass_matrix_entry(output, row, column, block[row * nv + column]);
                }
            }
        }

        void minv_finish(T* Minv)
        {
            if (Minv != nullptr) {
                write_matrix(Minv, minv_block());
            }
        }

        // Overwrite the lanes whose joint-space inertia failed with NaN in a
        // packed nv x nv block (Width contiguous lanes per entry).
        void poison_packed_matrix(value_type* block) const
        {
            if (!any_mask(aba_failed)) {
                return;
            }
            const value_type nan(std::numeric_limits<T>::quiet_NaN());
            const std::size_t count = static_cast<std::size_t>(model.nv()) * model.nv();
            for (std::size_t index = 0; index < count; ++index) {
                block[index] = select(aba_failed, nan, block[index]);
            }
        }

        // Scatter a packed nv x nv block straight to the caller's robot-major
        // output array, skipping an intermediate OutputTile copy. `output_count`
        // is the number of dense nv x nv matrices written by the calling pass so
        // the streaming threshold accounts for the full output footprint.
        void scatter_packed_matrix(
            const value_type* block, T* destination, int output_count = 1) const
        {
            static_assert(sizeof(value_type) == static_cast<std::size_t>(Width) * sizeof(T),
                "Pack<T, Width> must store Width contiguous scalars");
            const int robot = packed_robot * Width;
            const int entries = model.nv() * model.nv();
            const int lanes = std::min(Width, workspace.batch_size() - robot);
            const std::size_t total_bytes = static_cast<std::size_t>(workspace.batch_size())
                * static_cast<std::size_t>(entries) * static_cast<std::size_t>(output_count)
                * sizeof(T);
            scatter_robots<T, Width>(reinterpret_cast<const T*>(block), entries, robot, lanes,
                destination, total_bytes >= scatter_stream_threshold_bytes());
        }

        // Overwrite the lanes whose joint-space inertia failed with NaN in a
        // dense nv x nv batch-layout output (same rule as finish_aba()).
        void poison_matrix(T* output) const
        {
            if (!any_mask(aba_failed)) {
                return;
            }
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t entry = 0; entry < static_cast<std::size_t>(model.nv()) * model.nv();
                ++entry) {
                for (int lane = 0; lane < lanes; ++lane) {
                    if (aba_failed[lane]) {
                        output[entry * batch_size + base + lane] = nan;
                    }
                }
            }
        }

        motion_type& world_v(int body)
        {
            return storage->world_v[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        motion_type& world_a(int body)
        {
            return storage->world_a[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialMatrix6<value_type>& inertia6(int body)
        {
            return storage->inertia6[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialMatrix6<value_type>& coriolis6(int body)
        {
            return storage->coriolis6[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialMatrix6<value_type>& tangent_inertia6(int body)
        {
            return storage
                ->tangent_inertia6[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialMatrix6<value_type>& tangent_coriolis6(int body)
        {
            return storage
                ->tangent_coriolis6[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        motion_type& coord_c0(int k)
        {
            return storage->coord_c0[static_cast<std::size_t>(slot) * model.nv() + k];
        }

        motion_type& coord_dv(int k)
        {
            return storage->coord_dv[static_cast<std::size_t>(slot) * model.nv() + k];
        }

        motion_type& coord_e(int k)
        {
            return storage->coord_e[static_cast<std::size_t>(slot) * model.nv() + k];
        }

        value_type* dtau_dq_block()
        {
            return &storage->dtau_dq[0] + static_cast<std::size_t>(slot) * model.nv() * model.nv();
        }

        value_type* dtau_dv_block()
        {
            return &storage->dtau_dv[0] + static_cast<std::size_t>(slot) * model.nv() * model.nv();
        }

        void store_rnea_mass_entry(int row, int k, value_type value) const
        {
            store_mass_matrix_entry(rnea_mass_tile, row, k, value);
            if (k != row) {
                store_mass_matrix_entry(rnea_mass_tile, k, row, value);
            }
        }

        void add_rnea_mass_diagonal(int coordinate, value_type value) const
        {
            add_mass_matrix_diagonal(rnea_mass_tile, coordinate, value);
        }

        void store_dtau_dq_entry(int row, int k, value_type value)
        {
            dtau_dq_block()[static_cast<std::size_t>(row) * model.nv() + k] = value;
        }

        void add_dtau_dq_entry(int row, int k, value_type value)
        {
            dtau_dq_block()[static_cast<std::size_t>(row) * model.nv() + k] += value;
        }

        void store_dtau_dv_entry(int row, int k, value_type value)
        {
            dtau_dv_block()[static_cast<std::size_t>(row) * model.nv() + k] = value;
        }

        void store_dtau_dq(int body, int column, int k, value_type value)
        {
            store_dtau_dq_entry(model.v_index()[body] + column, k, value);
        }

        void store_dtau_dv(int body, int column, int k, value_type value)
        {
            store_dtau_dv_entry(model.v_index()[body] + column, k, value);
        }

        // CRBA's dense mass-matrix output. Row-major per robot (matching the
        // scalar backend), robot-major: M[(environment * nv + row) * nv + column].
        void clear_mass_matrix(T* M) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const int nv = model.nv();
            for (int entry = 0; entry < nv * nv; ++entry) {
                store_lanes<T, Width>(
                    value_type { }, M, static_cast<std::size_t>(entry) * batch_size + base, lanes);
            }
        }

        void store_mass_matrix_entry(T* M, int row, int column, value_type value) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const int nv = model.nv();
            store_lanes<T, Width>(
                value, M, static_cast<std::size_t>(row * nv + column) * batch_size + base, lanes);
        }

        ARTICULUS_FORCEINLINE value_type tau(int body, int column) const
        {
            const int vi = model.v_index()[body];
            return (vi >= 0 && tau_input != nullptr)
                ? load_pack_coordinate<T, Width>(tau_input, vi + column)
                : value_type { };
        }

        // See core/joint_dynamics.hpp.
        // One coordinate of a coordinate array laid out as v_input.
        ARTICULUS_FORCEINLINE value_type input_coordinate(
            const T* input, int body, int column) const
        {
            return load_pack_coordinate<T, Width>(input, model.v_index()[body] + column);
        }

        ARTICULUS_FORCEINLINE value_type joint_velocity_coordinate(int coordinate) const
        {
            return load_pack_coordinate<T, Width>(v_input, coordinate);
        }

        value_type aba_torque(int body, int column) const
        {
            value_type value = tau(body, column);
            if (workspace.has_passive_joint_torque()) {
                const int vi = model.v_index()[body] + column;
                value -= workspace.passive_joint_torque(
                    vi, packed_robot, joint_velocity_coordinate(vi));
            }
            return value;
        }

        bool has_joint_dynamics() const
        {
            return workspace.has_armature() || workspace.has_passive_joint_torque();
        }

        bool has_armature() const { return workspace.has_armature(); }

        value_type joint_armature(int body, int column) const
        {
            return workspace.armature(model.v_index()[body] + column, packed_robot);
        }

        value_type joint_passive_slope(int body, int column) const
        {
            const int vi = model.v_index()[body] + column;
            return v_input != nullptr && workspace.has_passive_joint_torque()
                ? workspace.passive_joint_slope(vi, packed_robot, joint_velocity_coordinate(vi))
                : value_type { };
        }

        value_type joint_dynamics_torque(int body, int column) const
        {
            const int vi = model.v_index()[body] + column;
            value_type result { };
            if (a_input != nullptr && workspace.has_armature()) {
                result += workspace.armature(vi, packed_robot)
                    * load_pack_coordinate<T, Width>(a_input, vi);
            }
            if (v_input != nullptr && workspace.has_passive_joint_torque()) {
                result += workspace.passive_joint_torque(
                    vi, packed_robot, joint_velocity_coordinate(vi));
            }
            return result;
        }

        value_type joint_dynamics_torque_tangent(int body, int column) const
        {
            const int vi = model.v_index()[body] + column;
            value_type result { };
            if (da_input != nullptr && workspace.has_armature()) {
                result += workspace.armature(vi, packed_robot)
                    * load_pack_coordinate<T, Width>(da_input, vi);
            }
            if (dv_input != nullptr) {
                result += joint_passive_slope(body, column)
                    * load_pack_coordinate<T, Width>(dv_input, vi);
            }
            return result;
        }

        ARTICULUS_FORCEINLINE void add_torque(int body, int column, value_type value)
        {
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                load_pack_coordinate<T, Width>(tau_output, vi) + value, tau_output, vi);
        }

        ARTICULUS_FORCEINLINE void add_torque_tangent(int body, int column, value_type value)
        {
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                load_pack_coordinate<T, Width>(dtau_output, vi) + value, dtau_output, vi);
        }

        void add_mass_matrix_diagonal(T* M, int coordinate, value_type value) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const std::size_t index
                = static_cast<std::size_t>(coordinate * model.nv() + coordinate) * batch_size
                + base;
            store_lanes<T, Width>(load_lanes<T, Width>(M, index, lanes) + value, M, index, lanes);
        }

        void add_dtau_dv_diagonal(int coordinate, value_type value)
        {
            dtau_dv_block()[static_cast<std::size_t>(coordinate) * model.nv() + coordinate]
                += value;
        }

        ARTICULUS_FORCEINLINE void store_acceleration(int body, int column, value_type value)
        {
            const int vi = model.v_index()[body];
            if (vi >= 0) {
                store_pack_coordinate<T, Width>(value, acceleration_output, vi + column);
            }
        }

        void reset_aba_joint(int body)
        {
            const int dimension = joint_dimension(body);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    set_articulated_D_factor(body, row, column, value_type { });
                }
                set_articulated_U(body, row, SpatialForce<value_type> { });
                set_articulated_u(body, row, value_type { });
            }
            set_articulated_D_inverse_scalar(body, value_type { });
        }

        // The tolerance is a per-body, subtree-scaled scalar computed by
        // Model and shared by every lane. A lane that is not clearly positive
        // (including NaN) is recorded in aba_failed. Lanes are independent
        // robots, so the pass keeps going (returns true) and the healthy lanes
        // finish; finish_aba() then poisons the failed lanes.
        // Gated by ARTICULUS_ENABLE_RUNTIME_VALIDATION like the other backends:
        // with validation off nothing is checked and aba_failed stays empty.
        bool valid_joint_inertia(int body, value_type value)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            // Failures are rare, so the common case is one compare-and-test and
            // one predictable branch; the running mask is only built on failure.
            const value_type& tolerance = workspace.joint_inertia_tolerance(body, packed_robot);
            if (any_not_greater(value, tolerance)) {
                aba_failed = aba_failed || !(value > tolerance);
            }
#else
            (void)body;
            (void)value;
#endif
            return true;
        }

        bool factor_joint_matrix(
            int body, const value_type* matrix, int dimension, value_type* factor)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::simd::detail::factor_joint_matrix<T, Width>(
                workspace.joint_inertia_tolerance(body, packed_robot), matrix, dimension, factor,
                aba_failed);
#else
            (void)body;
            articulus::detail::algorithm_core::unchecked_factor_joint_matrix(
                matrix, dimension, factor);
#endif
            return true;
        }

        template <int N = 0, class Get, class Set>
        bool factor_joint_matrix_in_place(int body, int dimension, Get&& get, Set&& set)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::simd::detail::factor_joint_matrix_in_place<T, Width, N>(
                workspace.joint_inertia_tolerance(body, packed_robot), dimension, get, set,
                aba_failed);
#else
            (void)body;
            articulus::detail::algorithm_core::unchecked_factor_joint_matrix_in_place<value_type,
                N>(dimension, get, set);
#endif
            return true;
        }

        // Never reached: the checks above never stop the pass.
        void handle_aba_failure(int) const { }

        // Overwrite every generalized acceleration of each failed lane with NaN,
        // so a robot's output is either fully valid or entirely NaN. Only
        // lanes that failed are changed, and nothing runs when none failed.
        void finish_aba()
        {
            // No acceleration output (impulse_dynamics' factorization): the caller poisons its
            // own outputs (poison()).
            if (acceleration_output == nullptr || !any_mask(aba_failed)) {
                return;
            }
            const value_type nan(std::numeric_limits<T>::quiet_NaN());
            for (int dof = 0; dof < model.nv(); ++dof) {
                const value_type value = load_pack_coordinate<T, Width>(acceleration_output, dof);
                store_pack_coordinate<T, Width>(
                    select(aba_failed, nan, value), acceleration_output, dof);
            }
        }

        motion_type joint_subspace(int body, int column) const
        {
            return workspace.joint_subspace_data(body)[column];
        }

        SubspaceKind subspace_kind(int body, int column) const
        {
            return model.joint_subspace_kind()[static_cast<std::size_t>(body) * 6 + column];
        }

        ARTICULUS_FORCEINLINE motion_type joint_motion(int body, const T* input) const
        {
            if constexpr (HasMimic) {
                const int source = model.mimic_source()[body];
                if (source >= 0) {
                    Pack<T, Width> coordinate = Pack<T, Width>(model.mimic_multiplier()[body])
                        * load_pack_coordinate<T, Width>(input, model.v_index()[source]);
                    return packed_joint_motion<T, Width>(
                        workspace.joint_subspace_data(body), &coordinate, 1);
                }
            }
            const int vi = model.v_index()[body];
            Pack<T, Width> coordinates[6] { };
            if (vi >= 0) {
                for (int column = 0; column < workspace.joint_nv_data()[body]; ++column) {
                    coordinates[column] = load_pack_coordinate<T, Width>(input, vi + column);
                }
            }
            return packed_joint_motion<T, Width>(
                workspace.joint_subspace_data(body), coordinates, workspace.joint_nv_data()[body]);
        }

        motion_type joint_velocity(int body) const { return joint_motion(body, v_input); }
        motion_type joint_acceleration(int body) const { return joint_motion(body, a_input); }

        bool has_external_forces() const
        {
            return external_forces != nullptr || contact_set != nullptr;
        }

        bool has_external_force_tangents() const
        {
            return external_force_tangents != nullptr || contact_set != nullptr;
        }

        SpatialForce<value_type> external_force(int body)
        {
            SpatialForce<value_type> result = external_forces == nullptr
                ? SpatialForce<value_type> { }
                : load_external_force<T, Width>(external_forces, body, model.num_bodies(),
                      workspace.batch_size(), packed_robot * Width);
            if (contact_set != nullptr) {
                result += contact_wrench(body);
            }
            return result;
        }

        SpatialForce<value_type>& contact_wrench(int body)
        {
            return workspace.contact_wrench(body, scratch());
        }

        // Value `entry` of contact `contact`'s reference, 7 values per contact, robot-major:
        // `references[robot * 7 * count + contact * 7 + entry]`.
        value_type constraint_reference(int contact, int entry) const
        {
            return load_robot_major<T, Width>(constraint_references, contact * 7 + entry,
                contact_set->count * 7, workspace.batch_size(), packed_robot * Width);
        }

        SpatialForce<value_type>& constraint_force(int contact)
        {
            return workspace.constraint_force(contact, scratch());
        }

        SpatialMotion<value_type>& constraint_offset(int contact)
        {
            return workspace.constraint_offset(contact, scratch());
        }

        SpatialForce<value_type>& constraint_base_force(int contact)
        {
            return workspace.constraint_base_force(contact, scratch());
        }

        // A robot that has not converged did not shrink its residual by the stall ratio (all
        // squared); the pack then decreases mu for all its robots.
        // The pack's robots; the lanes past the batch's end pad the last pack and never decide.
        int constraint_lanes() const { return output_lanes(); }

        // The pack's robots; the lanes past the batch's end are never written.
        int output_lanes() const
        {
            const int remaining = workspace.batch_size() - packed_robot * Width;
            return remaining < Width ? remaining : Width;
        }

        bool constraint_stalled(value_type norm, value_type previous, T stall, T tolerance) const
        {
            for (int lane = 0; lane < constraint_lanes(); ++lane) {
                if (norm.lane(lane) > tolerance && norm.lane(lane) > stall * previous.lane(lane)) {
                    return true;
                }
            }
            return false;
        }

        // The mass solve's residual is the step buffer, b (null is zero), and so is its result.
        void constraint_step_begin(const T* b)
        {
            for (int i = 0; i < model.nv(); ++i) {
                store_pack_coordinate<T, Width>(
                    b != nullptr ? load_pack_coordinate<T, Width>(b, i) : value_type { },
                    constraint_step_data, i);
            }
            dtau_output = constraint_step_data;
            ddq_output = constraint_step_data;
        }

        void constraint_step_store(T* x) const
        {
            for (int i = 0; i < model.nv(); ++i) {
                store_pack_coordinate<T, Width>(
                    load_pack_coordinate<T, Width>(constraint_step_data, i), x, i);
            }
        }

        // x = base + the step.
        void constraint_step_from(T* x, const T* base) const
        {
            for (int i = 0; i < model.nv(); ++i) {
                store_pack_coordinate<T, Width>(load_pack_coordinate<T, Width>(base, i)
                        + load_pack_coordinate<T, Width>(constraint_step_data, i),
                    x, i);
            }
        }

        void constraint_copy(T* target, const T* source) const
        {
            for (int i = 0; i < model.nv(); ++i) {
                store_pack_coordinate<T, Width>(
                    load_pack_coordinate<T, Width>(source, i), target, i);
            }
        }

        // Contact `contact`'s frame transform from the world, 12 values (E row by row, then r),
        // `frames[(contact * 12 + entry) * batch_size + robot]`.
        void store_constraint_frame(
            T* frames, int contact, const SpatialTransform<value_type>& W) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const auto put = [&](int entry, value_type value) {
                const std::size_t index
                    = static_cast<std::size_t>(contact * 12 + entry) * batch_size + base;
                for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                    frames[index + lane] = value.lane(lane);
                }
            };
            for (int k = 0; k < 9; ++k) {
                put(k, W.E.v[k]);
            }
            for (int k = 0; k < 3; ++k) {
                put(9 + k, W.r[k]);
            }
        }

        // rhs = x - rhs (null x is zero).
        void constraint_subtract_from(T* rhs, const T* x) const
        {
            for (int i = 0; i < model.nv(); ++i) {
                const value_type base
                    = x != nullptr ? load_pack_coordinate<T, Width>(x, i) : value_type { };
                store_pack_coordinate<T, Width>(
                    base - load_pack_coordinate<T, Width>(rhs, i), rhs, i);
            }
        }

        // Every robot: the iteration stops for the pack when all its robots have converged.
        bool constraint_converged(value_type norm, T tolerance) const
        {
            for (int lane = 0; lane < constraint_lanes(); ++lane) {
                if (!(norm.lane(lane) <= tolerance)) {
                    return false;
                }
            }
            return true;
        }

        SpatialForce<value_type>& contact_tangent(int body)
        {
            return workspace.contact_tangent(body, scratch());
        }

        SpatialMotion<value_type>& contact_motion(int body)
        {
            return workspace.contact_motion(body, scratch());
        }

        value_type contact_value(const T* array, int entry) const
        {
            if (tangent_group_count > 1 && array == contact_force_tangents) {
                return load_robot_major_group<T, Width>(array, entry, contact_set->force_dimension,
                    workspace.batch_size(), packed_robot * Width, tangent_group_count,
                    tangent_group_index);
            }
            return load_robot_major<T, Width>(array, entry, contact_set->force_dimension,
                workspace.batch_size(), packed_robot * Width);
        }

        void store_contact_value(T* array, int entry, value_type value) const
        {
            store_robot_major<T, Width>(value, array, entry, contact_set->force_dimension,
                workspace.batch_size(), packed_robot * Width);
        }

        // Jc += value at (row, coordinate), the matrix of each robot column-major, robot-major:
        // `Jc[robot * force_dimension * nv + coordinate * force_dimension + row]`. A mimic column
        // adds to its source's.
        void add_contact_jacobian_entry(
            T* Jc, int row, int body, int column, value_type value) const
        {
            int coordinate = model.v_index()[body] + column;
            if constexpr (HasMimic) {
                const int source = model.mimic_source()[body];
                if (source >= 0) {
                    coordinate = model.v_index()[source];
                    value = value_type(model.mimic_multiplier()[body]) * value;
                }
            }
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const int dimension = contact_set->force_dimension;
            const std::size_t entry = static_cast<std::size_t>(coordinate) * dimension + row;
            for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                const std::size_t index
                    = static_cast<std::size_t>(base + lane) * dimension * model.nv() + entry;
                Jc[index] += value.lane(lane);
            }
        }

        // Mimic hooks (see core/rnea.hpp project_mimic_torques): tau[source] +=
        // kappa * (s_m . f_m) for every mimic joint.
        int mimic_count() const { return model.num_mimic_joints(); }

        void accumulate_mimic_torque(int index)
        {
            const auto& mimic = model.mimic_joints()[index];
            const int vi = model.v_index()[mimic.source_body];
            const value_type contribution = value_type(mimic.multiplier)
                * articulus::detail::algorithm_core::motion_force_dot(
                    workspace.joint_subspace_data(mimic.body)[0], force(mimic.body));
            store_pack_coordinate<T, Width>(
                load_pack_coordinate<T, Width>(tau_output, vi) + contribution, tau_output, vi);
        }

        // Mimic clusters: the core algorithms reach the cluster tables and the per-robot
        // scratch through these accessors (see the scalar context).
        const ModelView<T>& mimic_view() const { return workspace.mimic_view(); }

        SpatialForce<value_type>* mimic_ub() const
        {
            return mimic_storage->ub.data() + slot * mimic_storage->K;
        }

        SpatialForce<value_type>* mimic_ustar() const
        {
            return mimic_storage->ustar.data() + slot * mimic_storage->K;
        }

        value_type* mimic_dacc() const
        {
            return mimic_storage->dacc.data() + slot * mimic_storage->K2;
        }

        value_type* mimic_dstar() const
        {
            return mimic_storage->dstar.data() + slot * mimic_storage->K2;
        }

        value_type* mimic_eacc() const
        {
            return mimic_storage->eacc.data() + slot * mimic_storage->K;
        }

        value_type* mimic_estar() const
        {
            return mimic_storage->estar.data() + slot * mimic_storage->K;
        }

        value_type* mimic_value() const
        {
            return mimic_storage->value.data() + slot * mimic_storage->C;
        }

        value_type* mimic_tmp() const
        {
            return mimic_storage->tmp.data() + slot * mimic_storage->TMP;
        }

        const int* mimic_sq_offset() const { return mimic_storage->sq_offset.data(); }

        value_type* mimic_minv_e() const
        {
            return mimic_storage->minv_e.data() + slot * mimic_storage->E;
        }

        value_type* mimic_minv_y() const
        {
            return mimic_storage->minv_y.data() + slot * mimic_storage->Y;
        }

        const int* mimic_minv_e_offset() const { return mimic_storage->e_offset.data(); }
        const int* mimic_minv_start() const { return mimic_storage->start.data(); }

        // Pivots of the open-variable blocks: like valid_joint_inertia(), a lane that is not
        // clearly positive is recorded and the pass continues (finish_aba() poisons it).
        value_type cluster_sqrt(value_type value) const { return math::sqrt(value); }

        bool cluster_positive(value_type value)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const value_type zero(T(0));
            if (any_not_greater(value, zero)) {
                aba_failed = aba_failed || !(value > zero);
            }
#else
            (void)value;
#endif
            return true;
        }

        ARTICULUS_FORCEINLINE void store_torque(int body, int column, value_type value)
        {
            store_pack_coordinate<T, Width>(value, tau_output, model.v_index()[body] + column);
        }

        // Frame arrays of frame_kinematics, robot-major with frame_blocks blocks of `entries`
        // values per robot: array[robot * frame_blocks * entries + index * entries + entry].
        int frame_blocks { 0 };

        std::size_t frame_array_index(int index, int entries, int entry, int robot) const
        {
            return static_cast<std::size_t>(robot) * frame_blocks * entries
                + static_cast<std::size_t>(index) * entries + entry;
        }

        value_type load_frame_entry(const T* array, int index, int entries, int entry) const
        {
            if constexpr (FrameTiled) {
                return value_type::load(
                    array + (static_cast<std::size_t>(index) * entries + entry) * Width);
            } else {
                std::array<T, Width> values { };
                const int base = packed_robot * Width;
                for (int lane = 0; lane < Width && base + lane < workspace.batch_size(); ++lane) {
                    values[static_cast<std::size_t>(lane)]
                        = array[frame_array_index(index, entries, entry, base + lane)];
                }
                return value_type::load(values.data());
            }
        }

        int jacobian_coordinate(int body, int column) const
        {
            return articulus::detail::algorithm_core::jacobian_coordinate_of<HasMimic>(
                model.mimic_source().data(), model.v_index().data(), body, column);
        }

        value_type jacobian_weight(int body) const
        {
            return articulus::detail::algorithm_core::jacobian_weight_of<HasMimic, value_type>(
                model.mimic_source().data(), model.mimic_multiplier().data(), body);
        }

        void add_frame_motion(T* array, int index, const motion_type& motion) const
        {
            const auto current = load_frame_force(array, index);
            store_frame_entry(array, index, 6, 0, current.torque.x + motion.angular.x);
            store_frame_entry(array, index, 6, 1, current.torque.y + motion.angular.y);
            store_frame_entry(array, index, 6, 2, current.torque.z + motion.angular.z);
            store_frame_entry(array, index, 6, 3, current.force.x + motion.linear.x);
            store_frame_entry(array, index, 6, 4, current.force.y + motion.linear.y);
            store_frame_entry(array, index, 6, 5, current.force.z + motion.linear.z);
        }

        Vec3<value_type> load_frame_vector(const T* array, int index) const
        {
            return { load_frame_entry(array, index, 3, 0), load_frame_entry(array, index, 3, 1),
                load_frame_entry(array, index, 3, 2) };
        }

        void add_frame_vector(T* array, int index, const Vec3<value_type>& value) const
        {
            const auto current = load_frame_vector(array, index);
            store_frame_entry(array, index, 3, 0, current.x + value.x);
            store_frame_entry(array, index, 3, 1, current.y + value.y);
            store_frame_entry(array, index, 3, 2, current.z + value.z);
        }

        void store_vector(T* array, const Vec3<value_type>& value) const
        {
            store_frame_entry(array, 0, 3, 0, value.x);
            store_frame_entry(array, 0, 3, 1, value.y);
            store_frame_entry(array, 0, 3, 2, value.z);
        }

        value_type load_vector_entry(const T* array, int entry) const
        {
            return load_frame_entry(array, 0, 3, entry);
        }

        void store_frame_entry(T* array, int index, int entries, int entry, value_type value) const
        {
            if constexpr (FrameTiled) {
                value.store(array + (static_cast<std::size_t>(index) * entries + entry) * Width);
            } else {
                std::array<T, Width> values { };
                value.store(values.data());
                const int base = packed_robot * Width;
                for (int lane = 0; lane < Width && base + lane < workspace.batch_size(); ++lane) {
                    array[frame_array_index(index, entries, entry, base + lane)]
                        = values[static_cast<std::size_t>(lane)];
                }
            }
        }

        void add_frame_entry(T* array, int index, int entries, int entry, value_type value) const
        {
            store_frame_entry(array, index, entries, entry,
                load_frame_entry(array, index, entries, entry) + value);
        }

        SpatialForce<value_type> load_frame_force(const T* array, int index) const
        {
            return { { load_frame_entry(array, index, 6, 0), load_frame_entry(array, index, 6, 1),
                         load_frame_entry(array, index, 6, 2) },
                { load_frame_entry(array, index, 6, 3), load_frame_entry(array, index, 6, 4),
                    load_frame_entry(array, index, 6, 5) } };
        }

        void store_frame_motion(T* array, int index, const motion_type& motion) const
        {
            store_frame_entry(array, index, 6, 0, motion.angular.x);
            store_frame_entry(array, index, 6, 1, motion.angular.y);
            store_frame_entry(array, index, 6, 2, motion.angular.z);
            store_frame_entry(array, index, 6, 3, motion.linear.x);
            store_frame_entry(array, index, 6, 4, motion.linear.y);
            store_frame_entry(array, index, 6, 5, motion.linear.z);
        }

        template <class Pose> void store_frame_pose(T* array, int index, const Pose& pose) const
        {
            const auto& rotation = pose.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                store_frame_entry(array, index, 12, entry, rotation.v[entry]);
            }
            store_frame_entry(array, index, 12, 9, pose.translation.x);
            store_frame_entry(array, index, 12, 10, pose.translation.y);
            store_frame_entry(array, index, 12, 11, pose.translation.z);
        }

        transform_type frame_transform(int frame) const
        {
            return transform_type::from_pose(workspace.frame_transform_data()[frame]);
        }

        motion_type& frame_velocity(int frame)
        {
            return workspace.frame_v_data()[workspace.frame_index(frame, packed_robot)];
        }

        motion_type& frame_acceleration(int frame)
        {
            return workspace.frame_a_data()[workspace.frame_index(frame, packed_robot)];
        }

        // rnea_jvp() tangent companions (Workspace::JvpStorage), one spatial quantity
        // per body per worker slot, exactly like velocity()/acceleration()/force() above
        // but indexed by `slot` instead of `packed_robot` (a worker's JVP scratch is
        // reused across the packed-robot jobs it runs, never shared with another worker).
        motion_type& tangent_velocity(int body)
        {
            return jvp_storage
                ->tangent_velocity[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        motion_type& tangent_acceleration(int body)
        {
            return jvp_storage
                ->tangent_acceleration[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialForce<value_type>& tangent_force(int body)
        {
            return jvp_storage
                ->tangent_force[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        // joint_motion()'s mimic-aware subspace contraction, reused verbatim for the
        // tangent inputs (see the scalar context for why this already does the right
        // thing for a mimic body: its tangent reflects its source coordinate's own
        // tangent, weighted by the same multiplier as the primal).
        motion_type joint_motion_tangent(int body) const
        {
            return dq_input != nullptr ? joint_motion(body, dq_input) : motion_type { };
        }

        motion_type joint_velocity_tangent(int body) const
        {
            return dv_input != nullptr ? joint_motion(body, dv_input) : motion_type { };
        }

        // nullptr reads as a zero tangent (aba_jvp()/inverse_mass_matvec() use this:
        // da = 0 there by construction).
        motion_type joint_acceleration_tangent(int body) const
        {
            return da_input != nullptr ? joint_motion(body, da_input) : motion_type { };
        }

        SpatialForce<value_type> external_force_tangent(int body)
        {
            SpatialForce<value_type> result = external_force_tangents == nullptr
                ? SpatialForce<value_type> { }
                : load_external_force_group<T, Width>(external_force_tangents, body,
                      model.num_bodies(), workspace.batch_size(), packed_robot * Width,
                      tangent_group_count, tangent_group_index);
            if (contact_set != nullptr) {
                result += contact_tangent(body);
            }
            return result;
        }

        ARTICULUS_FORCEINLINE void store_torque_tangent(int body, int column, value_type value)
        {
            store_pack_coordinate<T, Width>(value, dtau_output, model.v_index()[body] + column);
        }

        // Mimic hook, mirroring accumulate_mimic_torque() above: the tangent of the
        // generalized force on an independent coordinate is its own joint force
        // tangent plus multiplier * (s_m . tangent_force_m) of each mimic body it
        // drives (see algorithm_core::project_mimic_torques_jvp).
        void accumulate_mimic_torque_tangent(int index)
        {
            const auto& mimic = model.mimic_joints()[index];
            const int vi = model.v_index()[mimic.source_body];
            const value_type contribution = value_type(mimic.multiplier)
                * articulus::detail::algorithm_core::motion_force_dot(
                    workspace.joint_subspace_data(mimic.body)[0], tangent_force(mimic.body));
            store_pack_coordinate<T, Width>(
                load_pack_coordinate<T, Width>(dtau_output, vi) + contribution, dtau_output, vi);
        }

        // aba_jvp()'s matrix-free mass solve reads its residual r = dtau - g back out
        // of dtau_output, which rnea_jvp's tangent pass left holding g and the
        // *_jvp_tangent() entry point then overwrites in place with r (see the scalar
        // context).
        ARTICULUS_FORCEINLINE value_type residual_component(int body, int column) const
        {
            return load_pack_coordinate<T, Width>(dtau_output, model.v_index()[body] + column);
        }

        ARTICULUS_FORCEINLINE void store_ddq(int body, int column, value_type value)
        {
            const int vi = model.v_index()[body];
            if (vi >= 0) {
                store_pack_coordinate<T, Width>(value, ddq_output, vi + column);
            }
        }

        // Like finish_aba(), but for a caller-given nv-length batch buffer instead of
        // acceleration_output: aba_jvp()/inverse_mass_matvec() run their own matrix-
        // free solve AFTER finish_aba() has already poisoned the primal a of a
        // failed lane, so the JVP answer computed from that poisoned a (da, or
        // Minv . x) needs its own, separate poisoning pass over its own buffer.
        void poison(T* buffer) const
        {
            if (!any_mask(aba_failed)) {
                return;
            }
            const value_type nan(std::numeric_limits<T>::quiet_NaN());
            for (int dof = 0; dof < model.nv(); ++dof) {
                const value_type value = load_pack_coordinate<T, Width>(buffer, dof);
                store_pack_coordinate<T, Width>(select(aba_failed, nan, value), buffer, dof);
            }
        }

        // rnea_vjp()/aba_vjp() reverse-mode accessors (Workspace::VjpStorage), one
        // spatial quantity per body per worker slot, exactly like tangent_velocity()/
        // tangent_acceleration()/tangent_force() above. A mimic body has no
        // independent coordinate of its own, so every configuration/velocity/
        // acceleration cotangent it would otherwise write to its own column instead
        // scales by its multiplier and lands on its source's column (the adjoint of
        // q_mimic = multiplier * q_source + offset); `column` is always 0 for a mimic
        // body (mimic joints are always scalar).
        SpatialForce<value_type>& velocity_cotangent(int body)
        {
            return vjp_storage
                ->velocity_cotangent[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        SpatialForce<value_type>& acceleration_cotangent(int body)
        {
            return vjp_storage
                ->acceleration_cotangent[static_cast<std::size_t>(slot) * model.num_bodies()
                    + body];
        }

        motion_type& force_cotangent(int body)
        {
            return vjp_storage
                ->force_cotangent[static_cast<std::size_t>(slot) * model.num_bodies() + body];
        }

        ARTICULUS_FORCEINLINE value_type tau_bar(int body, int column) const
        {
            return load_pack_coordinate<T, Width>(tau_bar_input, model.v_index()[body] + column);
        }

        // aba_vjp() only: the cotangent on aba()'s own output a.
        ARTICULUS_FORCEINLINE value_type acceleration_bar(int body, int column) const
        {
            return load_pack_coordinate<T, Width>(
                acceleration_bar_input, model.v_index()[body] + column);
        }

        // The number of columns the reverse traversal's cross-product
        // (configuration-dependence) terms iterate over at `body`: 1 for a mimic body
        // (it still has one real scalar joint, just no independent slot),
        // joint_dimension(body) otherwise.
        int vjp_dimension(int body) const
        {
            if constexpr (HasMimic) {
                if (model.mimic_source()[body] >= 0) {
                    return 1;
                }
            }
            return joint_dimension(body);
        }

        ARTICULUS_FORCEINLINE void accumulate_coordinate_cotangent(
            T* output, int body, int column, value_type value) const
        {
            if (output == nullptr) {
                return;
            }
            if constexpr (HasMimic) {
                const int source = model.mimic_source()[body];
                if (source >= 0) {
                    const int vi = model.v_index()[source];
                    const value_type scaled = value_type(model.mimic_multiplier()[body]) * value;
                    store_pack_coordinate<T, Width>(
                        load_pack_coordinate<T, Width>(output, vi) + scaled, output, vi);
                    return;
                }
            }
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                load_pack_coordinate<T, Width>(output, vi) + value, output, vi);
        }

        void accumulate_q_bar(int body, int column, value_type value) const
        {
            accumulate_coordinate_cotangent(q_bar_output, body, column, value);
        }

        void accumulate_v_bar(int body, int column, value_type value) const
        {
            accumulate_coordinate_cotangent(v_bar_output, body, column, value);
        }

        void accumulate_a_bar(int body, int column, value_type value) const
        {
            accumulate_coordinate_cotangent(a_bar_output, body, column, value);
        }

        // aba_vjp() only: negates an already-accumulated q_bar_output/v_bar_output
        // entry in place (see detail/core/aba_vjp.hpp). Only ever called for an
        // ordinary (non-mimic) body/column, so a direct coordinate load/store is
        // safe here (same convention as store_torque()/store_coordinate() above:
        // this is a batch-layout buffer, never raw-indexed by a packed value_type).
        void negate_q_bar(int body, int column) const
        {
            if (q_bar_output == nullptr) {
                return;
            }
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                -load_pack_coordinate<T, Width>(q_bar_output, vi), q_bar_output, vi);
        }

        void negate_v_bar(int body, int column) const
        {
            if (v_bar_output == nullptr) {
                return;
            }
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                -load_pack_coordinate<T, Width>(v_bar_output, vi), v_bar_output, vi);
        }

        void negate_a_bar(int body, int column) const
        {
            if (a_bar_output == nullptr) {
                return;
            }
            const int vi = model.v_index()[body] + column;
            store_pack_coordinate<T, Width>(
                -load_pack_coordinate<T, Width>(a_bar_output, vi), a_bar_output, vi);
        }

        // Seeds a mimic body's own force_cotangent from its source's tau_bar (the
        // reverse of accumulate_mimic_torque's tau_output[source] += multiplier *
        // S_m . f_m): run once, before the main reverse pass, so the mimic body's own
        // seed is present when the main pass reaches it.
        void expand_mimic_force_cotangent(int index)
        {
            const auto& mimic = model.mimic_joints()[index];
            force_cotangent(mimic.body) += workspace.joint_subspace_data(mimic.body)[0]
                * (value_type(mimic.multiplier) * tau_bar(mimic.source_body, 0));
        }

        // --- Parameter regressor & differentiation hooks ---

        value_type body_mass(int body) const
        {
            return workspace.compact_inertia(body, packed_robot).mass;
        }

        Vec3<value_type> body_first_moment(int body) const
        {
            const auto& I = workspace.compact_inertia(body, packed_robot);
            return I.center * I.mass;
        }

        transform_type body_xtree(int body) const
        {
            return workspace.xtree_transform(body, packed_robot);
        }

        int active_lanes() const
        {
            const int base = packed_robot * Width;
            const int batch = workspace.batch_size();
            return base + Width <= batch ? Width : batch - base;
        }

        value_type load_param_entry(const T* source, int entry, int stride) const
        {
            return load_robot_major_group<T, Width>(source, entry, stride, workspace.batch_size(),
                packed_robot * Width, tangent_group_count, tangent_group_index);
        }

        void add_param_entry(T* dst, int entry, int stride, value_type value) const
        {
            const int base = packed_robot * Width;
            const int lanes = active_lanes();
            for (int lane = 0; lane < lanes; ++lane) {
                dst[static_cast<std::size_t>(base + lane) * stride + entry] += value.lane(lane);
            }
        }

        void negate_param_array(T* dst, int stride) const
        {
            if (dst == nullptr) {
                return;
            }
            const int base = packed_robot * Width;
            const int lanes = active_lanes();
            for (int lane = 0; lane < lanes; ++lane) {
                T* row = dst + static_cast<std::size_t>(base + lane) * stride;
                for (int i = 0; i < stride; ++i) {
                    row[i] = -row[i];
                }
            }
        }

        void poison_param_array(T* dst, int stride) const
        {
            if (dst == nullptr) {
                return;
            }
            const int base = packed_robot * Width;
            const int lanes = active_lanes();
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (int lane = 0; lane < lanes; ++lane) {
                if (aba_failed[lane]) {
                    T* row = dst + static_cast<std::size_t>(base + lane) * stride;
                    for (int i = 0; i < stride; ++i) {
                        row[i] = nan;
                    }
                }
            }
        }

        void poison_parameter_cotangents() const
        {
            if (param_cotangents == nullptr || !any_mask(aba_failed)) {
                return;
            }
            const int nb = model.num_bodies();
            const int nv = model.nv();
            poison_param_array(param_cotangents->mass, nb);
            poison_param_array(param_cotangents->com, nb * 3);
            poison_param_array(param_cotangents->inertia_com, nb * 6);
            poison_param_array(param_cotangents->inertial_params, nb * 10);
            poison_param_array(param_cotangents->placements, nb * 6);
            poison_param_array(param_cotangents->translations, nb * 3);
            poison_param_array(param_cotangents->gravity, 3);
            poison_param_array(param_cotangents->armature, nv);
            poison_param_array(param_cotangents->damping, nv);
            poison_param_array(param_cotangents->friction, nv);
        }

        void set_parameter_gravity_and_passive(bool gravity_active, bool passive_active)
        {
            parameter_gravity_active = gravity_active;
            parameter_passive_active = passive_active;
        }

        bool has_parameter_tangents() const
        {
            return param_tangents != nullptr && !param_tangents->empty();
        }

        bool has_placement_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_placement();
        }

        bool has_gravity_tangent() const
        {
            return parameter_gravity_active && param_tangents != nullptr
                && param_tangents->gravity != nullptr;
        }

        bool has_inertia_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_inertia();
        }

        bool has_parameter_joint_dynamics_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_joint_dynamics();
        }

        motion_type placement_motion_tangent(int body) const
        {
            const int nb = model.num_bodies();
            const bool has_eta = param_tangents->placements != nullptr;
            const bool has_p0 = param_tangents->translations != nullptr;
            motion_type delta_eta { };
            if (has_eta) {
                const int off = body * 6;
                const int stride = nb * 6;
                delta_eta = { { load_param_entry(param_tangents->placements, off + 0, stride),
                                  load_param_entry(param_tangents->placements, off + 1, stride),
                                  load_param_entry(param_tangents->placements, off + 2, stride) },
                    { load_param_entry(param_tangents->placements, off + 3, stride),
                        load_param_entry(param_tangents->placements, off + 4, stride),
                        load_param_entry(param_tangents->placements, off + 5, stride) } };
            }
            Vec3<value_type> delta_p0 { };
            if (has_p0) {
                const int off = body * 3;
                const int stride = nb * 3;
                delta_p0 = { load_param_entry(param_tangents->translations, off + 0, stride),
                    load_param_entry(param_tangents->translations, off + 1, stride),
                    load_param_entry(param_tangents->translations, off + 2, stride) };
            }
            return placement_twist_to_body(
                workspace.Xup_data()[workspace.body_index(body, scratch())],
                workspace.xtree_transform(body, packed_robot), delta_eta, delta_p0, has_eta,
                has_p0);
        }

        motion_type root_acceleration_tangent_value() const
        {
            return { Vec3<value_type> { },
                { -load_param_entry(param_tangents->gravity, 0, 3),
                    -load_param_entry(param_tangents->gravity, 1, 3),
                    -load_param_entry(param_tangents->gravity, 2, 3) } };
        }

        SpatialForce<value_type> inertia_tangent_force(
            int body, const motion_type& velocity, const motion_type& acceleration) const
        {
            const int nb = model.num_bodies();
            value_type d_pi[10];
            if (param_tangents->inertial_params != nullptr) {
                const int off = body * 10;
                const int stride = nb * 10;
                for (int k = 0; k < 10; ++k) {
                    d_pi[k] = load_param_entry(param_tangents->inertial_params, off + k, stride);
                }
            } else {
                const auto& I = workspace.compact_inertia(body, packed_robot);
                const value_type dm = param_tangents->mass != nullptr
                    ? load_param_entry(param_tangents->mass, body, nb)
                    : value_type(T(0));
                Vec3<value_type> dc { };
                if (param_tangents->com != nullptr) {
                    const int off = body * 3;
                    const int stride = nb * 3;
                    dc = { load_param_entry(param_tangents->com, off + 0, stride),
                        load_param_entry(param_tangents->com, off + 1, stride),
                        load_param_entry(param_tangents->com, off + 2, stride) };
                }
                value_type dI[6] { };
                if (param_tangents->inertia_com != nullptr) {
                    const int off = body * 6;
                    const int stride = nb * 6;
                    for (int k = 0; k < 6; ++k) {
                        dI[k] = load_param_entry(param_tangents->inertia_com, off + k, stride);
                    }
                }
                physical_to_standard_tangent(I.mass, I.center, dm, dc, dI, d_pi);
            }
            return body_regressor_mul(velocity, acceleration, d_pi);
        }

        void add_parameter_joint_dynamics_tangents()
        {
            const int nv = model.nv();
            const bool do_armature = param_tangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_tangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active && param_tangents->friction != nullptr
                && v_input != nullptr && workspace.has_friction_velocity();
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            for (int k = 0; k < nv; ++k) {
                value_type delta(T(0));
                if (do_armature) {
                    delta += load_param_entry(param_tangents->armature, k, nv)
                        * load_pack_coordinate<T, Width>(a_input, k);
                }
                if (do_damping) {
                    delta += load_param_entry(param_tangents->damping, k, nv)
                        * load_pack_coordinate<T, Width>(v_input, k);
                }
                if (do_friction) {
                    const value_type vel = load_pack_coordinate<T, Width>(v_input, k);
                    const value_type scale = workspace.friction_velocity(k, packed_robot);
                    delta += load_param_entry(param_tangents->friction, k, nv) * vel
                        / math::sqrt(vel * vel + scale * scale);
                }
                store_pack_coordinate<T, Width>(
                    load_pack_coordinate<T, Width>(dtau_output, k) + delta, dtau_output, k);
            }
        }

        bool has_parameter_cotangents() const
        {
            return param_cotangents != nullptr && !param_cotangents->empty();
        }

        bool has_placement_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_placement();
        }

        bool has_inertia_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_inertia();
        }

        bool has_gravity_cotangent() const
        {
            return parameter_gravity_active && param_cotangents != nullptr
                && param_cotangents->gravity != nullptr;
        }

        bool has_parameter_joint_dynamics_cotangents() const
        {
            return param_cotangents != nullptr && param_cotangents->has_joint_dynamics();
        }

        void accumulate_inertia_cotangent(int body, const motion_type& velocity,
            const motion_type& acceleration, const motion_type& force_bar)
        {
            const int nb = model.num_bodies();
            value_type pi_bar[10];
            body_regressor_transpose_mul(velocity, acceleration, force_bar, pi_bar);
            if (param_cotangents->inertial_params != nullptr) {
                const int off = body * 10;
                const int stride = nb * 10;
                for (int k = 0; k < 10; ++k) {
                    add_param_entry(param_cotangents->inertial_params, off + k, stride, pi_bar[k]);
                }
            }
            if (param_cotangents->has_physical_inertia()) {
                const auto& I = workspace.compact_inertia(body, packed_robot);
                value_type m_bar { };
                Vec3<value_type> c_bar { };
                value_type ic_bar[6] { };
                standard_to_physical_cotangent(I.mass, I.center, pi_bar, m_bar, c_bar, ic_bar);
                if (param_cotangents->mass != nullptr) {
                    add_param_entry(param_cotangents->mass, body, nb, m_bar);
                }
                if (param_cotangents->com != nullptr) {
                    const int off = body * 3;
                    const int stride = nb * 3;
                    add_param_entry(param_cotangents->com, off + 0, stride, c_bar.x);
                    add_param_entry(param_cotangents->com, off + 1, stride, c_bar.y);
                    add_param_entry(param_cotangents->com, off + 2, stride, c_bar.z);
                }
                if (param_cotangents->inertia_com != nullptr) {
                    const int off = body * 6;
                    const int stride = nb * 6;
                    for (int k = 0; k < 6; ++k) {
                        add_param_entry(param_cotangents->inertia_com, off + k, stride, ic_bar[k]);
                    }
                }
            }
        }

        void accumulate_placement_cotangent(int body, const SpatialForce<value_type>& xi_bar)
        {
            const int nb = model.num_bodies();
            SpatialForce<value_type> eta_bar { };
            Vec3<value_type> p0_bar { };
            const bool want_eta = param_cotangents->placements != nullptr;
            const bool want_p0 = param_cotangents->translations != nullptr;
            body_wrench_to_placement_cotangent(
                workspace.Xup_data()[workspace.body_index(body, scratch())],
                workspace.xtree_transform(body, packed_robot), xi_bar,
                want_eta ? &eta_bar : nullptr, want_p0 ? &p0_bar : nullptr);
            if (want_eta) {
                const int off = body * 6;
                const int stride = nb * 6;
                add_param_entry(param_cotangents->placements, off + 0, stride, eta_bar.torque.x);
                add_param_entry(param_cotangents->placements, off + 1, stride, eta_bar.torque.y);
                add_param_entry(param_cotangents->placements, off + 2, stride, eta_bar.torque.z);
                add_param_entry(param_cotangents->placements, off + 3, stride, eta_bar.force.x);
                add_param_entry(param_cotangents->placements, off + 4, stride, eta_bar.force.y);
                add_param_entry(param_cotangents->placements, off + 5, stride, eta_bar.force.z);
            }
            if (want_p0) {
                const int off = body * 3;
                const int stride = nb * 3;
                add_param_entry(param_cotangents->translations, off + 0, stride, p0_bar.x);
                add_param_entry(param_cotangents->translations, off + 1, stride, p0_bar.y);
                add_param_entry(param_cotangents->translations, off + 2, stride, p0_bar.z);
            }
        }

        void accumulate_gravity_cotangent(int body, const SpatialForce<value_type>& accel_bar)
        {
            const SpatialForce<value_type> parent_bar
                = workspace.Xup_data()[workspace.body_index(body, scratch())].apply_force_to_parent(
                    accel_bar);
            add_param_entry(param_cotangents->gravity, 0, 3, -parent_bar.force.x);
            add_param_entry(param_cotangents->gravity, 1, 3, -parent_bar.force.y);
            add_param_entry(param_cotangents->gravity, 2, 3, -parent_bar.force.z);
        }

        void accumulate_parameter_joint_dynamics_cotangents()
        {
            const int nv = model.nv();
            const bool do_armature = param_cotangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_cotangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active
                && param_cotangents->friction != nullptr && v_input != nullptr
                && workspace.has_friction_velocity();
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            for (int k = 0; k < nv; ++k) {
                const value_type tb = load_pack_coordinate<T, Width>(tau_bar_input, k);
                if (do_armature) {
                    add_param_entry(param_cotangents->armature, k, nv,
                        load_pack_coordinate<T, Width>(a_input, k) * tb);
                }
                if (do_damping) {
                    add_param_entry(param_cotangents->damping, k, nv,
                        load_pack_coordinate<T, Width>(v_input, k) * tb);
                }
                if (do_friction) {
                    const value_type vel = load_pack_coordinate<T, Width>(v_input, k);
                    const value_type scale = workspace.friction_velocity(k, packed_robot);
                    add_param_entry(param_cotangents->friction, k, nv,
                        (vel / math::sqrt(vel * vel + scale * scale)) * tb);
                }
            }
        }

        void negate_all_parameter_cotangents()
        {
            const int nb = model.num_bodies();
            const int nv = model.nv();
            negate_param_array(param_cotangents->mass, nb);
            negate_param_array(param_cotangents->com, nb * 3);
            negate_param_array(param_cotangents->inertia_com, nb * 6);
            negate_param_array(param_cotangents->inertial_params, nb * 10);
            negate_param_array(param_cotangents->placements, nb * 6);
            negate_param_array(param_cotangents->translations, nb * 3);
            negate_param_array(param_cotangents->gravity, 3);
            negate_param_array(param_cotangents->armature, nv);
            negate_param_array(param_cotangents->damping, nv);
            negate_param_array(param_cotangents->friction, nv);
        }
    };

    template <class T, int Width>
    void validate_simd_parameter_tangents(const Model<T>& model,
        const Workspace<T, Width>& workspace, const ParameterTangents<T>& tangents,
        bool require_friction_scale = true)
    {
        if (tangents.inertial_params != nullptr && tangents.has_physical_inertia()) {
            throw std::invalid_argument(
                "ParameterTangents: inertial_params cannot be combined with physical inertia "
                "pointers (mass, com, inertia_com)");
        }
        if (require_friction_scale && tangents.friction != nullptr && model.nv() > 0
            && !workspace.has_friction_velocity()) {
            throw std::invalid_argument(
                "ParameterTangents: friction tangent requires friction_velocity > 0 on the model "
                "or workspace");
        }
    }

    template <class T, int Width>
    void validate_simd_parameter_cotangents(const Model<T>& model,
        const Workspace<T, Width>& workspace, const ParameterCotangents<T>& cotangents,
        bool require_friction_scale = true)
    {
        if (require_friction_scale && cotangents.friction != nullptr && model.nv() > 0
            && !workspace.has_friction_velocity()) {
            throw std::invalid_argument(
                "ParameterCotangents: friction cotangent requires friction_velocity > 0 on the "
                "model or workspace");
        }
    }

    template <class T>
    void zero_simd_parameter_cotangents_lanes(
        ParameterCotangents<T>& cotangents, int base, int lanes, int nb, int nv)
    {
        const auto zero_slice = [&](T* ptr, int stride) {
            if (ptr != nullptr) {
                std::fill(ptr + static_cast<std::size_t>(base) * stride,
                    ptr + static_cast<std::size_t>(base + lanes) * stride, T(0));
            }
        };
        zero_slice(cotangents.mass, nb);
        zero_slice(cotangents.com, nb * 3);
        zero_slice(cotangents.inertia_com, nb * 6);
        zero_slice(cotangents.inertial_params, nb * 10);
        zero_slice(cotangents.placements, nb * 6);
        zero_slice(cotangents.translations, nb * 3);
        zero_slice(cotangents.gravity, 3);
        zero_slice(cotangents.armature, nv);
        zero_slice(cotangents.damping, nv);
        zero_slice(cotangents.friction, nv);
    }

    template <class T>
    void zero_simd_parameter_cotangents(
        ParameterCotangents<T>& cotangents, int batch_size, int nb, int nv)
    {
        zero_simd_parameter_cotangents_lanes(cotangents, 0, batch_size, nb, nv);
    }

    template <class T, int Width, bool HasMimic = false>
    using DynamicsPassContext = DynamicsContext<T, Width, HasMimic, true>;

    template <class T, int Width, bool HasMimic = false>
    using TiledDynamicsPassContext = DynamicsContext<T, Width, HasMimic, true, true>;

} // namespace articulus::simd::detail
