#pragma once

// clang-format off
/**
 * @file batch.hpp
 * @brief CUDA-resident model, state, workspace, and launch configuration.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_support.hpp>
#include <articulus/algorithm/detail/subtree_columns.hpp>
#include <articulus/batch/batch.hpp>
#include <articulus/spatial/reference.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace articulus::cuda
{

    // clang-format off
    /**
     * @brief How CRBA and the inverse mass matrix write their per-robot `nv x nv` outputs.
     *
     * `staged`: coordinate-major into the batch's staging array, then transposed into the
     * robot-major output (coalesced on both sides, one extra pass over the matrices). `direct`:
     * straight into the output (one thread per robot, uncoalesced). `automatic` stages from a warp
     * of robots on; the crossover depends on the GPU and the robot, so either can be forced.
     */
    // clang-format on
    enum class MatrixStaging
    {
        automatic,
        staged,
        direct,
    };

    // clang-format off
    /**
     * @brief CUDA block-size policy for batched articulated kernels.
     *
     * Use `automatic_config()` or zero for occupancy-based selection, or set a
     * positive device-supported block size explicitly.
     */
    // clang-format on
    struct LaunchConfig
    {
        // A value of zero requests CUDA occupancy-based selection.
        static constexpr int automatic = 0;

        // Two warps are a compact default for the register-heavy articulated
        // kernels. Occupancy-based selection remains available explicitly via
        // automatic_config(), and callers can still select another block size.
        static constexpr int default_threads_per_block = 64;
        int threads_per_block { default_threads_per_block };
        // Small batches: ABA and its JVP/VJP keep each robot's per-body scratch in shared memory,
        // one robot per thread, while the whole batch fits on the device at once (threads_per_block
        // does not apply to those launches). False always uses the workspace kernels.
        bool block_scratch { true };
        // CRBA's and the inverse mass matrix's output path (see MatrixStaging).
        MatrixStaging matrix_staging { MatrixStaging::automatic };

        static constexpr LaunchConfig automatic_config() { return { automatic }; }
    };

    // clang-format off
    /**
     * @brief The arrays of a `Batch` that can be bound to caller-owned device memory (`Batch::bind`).
     *
     * Each is robot-major: `(batch, nq)` for `q`, `(batch, nv * nv)` (row-major per robot) for the
     * matrices, `(batch, nv)` for the others. The inputs are the state (`q`, `v`, `a`, `tau`), the
     * JVP tangents (`dq`, `dv`, `da`, `dtau`) and the VJP cotangents (`tau_bar`, `a_bar`); `a` and
     * `tau` are also the outputs of `aba` and `rnea`. The Jacobians are `(batch, 6 * nv)` and
     * `(batch, 3 * nv)`, columns contiguous; the center of mass and its derivatives `(batch, 3)`.
     * `y_bar` is the cotangent of `mass_matvec_vjp` and `inverse_mass_matvec_vjp`, an input.
     * `external_forces` and `external_force_tangents` are `(batch, 6 * num_bodies)`, in the layout
     * of `upload_external_forces()`; binding one makes it present, as an upload does. The contact
     * arrays are `(batch, force_dimension)` of the attached set (`upload_contacts`, which, like
     * `clear_contacts`, unbinds them): the forces and their JVP tangent (inputs) and the VJPs'
     * @f$\bar\lambda@f$ (an output).
     */
    // clang-format on
    enum class BatchArray
    {
        q,
        v,
        a,
        tau,
        dq,
        dv,
        da,
        dtau,
        tau_bar,
        a_bar,
        mass_matrix,
        inverse_mass_matrix,
        dtau_dq,
        dtau_dv,
        ddq_dq,
        ddq_dv,
        rnea_jvp_dtau,
        aba_jvp_da,
        rnea_vjp_q_bar,
        rnea_vjp_v_bar,
        rnea_vjp_a_bar,
        aba_vjp_tau_bar,
        aba_vjp_q_bar,
        aba_vjp_v_bar,
        jacobian,
        jacobian_time_derivative,
        center_of_mass,
        center_of_mass_velocity,
        center_of_mass_acceleration,
        center_of_mass_jacobian_time_derivative,
        mass_matvec_Mx,
        inverse_mass_matvec_z,
        mass_matvec_vjp_q_bar,
        mass_matvec_vjp_x_bar,
        inverse_mass_matvec_vjp_q_bar,
        inverse_mass_matvec_vjp_x_bar,
        y_bar,
        external_forces,
        external_force_tangents,
        contact_forces,
        contact_force_tangents,
        contact_force_bar,
    };

    template <class T> class DeviceModel;
    template <class T> class Batch;

    namespace detail
    {
        template <class T> struct DynamicsProductAccess;
        template <class T> struct DenseDerivativeAccess;
        template <class T> struct ContactAccess;
        template <class T> struct ConstraintAccess;
        template <class T> struct StepAccess;
        template <class T> struct ConfigurationAccess;
        template <class T> struct RneaStateAccess;
        template <class T> struct TangentGroupAccess;
        template <class T>
        void aba_keep_factors(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);
        template <class T>
        void aba_vjp_from_factors(const DeviceModel<T>&, Batch<T>&, const T*, cudaStream_t);
        template <class T>
        void inverse_mass_matvec_keep_factors(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);
        template <class T>
        void inverse_mass_matvec_vjp_from_factors(
            const DeviceModel<T>&, Batch<T>&, const T*, cudaStream_t);
        template <class T> void rnea_keep_state(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);
        template <class T>
        void rnea_vjp_from_state(const DeviceModel<T>&, Batch<T>&, const T*, cudaStream_t);
    } // namespace detail

    template <class T> void forward_kinematics(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void update_frames(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void forward_frame_kinematics(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void body_jacobian(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);

    template <class T>
    void frame_jacobian(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);

    template <class T> void compute_jacobians(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void rnea(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void forward_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void update_frame_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void frame_velocity(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);

    template <class T>
    void forward_frame_velocities(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void forward_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void update_frame_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void frame_acceleration(const DeviceModel<T>&, Batch<T>&, int, ReferenceFrame, cudaStream_t);

    template <class T>
    void forward_frame_accelerations(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void aba(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void rnea_derivatives(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void rnea_derivatives(const DeviceModel<T>&, Batch<T>&, bool, cudaStream_t);
    /** @cond */
    // Internal: dtau/dq alone at v = 0 and without gravity, into the batch's dtau/dq; the
    // batch's v must be zero and its dtau/dv is left untouched (src/cuda/derivatives.cu).
    template <class T>
    void rnea_derivatives_at_rest(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    /** @endcond */
    template <class T> void inverse_mass_matrix(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void aba_derivatives(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void crba(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    /** @cond */
    // Internal: crba, skipped on the device when *only_if is zero (a flag a kernel set), so the
    // host never waits to decide; the mass matrix is not marked computed (src/cuda/crba.cu).
    template <class T>
    void crba_if(const DeviceModel<T>&, Batch<T>&, const int* only_if, cudaStream_t);
    /** @endcond */

    template <class T> void rnea_jvp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void mass_matvec(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void aba_jvp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void inverse_mass_matvec(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T> void rnea_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void aba_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void mass_matvec_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T> void inverse_mass_matvec_vjp(const DeviceModel<T>&, Batch<T>&, cudaStream_t);

    template <class T>
    void integrate(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, cudaStream_t);

    template <class T>
    void interpolate(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, cudaStream_t);

    template <class T>
    void difference(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, cudaStream_t);

    template <class T>
    void distance(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, cudaStream_t);

    template <class T> void zero(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);

    template <class T> void neutral(const DeviceModel<T>&, Batch<T>&, T*, cudaStream_t);

    template <class T>
    void random_configuration(const DeviceModel<T>&, Batch<T>&, std::uint64_t, T*, T, cudaStream_t);

    template <class T>
    void is_configuration_valid(
        const DeviceModel<T>&, Batch<T>&, const T*, T, std::uint8_t*, cudaStream_t);

    namespace detail
    {

        inline void check(cudaError_t status, const char* operation)
        {
            if (status != cudaSuccess) {
                throw std::runtime_error(
                    std::string(operation) + ": " + cudaGetErrorString(status));
            }
        }

        // Device memory from cudaMalloc, freed with its owner, so a constructor or a reallocation
        // that throws leaks nothing and leaves nothing dangling. It converts to `get()`, the memory
        // the kernels use: the owned memory, or memory bound in its place (Batch::bind), which it
        // never frees.
        template <class T> class DeviceBuffer
        {
        public:
            DeviceBuffer() = default;
            explicit DeviceBuffer(T* owned) noexcept : owned_(owned), data_(owned) { }
            DeviceBuffer(DeviceBuffer&& other) noexcept :
                owned_(std::exchange(other.owned_, nullptr)),
                data_(std::exchange(other.data_, nullptr))
            { }

            DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
            {
                if (this != &other) {
                    reset();
                    owned_ = std::exchange(other.owned_, nullptr);
                    data_ = std::exchange(other.data_, nullptr);
                }
                return *this;
            }

            DeviceBuffer& operator=(std::nullptr_t) noexcept
            {
                reset();
                return *this;
            }

            DeviceBuffer(const DeviceBuffer&) = delete;
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;
            ~DeviceBuffer() { reset(); }

            T* get() const noexcept { return data_; }
            operator T*() const& noexcept { return data_; }
            // A temporary's memory is freed at the end of the expression: no pointer to it.
            operator T*() && = delete;

            // Frees the owned memory; the buffer is empty after it, bound or not.
            void reset() noexcept
            {
                if (owned_ != nullptr) {
                    cudaFree(owned_);
                }
                owned_ = nullptr;
                data_ = nullptr;
            }

            // The owned memory, handed over to the caller.
            T* release() noexcept
            {
                data_ = nullptr;
                return std::exchange(owned_, nullptr);
            }

            void bind(T* data) noexcept { data_ = data; }
            void unbind() noexcept { data_ = owned_; }

        private:
            T* owned_ { nullptr };
            T* data_ { nullptr };
        };

        // `count` values of device memory the caller frees with cudaFree.
        template <class T> T* allocate(std::size_t count)
        {
            if (count == 0) {
                return nullptr;
            }
            T* result = nullptr;
            check(cudaMalloc(reinterpret_cast<void**>(&result), count * sizeof(T)), "cudaMalloc");
            return result;
        }

        template <class T> DeviceBuffer<T> allocate_buffer(std::size_t count)
        {
            return DeviceBuffer<T>(allocate<T>(count));
        }

        template <class T> DeviceBuffer<T> allocate_zeroed_buffer(std::size_t count)
        {
            DeviceBuffer<T> result = allocate_buffer<T>(count);
            if (result != nullptr) {
                check(cudaMemset(result, 0, count * sizeof(T)), "cudaMemset");
            }
            return result;
        }

        // A parameter type that takes no part in deduction: a DeviceBuffer converts to it.
        template <class T> struct NotDeduced
        {
            using type = T;
        };

        template <class T>
        void copy_to_device(
            typename NotDeduced<T>::type* destination, const T* source, std::size_t count)
        {
            if (count == 0) {
                return;
            }
            check(cudaMemcpy(destination, source, count * sizeof(T), cudaMemcpyHostToDevice),
                "cudaMemcpy H2D");
        }

        // dst[robots[i] * words + word] = src[i * words + word] for `count` robots of `words`
        // numbers each, asynchronous on the default stream. `robots` must not repeat.
        template <class T>
        void scatter_robot_words(T* dst, const T* src, const int* robots, int count, int words);

        extern template void scatter_robot_words<float>(float*, const float*, const int*, int, int);
        extern template void scatter_robot_words<double>(
            double*, const double*, const int*, int, int);

        // dst[robot * words + word] = src[i * words + word] for robot = robots[i] (i when
        // `robots` is null), enqueued on `stream`; robots outside [0, batch_size) are skipped.
        template <class T>
        void scatter_robot_rows(T* dst, const T* src, const int* robots, int count, int words,
            int batch_size, cudaStream_t stream);

        // The device-side inertia upload: compact inertias (10 numbers per body) and ABA floors
        // per body and robot, from batch-first mass, com and inertia_com rows (src/cuda/batch.cu).
        template <class T>
        void upload_inertia_rows(T* inertias, T* tolerances, const T* mass, const T* com,
            const T* inertia_com, const int* robots, int count, int batch_size, int bodies,
            const T* geometry, cudaStream_t stream);

        extern template void scatter_robot_rows<float>(
            float*, const float*, const int*, int, int, int, cudaStream_t);
        extern template void scatter_robot_rows<double>(
            double*, const double*, const int*, int, int, int, cudaStream_t);
        extern template void upload_inertia_rows<float>(float*, float*, const float*, const float*,
            const float*, const int*, int, int, int, const float*, cudaStream_t);
        extern template void upload_inertia_rows<double>(double*, double*, const double*,
            const double*, const double*, const int*, int, int, int, const double*, cudaStream_t);

        // Checked once, when a Batch is constructed, and always on: a negative
        // or oversized block size would produce an invalid grid and a failed
        // launch on every later call.
        inline LaunchConfig validate_launch_config(LaunchConfig config)
        {
            if (config.threads_per_block == LaunchConfig::automatic) {
                return config;
            }
            if (config.threads_per_block < 1) {
                throw std::invalid_argument(
                    "CUDA threads_per_block must be positive or LaunchConfig::automatic");
            }

            int device = 0;
            check(cudaGetDevice(&device), "cudaGetDevice");
            int max_threads_per_block = 0;
            check(cudaDeviceGetAttribute(
                      &max_threads_per_block, cudaDevAttrMaxThreadsPerBlock, device),
                "cudaDeviceGetAttribute max threads per block");
            if (config.threads_per_block > max_threads_per_block) {
                throw std::invalid_argument("CUDA threads_per_block exceeds the device limit");
            }
            return config;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Device-owned copy of static model topology and numerical metadata.
     *
     * Constructing a device model performs the host-to-device copy. Keep the
     * owning host `Model` alive while using its views and construct one device
     * model per scalar type/model needed by CUDA batches.
     */
    // clang-format on
    namespace detail
    {

        template <class T>
        std::vector<CompactInertia<T>> compact_inertias(
            const SpatialInertia<T>* inertias, std::size_t count)
        {
            std::vector<CompactInertia<T>> compact(count);
            for (std::size_t i = 0; i < count; ++i) {
                compact[i] = CompactInertia<T>::from(inertias[i]);
            }
            return compact;
        }

    } // namespace detail

    template <class T> class DeviceModel
    {
    public:
        explicit DeviceModel(const Model<T>& model) :
            host_model_(model),
            njoints_(model.num_bodies()),
            nframes_(model.num_frames()),
            host_frames_(model.frames())
        {
            const ModelView<T> host = model.view();
            d_parent_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_joint_models_ = detail::allocate_buffer<JointModelView<T>>(njoints_);
            d_Xtree_ = detail::allocate_buffer<SpatialTransform<T>>(njoints_);
            d_inertia_ = detail::allocate_buffer<SpatialInertia<T>>(njoints_);
            d_compact_inertia_ = detail::allocate_buffer<CompactInertia<T>>(njoints_);
            d_q_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_v_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_joint_nq_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_joint_nv_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_joint_subspaces_
                = detail::allocate_buffer<SpatialMotion<T>>(static_cast<std::size_t>(njoints_) * 6);
            d_inertia_matrix_ = detail::allocate_buffer<SpatialMatrix6<T>>(njoints_);
            d_joint_inertia_tolerance_ = detail::allocate_buffer<T>(njoints_);
            d_parent_v_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_parent_dimension_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_coordinate_parent_ = detail::allocate_buffer<std::int32_t>(host.nv);
            d_joint_subspace_kind_
                = detail::allocate_buffer<SubspaceKind>(static_cast<std::size_t>(njoints_) * 6);
            d_joint_info_ = detail::allocate_buffer<JointInfoView<T>>(njoints_);
            const articulus::detail::SubtreeColumns subtree
                = articulus::detail::build_subtree_columns(model);
            subtree_total_ = subtree.offset.back();
            const std::size_t ancestor_total
                = static_cast<std::size_t>(host.ancestor_column_offset[njoints_]);
            d_ancestor_column_offset_ = detail::allocate_buffer<std::int32_t>(njoints_ + 1);
            d_ancestor_columns_ = detail::allocate_buffer<std::int32_t>(ancestor_total);
            d_subtree_column_offset_ = detail::allocate_buffer<std::int32_t>(njoints_ + 1);
            d_subtree_columns_ = detail::allocate_buffer<std::int32_t>(subtree.columns.size());
            d_subtree_child_offset_ = detail::allocate_buffer<std::int32_t>(njoints_);
            d_minv_carry_slot_ = detail::allocate_buffer<std::int32_t>(njoints_);
            minv_carry_slots_ = subtree.carry_slots;
            detail::copy_to_device(d_ancestor_column_offset_, host.ancestor_column_offset,
                static_cast<std::size_t>(njoints_) + 1);
            detail::copy_to_device(d_ancestor_columns_, host.ancestor_columns, ancestor_total);
            detail::copy_to_device(d_subtree_column_offset_, subtree.offset.data(),
                static_cast<std::size_t>(njoints_) + 1);
            detail::copy_to_device(
                d_subtree_columns_, subtree.columns.data(), subtree.columns.size());
            detail::copy_to_device(d_subtree_child_offset_, subtree.child_offset.data(),
                static_cast<std::size_t>(njoints_));
            detail::copy_to_device(
                d_minv_carry_slot_, subtree.carry_slot.data(), static_cast<std::size_t>(njoints_));
            d_lower_q_limits_ = detail::allocate_buffer<T>(host.nq);
            d_upper_q_limits_ = detail::allocate_buffer<T>(host.nq);
            d_velocity_limits_ = detail::allocate_buffer<T>(host.nv);
            d_effort_limits_ = detail::allocate_buffer<T>(host.nv);
            d_frames_ = detail::allocate_buffer<FrameModelView<T>>(nframes_);
            detail::copy_to_device(d_parent_, host.parent, njoints_);
            detail::copy_to_device(d_joint_models_, host.joint_models, njoints_);
            detail::copy_to_device(d_Xtree_, host.Xtree, njoints_);
            detail::copy_to_device(d_inertia_, host.inertia, njoints_);
            const std::vector<CompactInertia<T>> compact_inertia
                = detail::compact_inertias(host.inertia, static_cast<std::size_t>(njoints_));
            detail::copy_to_device(
                d_compact_inertia_, compact_inertia.data(), compact_inertia.size());
            detail::copy_to_device(d_q_index_, host.q_index, njoints_);
            detail::copy_to_device(d_v_index_, host.v_index, njoints_);
            detail::copy_to_device(d_joint_nq_, host.joint_nq, njoints_);
            detail::copy_to_device(d_joint_nv_, host.joint_nv, njoints_);
            detail::copy_to_device(
                d_joint_subspaces_, host.joint_subspaces, static_cast<std::size_t>(njoints_) * 6);
            detail::copy_to_device(d_inertia_matrix_, host.inertia_matrix, njoints_);
            detail::copy_to_device(
                d_joint_inertia_tolerance_, host.joint_inertia_tolerance, njoints_);
            detail::copy_to_device(d_parent_v_index_, host.parent_v_index, njoints_);
            detail::copy_to_device(d_parent_dimension_, host.parent_dimension, njoints_);
            detail::copy_to_device(d_coordinate_parent_, host.coordinate_parent, host.nv);
            detail::copy_to_device(d_joint_subspace_kind_, host.joint_subspace_kind,
                static_cast<std::size_t>(njoints_) * 6);
            detail::copy_to_device(d_joint_info_, host.joint_info, njoints_);
            detail::copy_to_device(d_lower_q_limits_, host.lower_q_limits, host.nq);
            detail::copy_to_device(d_upper_q_limits_, host.upper_q_limits, host.nq);
            detail::copy_to_device(d_velocity_limits_, host.velocity_limits, host.nv);
            detail::copy_to_device(d_effort_limits_, host.effort_limits, host.nv);
            detail::copy_to_device(d_frames_, host.frames, nframes_);
            view_ = { host.njoints, host.nq, host.nv, d_parent_, d_joint_models_, d_Xtree_,
                d_inertia_, d_q_index_, d_v_index_, d_joint_info_, d_lower_q_limits_,
                d_upper_q_limits_, d_velocity_limits_, d_effort_limits_, host.nframes, d_frames_,
                host.gravity, d_joint_nq_, d_joint_nv_, d_joint_subspaces_, d_inertia_matrix_,
                d_joint_inertia_tolerance_, d_parent_v_index_, d_parent_dimension_,
                d_joint_subspace_kind_, d_ancestor_column_offset_, d_ancestor_columns_,
                d_subtree_column_offset_, d_subtree_columns_, d_subtree_child_offset_ };
            view_.compact_inertia = d_compact_inertia_;
            view_.coordinate_parent = d_coordinate_parent_;
            view_.minv_carry_slot = d_minv_carry_slot_;
            view_.minv_carry_slots = minv_carry_slots_;
            {
                std::vector<std::int32_t> d_factor_offset(static_cast<std::size_t>(njoints_), -1);
                int d_factor_size = 0;
                for (int body = 0; body < njoints_; ++body) {
                    const int dim = host.joint_nv[body];
                    if (dim > 1) {
                        d_factor_offset[static_cast<std::size_t>(body)] = d_factor_size;
                        d_factor_size += dim * 6;
                    }
                }
                view_.multi_dof_d_factor_size = d_factor_size;
                if (d_factor_size > 0) {
                    view_.multi_dof_d_factor_offset = upload_extra(d_factor_offset);
                }
            }
            if (!model.armature().empty()) {
                view_.armature = upload_extra(model.armature());
            }
            if (!model.damping().empty()) {
                view_.damping = upload_extra(model.damping());
            }
            if (!model.friction().empty()) {
                view_.friction = upload_extra(model.friction());
                view_.friction_velocity = upload_extra(model.friction_velocity());
            }
            if (model.num_mimic_joints() > 0) {
                upload_mimic(model, host, subtree);
            }
        }

        DeviceModel(const DeviceModel&) = delete;
        DeviceModel& operator=(const DeviceModel&) = delete;

        ModelView<T> view() const { return view_; }
        bool has_mimic() const { return view_.nmimic > 0; }
        const MimicLayout<T>& mimic_layout() const { return layout_; }
        // The same model with every mimic joint an ordinary joint (CRBA and the derivatives run
        // on it and are projected onto the independent coordinates); null without mimic joints.
        const DeviceModel* tree_model() const { return tree_.get(); }
        // Host copy of the model's layout sizes (Batch allocates the cluster scratch from them).
        int mimic_tree_nv() const { return tree_nv_; }
        // Total subtree-column count (last entry of the CSR offset array uploaded as
        // subtree_column_offset): computed host-side in the constructor, so Batch's lazy Minv
        // scratch allocation can read it directly instead of a device round trip.
        int subtree_column_total() const { return subtree_total_; }
        // Rows of the inverse mass matrix's root-to-leaf scratch (minv_carry_slots of the view).
        int minv_carry_slot_count() const { return minv_carry_slots_; }
        const std::vector<FrameModelView<T>>& host_frames() const { return host_frames_; }
        // A copy of the model on the host: per-robot inertia uploads derive their tolerances from
        // it.
        const Model<T>& host_model() const { return host_model_; }

    private:
        Model<T> host_model_;

        template <class Element> Element* upload_extra(const std::vector<Element>& host)
        {
            detail::DeviceBuffer<Element> buffer = detail::allocate_buffer<Element>(host.size());
            if (!host.empty()) {
                detail::copy_to_device(buffer.get(), host.data(), host.size());
            }
            Element* device = buffer.get();
            extra_allocations_.emplace_back(); // may throw: before the buffer is handed over
            extra_allocations_.back() = detail::DeviceBuffer<void>(buffer.release());
            return device;
        }

        // Mimic joints: cluster tables (see ModelView), per-robot scratch layout, the tree
        // layout's coordinate maps, and a device model of the tree layout.
        void upload_mimic(const Model<T>& model, const ModelView<T>& host,
            const articulus::detail::SubtreeColumns& subtree)
        {
            const std::size_t bodies = static_cast<std::size_t>(njoints_);
            const auto vector_of = [](const auto* data, std::size_t count) {
                return std::vector<std::remove_cv_t<std::remove_pointer_t<decltype(data)>>>(
                    data, data + count);
            };
            view_.nmimic = host.nmimic;
            view_.ncluster = host.ncluster;
            view_.max_alive = host.max_alive;
            const std::size_t slots = static_cast<std::size_t>(host.alive_offset[njoints_]);
            view_.mimic_source = upload_extra(vector_of(host.mimic_source, bodies));
            view_.mimic_multiplier = upload_extra(vector_of(host.mimic_multiplier, bodies));
            view_.mimic_offset = upload_extra(vector_of(host.mimic_offset, bodies));
            view_.mimic_bodies
                = upload_extra(vector_of(host.mimic_bodies, static_cast<std::size_t>(host.nmimic)));
            view_.cluster_leader = upload_extra(
                vector_of(host.cluster_leader, static_cast<std::size_t>(host.ncluster)));
            view_.cluster_lca = upload_extra(
                vector_of(host.cluster_lca, static_cast<std::size_t>(host.ncluster)));
            view_.body_cluster = upload_extra(vector_of(host.body_cluster, bodies));
            view_.body_cluster_coeff = upload_extra(vector_of(host.body_cluster_coeff, bodies));
            view_.alive_offset = upload_extra(vector_of(host.alive_offset, bodies + 1));
            view_.alive_vars = upload_extra(vector_of(host.alive_vars, slots));
            view_.alive_parent_slot = upload_extra(vector_of(host.alive_parent_slot, slots));

            // Per-robot scratch layout, as in the SIMD workspace's MimicStorage.
            std::vector<std::int32_t> sq_offset(bodies + 1, 0), e_offset(bodies + 1, 0),
                start(bodies, 0), first_coordinate(bodies + 1, 0);
            for (std::size_t body = 0; body < bodies; ++body) {
                const int k = host.alive_offset[body + 1] - host.alive_offset[body];
                const int columns = subtree.offset[body + 1] - subtree.offset[body];
                sq_offset[body + 1] = sq_offset[body] + k * k;
                e_offset[body + 1] = e_offset[body] + k * columns;
                first_coordinate[body + 1] = first_coordinate[body] + host.joint_nv[body];
            }
            for (std::size_t body = 0; body < bodies; ++body) {
                int first = first_coordinate[body];
                for (int t = host.alive_offset[body]; t < host.alive_offset[body + 1]; ++t) {
                    first = std::min(first,
                        first_coordinate[static_cast<std::size_t>(
                            host.cluster_lca[host.alive_vars[t]])]);
                }
                start[body] = first;
            }
            layout_.k = static_cast<int>(slots);
            layout_.k2 = sq_offset[bodies];
            const int ma = host.max_alive;
            layout_.tmp = 8 * ma * ma + 32 * ma + 64;
            layout_.e = e_offset[bodies];
            layout_.y = host.ncluster * host.nv;
            layout_.sq_offset = upload_extra(sq_offset);
            layout_.e_offset = upload_extra(e_offset);
            layout_.start = upload_extra(start);

            std::vector<std::int32_t> map;
            std::vector<T> weight;
            model.tree_coordinate_map(map, weight);
            layout_.tree_map = upload_extra(map);
            layout_.tree_weight = upload_extra(weight);
            view_.tree_nq = host.tree_nq;
            view_.tree_nv = host.tree_nv;
            view_.tree_q_index = upload_extra(vector_of(host.tree_q_index, bodies));
            view_.tree_v_index = upload_extra(vector_of(host.tree_v_index, bodies));
            tree_nv_ = host.tree_nv;
            tree_ = std::make_unique<DeviceModel>(model.independent_copy());
        }

        std::vector<detail::DeviceBuffer<void>> extra_allocations_;
        MimicLayout<T> layout_ { };
        std::unique_ptr<DeviceModel> tree_;
        int tree_nv_ { };
        int subtree_total_ { };
        int minv_carry_slots_ { };
        int njoints_ { };
        int nframes_ { };
        std::vector<FrameModelView<T>> host_frames_;
        detail::DeviceBuffer<std::int32_t> d_parent_;
        detail::DeviceBuffer<JointModelView<T>> d_joint_models_;
        detail::DeviceBuffer<SpatialTransform<T>> d_Xtree_;
        detail::DeviceBuffer<SpatialInertia<T>> d_inertia_;
        detail::DeviceBuffer<CompactInertia<T>> d_compact_inertia_;
        detail::DeviceBuffer<std::int32_t> d_q_index_;
        detail::DeviceBuffer<std::int32_t> d_v_index_;
        detail::DeviceBuffer<std::int32_t> d_joint_nq_;
        detail::DeviceBuffer<std::int32_t> d_joint_nv_;
        detail::DeviceBuffer<SpatialMotion<T>> d_joint_subspaces_;
        detail::DeviceBuffer<SpatialMatrix6<T>> d_inertia_matrix_;
        detail::DeviceBuffer<T> d_joint_inertia_tolerance_;
        detail::DeviceBuffer<std::int32_t> d_parent_v_index_;
        detail::DeviceBuffer<std::int32_t> d_parent_dimension_;
        detail::DeviceBuffer<std::int32_t> d_coordinate_parent_;
        detail::DeviceBuffer<SubspaceKind> d_joint_subspace_kind_;
        detail::DeviceBuffer<std::int32_t> d_ancestor_column_offset_;
        detail::DeviceBuffer<std::int32_t> d_ancestor_columns_;
        detail::DeviceBuffer<std::int32_t> d_subtree_column_offset_;
        detail::DeviceBuffer<std::int32_t> d_minv_carry_slot_;
        detail::DeviceBuffer<std::int32_t> d_subtree_columns_;
        detail::DeviceBuffer<std::int32_t> d_subtree_child_offset_;
        detail::DeviceBuffer<JointInfoView<T>> d_joint_info_;
        detail::DeviceBuffer<T> d_lower_q_limits_;
        detail::DeviceBuffer<T> d_upper_q_limits_;
        detail::DeviceBuffer<T> d_velocity_limits_;
        detail::DeviceBuffer<T> d_effort_limits_;
        detail::DeviceBuffer<FrameModelView<T>> d_frames_;
        ModelView<T> view_ { };
    };

    // clang-format off
    /**
     * @brief CUDA-resident state and reusable scratch for independent robots.
     *
     * State arrays are robot-major (each robot's values contiguous), matching
     * `BatchState` and SIMD. Algorithm calls enqueue work on a supplied CUDA
     * stream; synchronize before reading host downloads or device results.
     */
    // clang-format on
    template <class T> class Batch
    {
    public:
        Batch(const DeviceModel<T>& model, int batch_size, LaunchConfig launch_config = { }) :
            model_(model.view()),
            model_owner_(&model),
            batch_size_(checked_batch_size(batch_size)),
            frame_descriptors_(model.host_frames()),
            launch_config_(detail::validate_launch_config(launch_config)),
            q_(detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nq) * batch_size_)),
            v_device_(
                detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            a_device_(
                detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            tau_(detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            Xup_(detail::allocate_buffer<SpatialTransform<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            v_(detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            a_(detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            c_(detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            f_(detail::allocate_buffer<SpatialForce<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            pose_(detail::allocate_buffer<SE3<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            frame_v_(detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.nframes) * batch_size_)),
            frame_a_(detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.nframes) * batch_size_)),
            articulated_inertia_(detail::allocate_buffer<SpatialMatrix6<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            articulated_U_(detail::allocate_buffer<SpatialForce<T>>(
                static_cast<std::size_t>(model_.njoints) * 6 * batch_size_)),
            articulated_bias_(detail::allocate_buffer<SpatialForce<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            articulated_D_factor_(detail::allocate_buffer<T>(
                static_cast<std::size_t>(model_.njoints) * 36 * batch_size_)),
            articulated_D_inverse_scalar_(
                detail::allocate_buffer<T>(static_cast<std::size_t>(model_.njoints) * batch_size_)),
            articulated_u_(detail::allocate_buffer<T>(
                static_cast<std::size_t>(model_.njoints) * 6 * batch_size_)),
            crba_composite_inertia_(detail::allocate_buffer<SpatialInertia<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_))
        { }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        int batch_size() const { return batch_size_; }
        int num_bodies() const { return model_.njoints; }
        int num_frames() const { return model_.nframes; }
        int nq() const { return model_.nq; }
        int nv() const { return model_.nv; }
        const LaunchConfig& launch_config() const { return launch_config_; }
        bool has_body_poses() const { return body_poses_valid_; }
        bool has_jacobians() const { return jacobians_valid_; }
        bool has_jacobian_rates() const { return jacobian_rates_valid_; }
        bool has_mass_matrix() const { return mass_matrix_valid_; }

        void invalidate_jacobians()
        {
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
            jacobian_valid_ = false;
            invalidate_center_of_mass_results(0);
        }

        // Discard every cached pose, motion and Jacobian so the next query
        // recomputes what it needs from q (for a target Jacobian, only the
        // support path). Mirrors Workspace::invalidate_body_state on the CPU.
        void invalidate_body_state()
        {
            invalidate_computed_state();
            invalidate_jacobians();
        }

        void validate_model(const DeviceModel<T>& model) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (model_owner_ != &model) {
                throw std::invalid_argument("CUDA batch belongs to a different device model");
            }
#else
            (void)model;
#endif
        }

        void set_launch_config(LaunchConfig launch_config)
        {
            launch_config_ = detail::validate_launch_config(launch_config);
            block_scratch_aba_robots_[0] = -1;
            block_scratch_aba_robots_[1] = -1;
            block_scratch_aba_jvp_robots_ = -1;
            block_scratch_aba_vjp_robots_ = -1;
            for (auto& robots : block_scratch_aba_factor_robots_) {
                robots[0] = -1;
                robots[1] = -1;
            }
            automatic_forward_kinematics_threads_ = 0;
            automatic_update_frames_threads_ = 0;
            automatic_jacobian_threads_ = 0;
            automatic_target_jacobian_threads_ = 0;
            automatic_joint_jacobian_rates_threads_ = 0;
            automatic_frame_velocity_threads_ = 0;
            automatic_frame_acceleration_threads_ = 0;
            automatic_body_jacobian_jvp_threads_ = 0;
            automatic_body_jacobian_vjp_threads_ = 0;
            automatic_center_of_mass_threads_ = 0;
            automatic_center_of_mass_jacobian_threads_ = 0;
            automatic_center_of_mass_vjp_threads_ = 0;
            automatic_center_of_mass_jacobian_jvp_threads_ = 0;
            automatic_center_of_mass_jacobian_vjp_threads_ = 0;
            automatic_nonlinear_effects_threads_ = 0;
            automatic_nonlinear_effects_jvp_threads_ = 0;
            automatic_nonlinear_effects_vjp_threads_ = 0;
            std::fill(
                std::begin(automatic_contact_threads_), std::end(automatic_contact_threads_), 0);
            std::fill(std::begin(automatic_constraint_threads_),
                std::end(automatic_constraint_threads_), 0);
            std::fill(std::begin(automatic_dynamics_product_extra_threads_),
                std::end(automatic_dynamics_product_extra_threads_), 0);
            automatic_coriolis_matvec_threads_ = 0;
            automatic_coriolis_transpose_matvec_threads_ = 0;
            automatic_coriolis_matvec_jvp_threads_ = 0;
            automatic_coriolis_transpose_matvec_jvp_threads_ = 0;
            automatic_coriolis_matvec_vjp_threads_ = 0;
            automatic_centroidal_momentum_threads_ = 0;
            automatic_centroidal_momentum_jvp_threads_ = 0;
            automatic_centroidal_momentum_vjp_threads_ = 0;
            automatic_centroidal_momentum_keep_center_threads_ = 0;
            automatic_centroidal_momentum_vjp_from_center_threads_ = 0;
            automatic_centroidal_map_transpose_matvec_threads_ = 0;
            automatic_centroidal_map_transpose_matvec_jvp_threads_ = 0;
            automatic_centroidal_momentum_time_variation_threads_ = 0;
            automatic_centroidal_momentum_time_variation_jvp_threads_ = 0;
            automatic_centroidal_momentum_time_variation_vjp_threads_ = 0;
            automatic_centroidal_map_rate_transpose_matvec_threads_ = 0;
            automatic_centroidal_map_rate_matvec_jvp_threads_ = 0;
            automatic_centroidal_map_rate_matvec_vjp_threads_ = 0;
            automatic_centroidal_map_rate_transpose_matvec_jvp_threads_ = 0;
            automatic_coriolis_matrix_threads_ = 0;
            automatic_centroidal_map_threads_ = 0;
            automatic_centroidal_dynamics_derivatives_threads_ = 0;
            automatic_dense_jvp_threads_ = 0;
            automatic_dense_vjp_threads_ = 0;
            automatic_generalized_gravity_threads_ = 0;
            automatic_generalized_gravity_jvp_threads_ = 0;
            automatic_generalized_gravity_vjp_threads_ = 0;
            automatic_potential_energy_threads_ = 0;
            automatic_kinetic_energy_threads_ = 0;
            automatic_jacobian_time_derivative_threads_ = 0;
            automatic_velocity_derivatives_threads_ = 0;
            automatic_rnea_threads_ = 0;
            automatic_forward_velocities_threads_ = 0;
            automatic_update_frame_velocities_threads_ = 0;
            automatic_forward_accelerations_threads_ = 0;
            automatic_update_frame_accelerations_threads_ = 0;
            automatic_aba_threads_ = 0;
            automatic_aba_shared_threads_ = 0;
            automatic_crba_threads_ = 0;
            automatic_crba_staged_threads_ = 0;
            automatic_rnea_derivatives_threads_ = 0;
            automatic_rnea_derivatives_mass_threads_ = 0;
            automatic_rnea_derivatives_at_rest_threads_ = 0;
            automatic_inverse_mass_matrix_threads_ = 0;
            automatic_aba_derivatives_threads_ = 0;
            automatic_rnea_jvp_threads_ = 0;
            automatic_mass_matvec_threads_ = 0;
            automatic_aba_jvp_threads_ = 0;
            automatic_inverse_mass_matvec_threads_ = 0;
            automatic_rnea_vjp_threads_ = 0;
            automatic_frame_kinematics_threads_ = 0;
            automatic_body_states_threads_ = 0;
            automatic_frame_kinematics_jvp_threads_ = 0;
            automatic_frame_kinematics_vjp_threads_ = 0;
            automatic_frame_jacobian_jvp_threads_ = 0;
            automatic_frame_jacobian_vjp_threads_ = 0;
            automatic_aba_vjp_threads_ = 0;
            automatic_mass_matvec_vjp_threads_ = 0;
            automatic_inverse_mass_matvec_vjp_threads_ = 0;
            automatic_configuration_integrate_threads_ = 0;
            for (auto& row : automatic_aba_factor_threads_) {
                for (int& threads : row) {
                    threads = 0;
                }
            }
            for (int& threads : automatic_rnea_state_threads_) {
                threads = 0;
            }
            for (int& threads : automatic_inverse_mass_factor_threads_) {
                threads = 0;
            }
            for (int& threads : automatic_step_threads_) {
                threads = 0;
            }
            for (int& threads : automatic_configuration_derivative_threads_) {
                threads = 0;
            }
            automatic_configuration_interpolate_threads_ = 0;
            automatic_configuration_difference_threads_ = 0;
            automatic_configuration_distance_threads_ = 0;
            automatic_configuration_zero_threads_ = 0;
            automatic_configuration_neutral_threads_ = 0;
            automatic_configuration_random_threads_ = 0;
            automatic_configuration_valid_threads_ = 0;
        }

        // The batch of the model's tree layout (mimic joints as ordinary coordinates), created on
        // first use. CRBA and the derivatives run on it and are projected onto this batch.
        Batch& mimic_tree_batch()
        {
            if (tree_batch_ == nullptr) {
                tree_batch_ = std::make_unique<Batch>(
                    *model_owner_->tree_model(), batch_size_, launch_config_);
                share_parameters_with_tree_batch();
            }
            return *tree_batch_;
        }

        // Dedicated grow-only device buffers for multi-tangent JVP kept primal state, kept
        // factors, and optional global tangent-row fallback scratch (never colliding with
        // scratch_device()).
        T* tangent_state_scratch(std::size_t entries)
        {
            if (entries > tangent_state_capacity_) {
                tangent_state_scratch_.reset();
                tangent_state_capacity_ = 0;
                tangent_state_scratch_ = detail::allocate_buffer<T>(entries);
                tangent_state_capacity_ = entries;
            }
            return tangent_state_scratch_;
        }

        T* tangent_factor_scratch(std::size_t entries)
        {
            if (entries > tangent_factor_capacity_) {
                tangent_factor_scratch_.reset();
                tangent_factor_capacity_ = 0;
                tangent_factor_scratch_ = detail::allocate_buffer<T>(entries);
                tangent_factor_capacity_ = entries;
            }
            return tangent_factor_scratch_;
        }

        T* tangent_row_scratch(std::size_t entries)
        {
            if (entries > tangent_row_capacity_) {
                tangent_row_scratch_.reset();
                tangent_row_capacity_ = 0;
                tangent_row_scratch_ = detail::allocate_buffer<T>(entries);
                tangent_row_capacity_ = entries;
            }
            return tangent_row_scratch_;
        }

        // The batch of `count` rows per robot that a tangent group's tangents are solved on
        // (created on first use, and again for another count). Row r reads the per-robot
        // parameters of robot r / count of this batch (parameter_group), without copies, and it
        // holds this batch's contacts. Its inputs and scratch are its own.
        Batch& tangent_batch(int count)
        {
            if (count < 1) {
                throw std::invalid_argument("CUDA tangent batch count must be >= 1");
            }
            if (tangent_batch_ == nullptr || tangent_batch_count_ != count) {
                tangent_batch_
                    = std::make_unique<Batch>(*model_owner_, batch_size_ * count, launch_config_);
                tangent_batch_count_ = count;
            }
            Batch& tangent = *tangent_batch_;
            ModelView<T>& view = tangent.model_;
            view.compact_inertia = model_.compact_inertia;
            view.joint_inertia_tolerance = model_.joint_inertia_tolerance;
            view.inertia_stride = model_.inertia_stride;
            view.robot_gravity = model_.robot_gravity;
            view.armature = model_.armature;
            view.damping = model_.damping;
            view.friction = model_.friction;
            view.friction_velocity = model_.friction_velocity;
            view.armature_stride = model_.armature_stride;
            view.damping_stride = model_.damping_stride;
            view.friction_stride = model_.friction_stride;
            view.parameter_group = count;
            if (contact_count_ == 0) {
                tangent.clear_contacts();
            } else if (tangent.contact_count_ != contact_count_
                || tangent.contact_host_index_ != contact_host_index_
                || tangent.contact_host_flags_ != contact_host_flags_
                || std::memcmp(tangent.contact_host_placement_.data(),
                       contact_host_placement_.data(),
                       contact_host_placement_.size() * sizeof(SpatialTransform<T>))
                    != 0) {
                tangent.attach_contact_arrays(contact_count_, contact_dimension_,
                    contact_host_index_, contact_host_flags_, contact_host_placement_);
            }
            tangent.invalidate_computed_state();
            return tangent;
        }

        // Copies this batch's external forces (if any) to `other`, same layout.
        void copy_external_forces_to(Batch& other, cudaStream_t stream)
        {
            other.has_external_forces_ = has_external_forces_;
            if (!has_external_forces_) {
                return;
            }
            other.ensure_external_force_storage();
            detail::check(
                cudaMemcpyAsync(other.external_forces_, external_forces_,
                    static_cast<std::size_t>(6) * model_.njoints * batch_size_ * sizeof(T),
                    cudaMemcpyDeviceToDevice, stream),
                "cudaMemcpyAsync external forces D2D");
        }

        BatchWorkspaceView<T> workspace_view()
        {
            BatchWorkspaceView<T> view { batch_size_, model_.njoints, model_.nframes, Xup_, v_, a_,
                c_, f_, pose_, frame_pose_, joint_jacobian_, frame_v_, frame_a_,
                articulated_inertia_, articulated_U_, articulated_bias_, articulated_D_factor_,
                articulated_D_inverse_scalar_, articulated_u_, crba_composite_inertia_,
                world_transform_, world_subspace_, subtree_force_, minv_fcrb_, minv_u_, minv_udinv_,
                world_v_, world_a_, inertia6_, coriolis6_, coord_c0_, coord_dv_, coord_e_,
                mimic_force_, mimic_scalar_, model_owner_->mimic_layout(), com_subtree_mass_,
                com_subtree_moment_, com_subtree_moment_rate_, joint_jacobian_rate_,
                jvp_tangent_velocity_, jvp_tangent_acceleration_, jvp_tangent_force_,
                vjp_velocity_cotangent_, vjp_acceleration_cotangent_, vjp_force_cotangent_,
                tangent_inertia6_, tangent_coriolis6_, contact_view(), contact_count_ > 0,
                contact_forces_,
                has_contact_force_tangent_ ? contact_force_tangent_.get() : nullptr,
                contact_force_bar_, contact_wrench_, contact_tangent_, contact_motion_ };
            view.constraint_force = constraint_force_;
            view.constraint_base_force = constraint_base_force_;
            view.constraint_offset = constraint_offset_;
            view.constraint_step = constraint_scalars_;
            if (constraint_scalars_ != nullptr) {
                const std::size_t coordinates = static_cast<std::size_t>(model_.nv) * batch_size_;
                view.constraint_base = constraint_scalars_ + coordinates;
                view.constraint_vectors = view.constraint_base + coordinates;
                view.constraint_values
                    = view.constraint_vectors + constraint_vector_count * coordinates;
                view.constraint_residual = view.constraint_values
                    + 3 * static_cast<std::size_t>(constraint_dimension_) * batch_size_;
                view.constraint_cotangent_residual = view.constraint_residual + batch_size_;
            }
            view.constraint_iterations = constraint_iterations_;
            view.constraint_dense = constraint_dense_;
            view.constraint_dense_size = constraint_dense_size_;
            view.contact_set_device = contact_view_device_;
            return view;
        }

        // The constrained dynamics' scratch for the attached set, allocated on first use (and
        // again when the set grows).
        void ensure_constraint_storage()
        {
            if (constraint_force_ != nullptr && constraint_count_ >= contact_count_
                && constraint_dimension_ >= contact_dimension_) {
                return;
            }
            release_constraint_storage();
            constraint_count_ = contact_count_;
            constraint_dimension_ = contact_dimension_;
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const std::size_t contacts = static_cast<std::size_t>(constraint_count_) * batch;
            constraint_force_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(contacts);
            constraint_base_force_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(contacts);
            constraint_offset_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(contacts);
            const std::size_t coordinates = static_cast<std::size_t>(model_.nv) * batch;
            constraint_scalars_
                = detail::allocate_zeroed_buffer<T>((2 + constraint_vector_count) * coordinates
                    + 3 * static_cast<std::size_t>(constraint_dimension_) * batch + 2 * batch);
            // One more int: the flag of an unconverged cotangent solve.
            constraint_iterations_ = detail::allocate_zeroed_buffer<int>(batch + 1);
        }

        // The dense scratch of the direct solver, the dense derivatives and the projections,
        // `size` values per robot.
        void ensure_constraint_dense_storage(std::size_t size)
        {
            if (constraint_dense_ != nullptr && constraint_dense_size_ >= size) {
                return;
            }
            constraint_dense_.reset();
            constraint_dense_ = nullptr; // not dangling if the allocation below throws
            constraint_dense_size_ = size;
            constraint_dense_ = detail::allocate_zeroed_buffer<T>(size * batch_size_);
        }

        // Batch-layout matrices of the direct solver and the dense derivatives, `size` values.
        T* ensure_constraint_matrices_storage(std::size_t size)
        {
            if (constraint_matrices_ == nullptr || constraint_matrices_size_ < size) {
                constraint_matrices_.reset();
                constraint_matrices_ = nullptr; // not dangling if the allocation below throws
                constraint_matrices_size_ = size;
                constraint_matrices_ = detail::allocate_zeroed_buffer<T>(size);
            }
            return constraint_matrices_;
        }

        // Each robot's refinements and final residual of the last constrained call.
        int* constraint_iterations_device() { return constraint_iterations_; }

        T* constraint_residual_device()
        {
            return constraint_scalars_ == nullptr ? nullptr
                                                  : constraint_scalars_
                    + (2 + constraint_vector_count) * static_cast<std::size_t>(model_.nv)
                        * batch_size_
                    + 3 * static_cast<std::size_t>(constraint_dimension_) * batch_size_;
        }

        void download_constraint_status(std::vector<int>& iterations, std::vector<T>& residuals)
        {
            if (constraint_iterations_ == nullptr) {
                throw std::logic_error("CUDA download_constraint_status: no constrained call yet");
            }
            iterations.resize(static_cast<std::size_t>(batch_size_));
            residuals.resize(static_cast<std::size_t>(batch_size_));
            detail::check(cudaMemcpy(iterations.data(), constraint_iterations_,
                              iterations.size() * sizeof(int), cudaMemcpyDeviceToHost),
                "cudaMemcpy constraint iterations D2H");
            detail::check(cudaMemcpy(residuals.data(), constraint_residual_device(),
                              residuals.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy constraint residuals D2H");
        }

        // The set's arrays on the device, as the cores read them.
        ContactSetView<T> contact_view() const
        {
            if (contact_count_ == 0) {
                return { };
            }
            return { contact_count_, contact_dimension_, contact_index_,
                contact_index_ + contact_count_, contact_index_ + 2 * contact_count_,
                contact_flags_, contact_flags_ + contact_count_, contact_placement_ };
        }

        // Gives `other` this batch's contacts and forces (its tree batch), same layout.
        void copy_contacts_to(Batch& other, cudaStream_t stream)
        {
            if (contact_count_ == 0) {
                other.clear_contacts();
                return;
            }
            const bool same = other.contact_count_ == contact_count_
                && other.contact_host_index_ == contact_host_index_
                && other.contact_host_flags_ == contact_host_flags_
                && std::memcmp(other.contact_host_placement_.data(), contact_host_placement_.data(),
                       contact_host_placement_.size() * sizeof(SpatialTransform<T>))
                    == 0;
            if (!same) {
                other.attach_contact_arrays(contact_count_, contact_dimension_, contact_host_index_,
                    contact_host_flags_, contact_host_placement_);
            }
            const std::size_t bytes
                = static_cast<std::size_t>(contact_dimension_) * batch_size_ * sizeof(T);
            detail::check(cudaMemcpyAsync(other.contact_forces_, contact_forces_, bytes,
                              cudaMemcpyDeviceToDevice, stream),
                "cudaMemcpyAsync contact forces D2D");
            other.has_contact_force_tangent_ = has_contact_force_tangent_;
            if (has_contact_force_tangent_) {
                detail::check(cudaMemcpyAsync(other.contact_force_tangent_, contact_force_tangent_,
                                  bytes, cudaMemcpyDeviceToDevice, stream),
                    "cudaMemcpyAsync contact force tangents D2D");
            }
        }

        T* q_data() { return q_; }
        const T* q_data() const { return q_; }
        T* v_data() { return v_device_; }
        const T* v_data() const { return v_device_; }
        T* a_data() { return a_device_; }
        const T* a_data() const { return a_device_; }
        T* tau_data() { return tau_; }
        const T* tau_data() const { return tau_; }

        // clang-format off
        /**
         * @brief Use caller-owned device memory for one of the batch's arrays instead of its own.
         *
         * `data` holds `array_size(array)` values in the layout of the batch's own array (see
         * `BatchArray`); the algorithms then read and write it directly, with no copy in or out,
         * and the accessors (`q_data()`, `mass_matrix_device()`, ...) return it. `nullptr`
         * restores the batch's own array (`unbind`). The memory must stay valid while bound and
         * must not overlap another bound array.
         *
         * Binding and unbinding invalidate the computed state. The batch cannot see in-place
         * writes to a bound input: after writing one, call `invalidate_body_state()` before the
         * next algorithm. A result written to a bound output is not in the batch's own array:
         * after `unbind`, that array still holds what it held before the binding.
         *
         * An algorithm may use an array that is not its output as scratch, bound or not:
         * `aba_derivatives` overwrites `dtau_dq` and `dtau_dv`.
         */
        // clang-format on
        void bind(BatchArray array, T* data)
        {
            if (data == nullptr) {
                unbind(array);
                return;
            }
            const std::size_t index = static_cast<std::size_t>(array);
            const std::size_t size = array_size(array);
            for (std::size_t other = 0; other < bound_.size(); ++other) {
                if (other == index || !bound_[other] || size == 0) {
                    continue;
                }
                const BatchArray bound = static_cast<BatchArray>(other);
                const T* begin = array_member(bound);
                const std::less<const T*> pointer_less { };
                if (pointer_less(data, begin + array_size(bound))
                    && pointer_less(begin, data + size)) {
                    throw std::invalid_argument(
                        "CUDA batch: a bound array overlaps another bound array");
                }
            }
            // The batch's own storage first: the lazy allocations test these pointers.
            ensure_array_storage(array);
            detail::DeviceBuffer<T>& member = array_member(array);
            bool* present = presence_flag(array);
            if (!bound_[index]) {
                own_presence_[index] = present != nullptr && *present;
                bound_[index] = true;
            }
            member.bind(data);
            if (present != nullptr) {
                *present = true;
            }
            invalidate_body_state();
        }

        /** @brief Restore the batch's own array (no-op when `array` is not bound). */
        void unbind(BatchArray array)
        {
            const std::size_t index = static_cast<std::size_t>(array);
            if (!bound_[index]) {
                return;
            }
            array_member(array).unbind();
            bound_[index] = false;
            if (bool* present = presence_flag(array)) {
                *present = own_presence_[index];
            }
            invalidate_body_state();
        }

        /** @brief Restore every bound array. */
        void unbind_all()
        {
            for (std::size_t index = 0; index < bound_.size(); ++index) {
                unbind(static_cast<BatchArray>(index));
            }
        }

        /** @brief The device memory of `array`: the bound memory, or the batch's own. */
        T* array_data(BatchArray array)
        {
            ensure_array_storage(array);
            return array_member(array);
        }

        bool is_bound(BatchArray array) const { return bound_[static_cast<std::size_t>(array)]; }

        /** @brief The number of values of `array`, over the whole batch. */
        std::size_t array_size(BatchArray array) const
        {
            return array_dims(array) * static_cast<std::size_t>(batch_size_);
        }

        /** @brief The number of values of `array` per robot. */
        std::size_t array_dims(BatchArray array) const
        {
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            switch (array) {
            case BatchArray::q:
                return static_cast<std::size_t>(model_.nq);
            case BatchArray::mass_matrix:
            case BatchArray::inverse_mass_matrix:
            case BatchArray::dtau_dq:
            case BatchArray::dtau_dv:
            case BatchArray::ddq_dq:
            case BatchArray::ddq_dv:
                return nv * nv;
            case BatchArray::jacobian:
            case BatchArray::jacobian_time_derivative:
                return 6 * nv;
            case BatchArray::center_of_mass_jacobian_time_derivative:
                return 3 * nv;
            case BatchArray::center_of_mass:
            case BatchArray::center_of_mass_velocity:
            case BatchArray::center_of_mass_acceleration:
                return 3;
            case BatchArray::external_forces:
            case BatchArray::external_force_tangents:
                return static_cast<std::size_t>(6) * model_.njoints;
            case BatchArray::contact_forces:
            case BatchArray::contact_force_tangents:
            case BatchArray::contact_force_bar:
                return static_cast<std::size_t>(contact_dimension_);
            default:
                return nv;
            }
        }

        // clang-format off
        /**
         * @brief Give every robot its own body inertias, without changing the model.
         *
         * The first upload allocates the ten numbers of an inertia and one tolerance per body and
         * robot on the device; until then all robots share the model's values at no cost. Meant
         * for resets, not for every step: the derived values are computed on the host.
         *
         * @param inertias `inertias[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong, an inertia is not finite, or a
         * mass is negative.
         */
        // clang-format on
        void upload_inertias(const std::vector<SpatialInertia<T>>& inertias)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            if (inertias.size() != bodies * batch_size_) {
                throw std::invalid_argument("CUDA inertias need one entry per body and robot");
            }
            for (const SpatialInertia<T>& inertia : inertias) {
                articulus::detail::check_body_inertia(inertia);
            }
            ensure_inertia_overrides();
            std::vector<CompactInertia<T>> compact(inertias.size());
            std::vector<T> tolerances(inertias.size());
            for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
                model_owner_->host_model().joint_inertia_tolerances(
                    inertias.data() + robot * bodies, 1, tolerances.data() + robot * bodies, 1);
                for (std::size_t body = 0; body < bodies; ++body) {
                    compact[robot * bodies + body]
                        = CompactInertia<T>::from(inertias[robot * bodies + body]);
                }
            }
            detail::copy_to_device(robot_inertia_, compact.data(), compact.size());
            detail::copy_to_device(
                robot_joint_inertia_tolerance_, tolerances.data(), tolerances.size());
            invalidate_computed_state();
        }

        // clang-format off
        /**
         * @brief `upload_inertias` for some robots only; the others keep their values.
         *
         * Makes one transfer of the changed values, however many robots change, and returns once
         * they are in place on every stream.
         *
         * @param robots The robots to change, each at most once.
         * @param inertias `inertias[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_inertias(
            const std::vector<int>& robots, const std::vector<SpatialInertia<T>>& inertias)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            if (inertias.size() != bodies * robots.size()) {
                throw std::invalid_argument("CUDA inertias need one entry per body and robot");
            }
            for (const SpatialInertia<T>& inertia : inertias) {
                articulus::detail::check_body_inertia(inertia);
            }
            check_robots(robots);
            ensure_inertia_overrides();
            static_assert(sizeof(CompactInertia<T>) == 10 * sizeof(T), "CompactInertia layout");
            const std::size_t inertia_words = bodies * 10;
            RobotStaging staging(robots, inertia_words + bodies);
            T* staged_inertias = staging.values();
            T* staged_tolerances = staged_inertias + robots.size() * inertia_words;
            for (std::size_t i = 0; i < robots.size(); ++i) {
                model_owner_->host_model().joint_inertia_tolerances(
                    inertias.data() + i * bodies, 1, staged_tolerances + i * bodies, 1);
                for (std::size_t body = 0; body < bodies; ++body) {
                    const CompactInertia<T> compact
                        = CompactInertia<T>::from(inertias[i * bodies + body]);
                    std::memcpy(
                        staged_inertias + i * inertia_words + body * 10, &compact, sizeof(compact));
                }
            }
            staging.scatter(staging_device(),
                { { reinterpret_cast<T*>(robot_inertia_.get()), inertia_words },
                    { robot_joint_inertia_tolerance_, bodies } });
            invalidate_computed_state();
        }

        // clang-format off
        /**
         * @brief Give every robot its own gravity, without changing the model.
         * @param gravity One vector per robot.
         * @throws std::invalid_argument When the size is wrong or a vector is not finite.
         */
        // clang-format on
        void upload_gravity(const std::vector<Vec3<T>>& gravity)
        {
            if (gravity.size() != static_cast<std::size_t>(batch_size_)) {
                throw std::invalid_argument("CUDA gravity needs one entry per robot");
            }
            for (const Vec3<T>& value : gravity) {
                articulus::detail::check_finite_vector(value, "gravity");
            }
            ensure_gravity_override();
            detail::copy_to_device(robot_gravity_, gravity.data(), gravity.size());
            invalidate_computed_state();
        }

        // clang-format off
        /**
         * @brief `upload_gravity` for some robots only; the others keep their values.
         *
         * Makes one transfer of the changed values, however many robots change, and returns once
         * they are in place on every stream.
         *
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_gravity(const std::vector<int>& robots, const std::vector<Vec3<T>>& gravity)
        {
            if (gravity.size() != robots.size()) {
                throw std::invalid_argument("CUDA gravity needs one entry per robot");
            }
            for (const Vec3<T>& value : gravity) {
                articulus::detail::check_finite_vector(value, "gravity");
            }
            check_robots(robots);
            ensure_gravity_override();
            static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
            RobotStaging staging(robots, 3);
            std::memcpy(staging.values(), gravity.data(), gravity.size() * sizeof(Vec3<T>));
            staging.scatter(staging_device(),
                { { reinterpret_cast<T*>(robot_gravity_.get()), std::size_t { 3 } } });
            invalidate_computed_state();
        }

        // clang-format off
        /**
         * @brief Give every robot its own armature, without changing the model.
         * @param armature `armature[robot * nv + coordinate]`.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        void upload_armature(const std::vector<T>& armature)
        {
            upload_joint_values(all_robots(),
                { { &armature, false, "armature", T(0), &robot_armature_, &model_.armature,
                    model_owner_->view().armature } },
                model_.armature_stride);
        }

        // clang-format off
        /**
         * @brief `upload_armature` for some robots only; the others keep their values.
         *
         * Makes one transfer of the changed values, however many robots change, and returns once
         * they are in place on every stream.
         *
         * @param robots The robots to change, each at most once.
         * @param armature `armature[i * nv + coordinate]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_armature(const std::vector<int>& robots, const std::vector<T>& armature)
        {
            upload_joint_values(robots,
                { { &armature, false, "armature", T(0), &robot_armature_, &model_.armature,
                    model_owner_->view().armature } },
                model_.armature_stride);
        }

        // clang-format off
        /**
         * @brief Give every robot its own joint damping, without changing the model.
         * @param damping `damping[robot * nv + coordinate]`.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        void upload_damping(const std::vector<T>& damping)
        {
            upload_joint_values(all_robots(),
                { { &damping, false, "damping", T(0), &robot_damping_, &model_.damping,
                    model_owner_->view().damping } },
                model_.damping_stride);
        }

        // clang-format off
        /**
         * @brief `upload_damping` for some robots only; the others keep their values.
         *
         * Makes one transfer of the changed values, however many robots change, and returns once
         * they are in place on every stream.
         *
         * @param robots The robots to change, each at most once.
         * @param damping `damping[i * nv + coordinate]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_damping(const std::vector<int>& robots, const std::vector<T>& damping)
        {
            upload_joint_values(robots,
                { { &damping, false, "damping", T(0), &robot_damping_, &model_.damping,
                    model_owner_->view().damping } },
                model_.damping_stride);
        }

        // clang-format off
        /**
         * @brief Give every robot its own joint friction, without changing the model.
         * @param friction `friction[robot * nv + coordinate]`.
         * @param velocity_scale The same layout; see `Model::with_friction`.
         * @throws std::invalid_argument When a size is wrong, a friction is negative or not finite,
         * or a scale is not positive and finite.
         */
        // clang-format on
        void upload_friction(const std::vector<T>& friction, const std::vector<T>& velocity_scale)
        {
            upload_friction(all_robots(), friction, velocity_scale);
        }

        // clang-format off
        /**
         * @brief `upload_friction` for some robots only; the others keep their values. One transfer,
         * as for `upload_armature`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_friction(const std::vector<int>& robots, const std::vector<T>& friction,
            const std::vector<T>& velocity_scale)
        {
            const ModelView<T> shared = model_owner_->view();
            upload_joint_values(robots,
                { { &friction, false, "friction", T(0), &robot_friction_, &model_.friction,
                      shared.friction },
                    { &velocity_scale, true, "friction velocity scale", T(1),
                        &robot_friction_velocity_, &model_.friction_velocity,
                        shared.friction_velocity } },
                model_.friction_stride);
        }

        // clang-format off
        /**
         * @brief `upload_inertias` from device memory, enqueued on `stream`.
         *
         * No host transfer and no synchronization: ordered only against `stream`'s work, and
         * capturable in a CUDA graph. The values are not checked (invalid ones give invalid
         * results, as for any other device input); a robot index outside the batch is skipped and
         * a repeated one gets one of its rows. The first per-robot upload of any kind still
         * allocates and copies the model's values once.
         *
         * @param mass `mass[i * num_bodies + body]` for robot `robots[i]`, or robot `i` when
         * `robots` is null (`count` is then the batch size).
         * @param com `com[(i * num_bodies + body) * 3 + axis]`.
         * @param inertia_com About the center of mass, row-major:
         * `inertia_com[(i * num_bodies + body) * 9 + entry]`.
         * @param robots `count` device robot indices, or null.
         */
        // clang-format on
        void upload_inertias_device(const T* mass, const T* com, const T* inertia_com,
            const int* robots, int count, cudaStream_t stream = { })
        {
            check_device_rows(robots, count);
            ensure_inertia_overrides();
            if (count == 0) {
                return;
            }
            static_assert(sizeof(CompactInertia<T>) == 10 * sizeof(T), "CompactInertia layout");
            detail::upload_inertia_rows(reinterpret_cast<T*>(robot_inertia_.get()),
                robot_joint_inertia_tolerance_.get(), mass, com, inertia_com, robots, count,
                batch_size_, model_.njoints, tolerance_geometry_.get(), stream);
            invalidate_computed_state();
        }

        /**
         * @brief `upload_gravity` from device memory, `gravity[i * 3 + axis]`; see
         * `upload_inertias_device`.
         */
        void upload_gravity_device(
            const T* gravity, const int* robots, int count, cudaStream_t stream = { })
        {
            check_device_rows(robots, count);
            ensure_gravity_override();
            static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
            detail::scatter_robot_rows(reinterpret_cast<T*>(robot_gravity_.get()), gravity, robots,
                count, 3, batch_size_, stream);
            invalidate_computed_state();
        }

        /**
         * @brief `upload_armature` from device memory, `armature[i * nv + coordinate]`; see
         * `upload_inertias_device`.
         */
        void upload_armature_device(
            const T* armature, const int* robots, int count, cudaStream_t stream = { })
        {
            upload_joint_values_device(robots, count,
                { { nullptr, false, "armature", T(0), &robot_armature_, &model_.armature,
                    model_owner_->view().armature } },
                { armature }, model_.armature_stride, stream);
        }

        /** @brief `upload_damping` from device memory; see `upload_armature_device`. */
        void upload_damping_device(
            const T* damping, const int* robots, int count, cudaStream_t stream = { })
        {
            upload_joint_values_device(robots, count,
                { { nullptr, false, "damping", T(0), &robot_damping_, &model_.damping,
                    model_owner_->view().damping } },
                { damping }, model_.damping_stride, stream);
        }

        /** @brief `upload_friction` from device memory; see `upload_armature_device`. */
        void upload_friction_device(const T* friction, const T* velocity_scale, const int* robots,
            int count, cudaStream_t stream = { })
        {
            const ModelView<T> shared = model_owner_->view();
            upload_joint_values_device(robots, count,
                { { nullptr, false, "friction", T(0), &robot_friction_, &model_.friction,
                      shared.friction },
                    { nullptr, true, "friction velocity scale", T(1), &robot_friction_velocity_,
                        &model_.friction_velocity, shared.friction_velocity } },
                { friction, velocity_scale }, model_.friction_stride, stream);
        }

        /** @brief Back to the model's values for all robots; frees the uploads. */
        void clear_parameter_overrides()
        {
            robot_inertia_.reset();
            robot_joint_inertia_tolerance_.reset();
            robot_gravity_.reset();
            robot_armature_.reset();
            robot_damping_.reset();
            robot_friction_.reset();
            robot_friction_velocity_.reset();
            robot_inertia_ = nullptr;
            robot_joint_inertia_tolerance_ = nullptr;
            robot_gravity_ = nullptr;
            robot_armature_ = nullptr;
            robot_damping_ = nullptr;
            robot_friction_ = nullptr;
            robot_friction_velocity_ = nullptr;
            const ModelView<T> shared = model_owner_->view();
            model_.armature = shared.armature;
            model_.damping = shared.damping;
            model_.friction = shared.friction;
            model_.friction_velocity = shared.friction_velocity;
            model_.armature_stride = 0;
            model_.damping_stride = 0;
            model_.friction_stride = 0;
            model_.compact_inertia = shared.compact_inertia;
            model_.joint_inertia_tolerance = shared.joint_inertia_tolerance;
            model_.inertia_stride = 0;
            model_.robot_gravity = nullptr;
            share_parameters_with_tree_batch();
            invalidate_computed_state();
        }

        /** @brief Device bytes held by the per-robot uploads (zero until the first upload). */
        std::size_t parameter_override_bytes() const
        {
            const std::size_t entries = static_cast<std::size_t>(model_.njoints) * batch_size_;
            return (robot_inertia_ != nullptr ? entries * (sizeof(CompactInertia<T>) + sizeof(T))
                                              : 0)
                + (robot_gravity_ != nullptr ? batch_size_ * sizeof(Vec3<T>) : 0)
                + joint_value_arrays() * static_cast<std::size_t>(model_.nv) * batch_size_
                * sizeof(T);
        }

        // Forces are robot-major:
        // forces[(environment * num_bodies + body) * 6 + component]. Components
        // are torque x/y/z followed by force x/y/z. They are expressed in the
        // corresponding body frame, including the root at body zero.
        void upload_external_forces(const std::vector<T>& forces)
        {
            const std::size_t count = static_cast<std::size_t>(6) * model_.njoints * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (forces.size() != count) {
                throw std::invalid_argument("CUDA external-force input has an incorrect size");
            }
#endif
            ensure_external_force_storage();
            detail::copy_to_device(external_forces_, forces.data(), count);
            has_external_forces_ = count != 0;
            generalized_accelerations_valid_ = false;
        }

        // The device array of upload_external_forces(), in its layout, for a device-side upload
        // (e.g. a transpose kernel enqueued on the caller's stream); the forces count as uploaded.
        T* external_forces_upload_device()
        {
            ensure_external_force_storage();
            has_external_forces_ = true;
            generalized_accelerations_valid_ = false;
            return external_forces_;
        }

        void clear_external_forces()
        {
            has_external_forces_ = false;
            generalized_accelerations_valid_ = false;
        }

        // clang-format off
        /**
         * @brief Attach a contact set: from now on `rnea`, `aba`, their JVPs, VJPs and
         * derivatives, and `nonlinear_effects` take its forces, and the VJPs write
         * @f$\bar\lambda@f$ to `contact_force_bar_device()`.
         *
         * One set serves every robot; each robot has its own forces, zero until uploaded. Meant
         * for setup: it allocates and copies the set's arrays.
         */
        // clang-format on
        // The set's arrays are kept when the set changes, and grow only for a set larger than any
        // the batch has held: a loop that attaches and detaches sets allocates nothing. With
        // `reallocate`, every contact-sized array (the constrained dynamics' too) is freed first
        // and allocated again for this set, to give back what a larger earlier set took.
        void upload_contacts(const ContactSet<T>& set, bool reallocate = false)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (set.num_bodies() != model_.njoints) {
                throw std::invalid_argument("ContactSet was built for another model");
            }
#endif
            const ContactSetView<T> view = set.view();
            std::vector<std::int32_t> index(static_cast<std::size_t>(3) * view.count);
            std::vector<std::uint8_t> flags(static_cast<std::size_t>(2) * view.count);
            std::vector<SpatialTransform<T>> placement(view.placement, view.placement + view.count);
            for (int contact = 0; contact < view.count; ++contact) {
                index[contact] = view.frame[contact];
                index[view.count + contact] = view.body[contact];
                index[2 * view.count + contact] = view.offset[contact];
                flags[contact] = view.kind[contact];
                flags[view.count + contact] = view.reference[contact];
            }
            unbind_contact_arrays();
            if (reallocate) {
                free_contact_storage();
            }
            attach_contact_arrays(view.count, view.force_dimension, index, flags, placement);
        }

        // Detach the set: the dynamics no longer take contacts. Its arrays are kept for the next.
        void clear_contacts()
        {
            unbind_contact_arrays();
            detach_contacts();
            generalized_accelerations_valid_ = false;
        }

        bool has_contacts() const { return contact_count_ > 0; }
        int contact_force_dimension() const { return contact_dimension_; }
        int contact_count() const { return contact_count_; }

        // forces[robot * force_dimension() + entry], the set's force_dimension() entries per robot.
        void upload_contact_forces(const std::vector<T>& forces)
        {
            require_contact_values(forces, "contact forces");
            detail::copy_to_device(contact_forces_, forces.data(), forces.size());
            generalized_accelerations_valid_ = false;
        }

        // The device forces, same layout, to write in place.
        T* contact_forces_data()
        {
            generalized_accelerations_valid_ = false;
            return contact_forces_;
        }

        // The JVPs' force tangent, same layout; zero (fixed forces) when never uploaded.
        void upload_contact_force_tangent(const std::vector<T>& tangents)
        {
            require_contact_values(tangents, "contact force tangents");
            detail::copy_to_device(contact_force_tangent_, tangents.data(), tangents.size());
            has_contact_force_tangent_ = true;
        }

        T* contact_force_tangent_data()
        {
            has_contact_force_tangent_ = contact_count_ > 0;
            return contact_force_tangent_;
        }

        void clear_contact_force_tangent() { has_contact_force_tangent_ = false; }

        // The VJPs' @f$\bar\lambda@f$, same layout.
        T* contact_force_bar_device() { return contact_force_bar_; }

        void download_contact_force_bar(std::vector<T>& values) const
        {
            values.resize(static_cast<std::size_t>(contact_dimension_) * batch_size_);
            if (values.empty()) {
                return;
            }
            detail::check(cudaMemcpy(values.data(), contact_force_bar_, values.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy D2H");
        }

        // JVP tangent inputs: dq/dv use the same right (body-local) tangent layout as
        // q/v; da is also mass_matvec's own input direction x; dtau is also
        // inverse_mass_matvec's own input direction x. Same robot-major layout as
        // v_data()/tau_data().
        void upload_dq(const std::vector<T>& values)
        {
            require_coordinate_values(values, "dq");
            ensure_jvp_input_storage();
            detail::copy_to_device(
                dq_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        void upload_dv(const std::vector<T>& values)
        {
            require_coordinate_values(values, "dv");
            ensure_jvp_input_storage();
            detail::copy_to_device(
                dv_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        void upload_da(const std::vector<T>& values)
        {
            require_coordinate_values(values, "da");
            ensure_jvp_input_storage();
            detail::copy_to_device(
                da_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        void upload_dtau(const std::vector<T>& values)
        {
            require_coordinate_values(values, "dtau");
            ensure_jvp_input_storage();
            detail::copy_to_device(
                dtau_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        T* dq_data()
        {
            ensure_jvp_input_storage();
            return dq_;
        }

        T* dv_data()
        {
            ensure_jvp_input_storage();
            return dv_;
        }

        T* da_data()
        {
            ensure_jvp_input_storage();
            return da_;
        }

        T* dtau_data()
        {
            ensure_jvp_input_storage();
            return dtau_;
        }

        // Same layout as upload_external_forces(); a fixed (not perturbed) external
        // wrench if never uploaded.
        void upload_external_force_tangent(const std::vector<T>& forces)
        {
            const std::size_t count = static_cast<std::size_t>(6) * model_.njoints * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (forces.size() != count) {
                throw std::invalid_argument(
                    "CUDA external-force-tangent input has an incorrect size");
            }
#endif
            ensure_external_force_tangent_storage();
            detail::copy_to_device(external_force_tangent_, forces.data(), count);
            has_external_force_tangent_ = count != 0;
        }

        // As external_forces_upload_device(), for the tangent of upload_external_force_tangent().
        T* external_force_tangent_upload_device()
        {
            ensure_external_force_tangent_storage();
            has_external_force_tangent_ = true;
            return external_force_tangent_;
        }

        void clear_external_force_tangent() { has_external_force_tangent_ = false; }

        // JVP outputs, same robot-major layout as tau_data()/a_data(); allocated on first use.
        T* rnea_jvp_dtau_device()
        {
            if (rnea_jvp_dtau_ == nullptr) {
                rnea_jvp_dtau_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return rnea_jvp_dtau_;
        }

        T* mass_matvec_Mx_device()
        {
            if (mass_matvec_Mx_ == nullptr) {
                mass_matvec_Mx_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return mass_matvec_Mx_;
        }

        T* aba_jvp_da_device()
        {
            if (aba_jvp_da_ == nullptr) {
                aba_jvp_da_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return aba_jvp_da_;
        }

        T* inverse_mass_matvec_z_device()
        {
            if (inverse_mass_matvec_z_ == nullptr) {
                inverse_mass_matvec_z_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return inverse_mass_matvec_z_;
        }

        // VJP cotangent inputs: tau_bar is rnea_vjp's own input (cotangent on tau_data());
        // a_bar is aba_vjp's own input (cotangent on a_data()). Same robot-major layout
        // as tau_data()/a_data().
        void upload_tau_bar(const std::vector<T>& values)
        {
            require_coordinate_values(values, "tau_bar");
            ensure_vjp_input_storage();
            detail::copy_to_device(
                vjp_tau_bar_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        void upload_a_bar(const std::vector<T>& values)
        {
            require_coordinate_values(values, "a_bar");
            ensure_vjp_input_storage();
            detail::copy_to_device(
                vjp_a_bar_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        /** @brief The center of mass after `cuda::center_of_mass`: `(3, batch)`, on the device. */
        const T* center_of_mass_device() const { return com_; }

        /** @brief Its velocity after `cuda::center_of_mass` at level 1 or above. */
        const T* center_of_mass_velocity_device() const { return com_velocity_; }

        /** @brief Its acceleration after `cuda::center_of_mass` at level 2. */
        const T* center_of_mass_acceleration_device() const { return com_acceleration_; }

        // The frames of frame_kinematics on the device. Every list asked for is kept for the
        // batch's lifetime: a loop alternates between a few lists (IK: all its frames for the
        // placements, then one per Jacobian), and a list built once needs no synchronization,
        // allocation or copy later, which also keeps the calls capturable in a CUDA graph.
        const int* frame_list_device(const std::vector<int>& frames)
        {
            auto found = frame_lists_.find(frames);
            if (found == frame_lists_.end()) {
                for (const int frame : frames) {
                    if (frame < 0 || frame >= model_.nframes) {
                        throw std::out_of_range("CUDA frame index is out of range");
                    }
                }
                // Layout: [frames (F), union support (S), chain_offsets (F+1), chain_bodies (...)].
                std::vector<int> list(frames);
                list.resize(frames.size() + static_cast<std::size_t>(model_.njoints));
                const Model<T>& host = model_owner_->host_model();
                const ModelView<T> view = host.view();
                const int count = articulus::detail::algorithm_core::frame_support(
                    frames.data(), static_cast<int>(frames.size()), model_.njoints,
                    [&](int body) { return view.parent[body]; },
                    [&](int frame) { return view.frames[frame].parent_body; },
                    list.data() + frames.size());
                const std::size_t prefix = frames.size() + static_cast<std::size_t>(count);
                list.resize(prefix);
                std::vector<int> chain_offsets(frames.size() + 1);
                std::vector<int> chain_bodies(
                    frames.size() * static_cast<std::size_t>(model_.njoints));
                articulus::detail::algorithm_core::build_frame_chains(
                    frames.data(), static_cast<int>(frames.size()),
                    [&](int body) { return view.parent[body]; },
                    [&](int frame) { return view.frames[frame].parent_body; }, chain_offsets.data(),
                    chain_bodies.data());
                const int total_chain = chain_offsets[frames.size()];
                list.insert(list.end(), chain_offsets.begin(), chain_offsets.end());
                list.insert(list.end(), chain_bodies.begin(), chain_bodies.begin() + total_chain);
                detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
                detail::copy_to_device(device.get(), list.data(), list.size());
                found
                    = frame_lists_.emplace(frames, SupportList { std::move(device), count }).first;
            }
            frame_support_count_ = found->second.count;
            return found->second.device;
        }

        int frame_support_count() const { return frame_support_count_; }

        // A body and its ancestors on the device, every one kept as frame_list_device does.
        const int* body_support_device(int body)
        {
            auto found = body_supports_.find(body);
            if (found == body_supports_.end()) {
                if (body < 0 || body >= model_.njoints) {
                    throw std::out_of_range("CUDA body index is out of range");
                }
                std::vector<int> list(static_cast<std::size_t>(model_.njoints));
                const Model<T>& host = model_owner_->host_model();
                const ModelView<T> view = host.view();
                const int count = articulus::detail::algorithm_core::frame_support(
                    &body, 1, model_.njoints, [&](int index) { return view.parent[index]; },
                    [](int index) { return index; }, list.data());
                detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
                detail::copy_to_device(device.get(), list.data(), list.size());
                found
                    = body_supports_.emplace(body, SupportList { std::move(device), count }).first;
            }
            body_support_count_ = found->second.count;
            return found->second.device;
        }

        int body_support_count() const { return body_support_count_; }

        // A list of bodies, their union support, and per-body ancestor chains on the device,
        // kept for the batch's lifetime just like frame_list_device.
        const int* body_list_device(const std::vector<int>& bodies)
        {
            auto found = body_lists_.find(bodies);
            if (found == body_lists_.end()) {
                for (const int body : bodies) {
                    if (body < 0 || body >= model_.njoints) {
                        throw std::out_of_range("CUDA body index is out of range");
                    }
                }
                // Layout: [bodies (B), union support (S), chain_offsets (B+1), chain_bodies (...)].
                std::vector<int> list(bodies);
                list.resize(bodies.size() + static_cast<std::size_t>(model_.njoints));
                const Model<T>& host = model_owner_->host_model();
                const ModelView<T> view = host.view();
                const int count = articulus::detail::algorithm_core::build_body_support(
                    bodies.data(), static_cast<int>(bodies.size()), model_.njoints,
                    [&](int body) { return view.parent[body]; }, list.data() + bodies.size());
                const std::size_t prefix = bodies.size() + static_cast<std::size_t>(count);
                list.resize(prefix);
                std::vector<int> chain_offsets(bodies.size() + 1);
                std::vector<int> chain_bodies(
                    bodies.size() * static_cast<std::size_t>(model_.njoints));
                articulus::detail::algorithm_core::build_body_chains(
                    bodies.data(), static_cast<int>(bodies.size()),
                    [&](int body) { return view.parent[body]; }, chain_offsets.data(),
                    chain_bodies.data());
                const int total_chain = chain_offsets[bodies.size()];
                list.insert(list.end(), chain_offsets.begin(), chain_offsets.end());
                list.insert(list.end(), chain_bodies.begin(), chain_bodies.begin() + total_chain);
                detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
                detail::copy_to_device(device.get(), list.data(), list.size());
                found = body_lists_.emplace(bodies, SupportList { std::move(device), count }).first;
            }
            body_support_count_ = found->second.count;
            return found->second.device;
        }

        T* vjp_tau_bar_data()
        {
            ensure_vjp_input_storage();
            return vjp_tau_bar_;
        }

        T* vjp_a_bar_data()
        {
            ensure_vjp_input_storage();
            return vjp_a_bar_;
        }

        // VJP outputs, same robot-major layout as tau_data()/a_data(); allocated on first use.
        T* rnea_vjp_q_bar_device()
        {
            if (rnea_vjp_q_bar_ == nullptr) {
                rnea_vjp_q_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return rnea_vjp_q_bar_;
        }

        T* rnea_vjp_v_bar_device()
        {
            if (rnea_vjp_v_bar_ == nullptr) {
                rnea_vjp_v_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return rnea_vjp_v_bar_;
        }

        T* rnea_vjp_a_bar_device()
        {
            if (rnea_vjp_a_bar_ == nullptr) {
                rnea_vjp_a_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return rnea_vjp_a_bar_;
        }

        T* aba_vjp_tau_bar_device()
        {
            if (aba_vjp_tau_bar_ == nullptr) {
                aba_vjp_tau_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return aba_vjp_tau_bar_;
        }

        T* aba_vjp_q_bar_device()
        {
            if (aba_vjp_q_bar_ == nullptr) {
                aba_vjp_q_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return aba_vjp_q_bar_;
        }

        T* aba_vjp_v_bar_device()
        {
            if (aba_vjp_v_bar_ == nullptr) {
                aba_vjp_v_bar_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return aba_vjp_v_bar_;
        }

        // aba_vjp() only: discards rnea_vjp_reverse()'s own a_bar output, which has no
        // meaning for aba_vjp (ABA has no acceleration input of its own; that
        // differentiation already happens via the mass solve that produces aba_vjp's
        // tau_bar output). Must not alias any real output buffer: the reverse pass's
        // accumulate_a_bar() does a read-modify-write that would otherwise corrupt
        // whatever answer is still sitting there.
        T* vjp_discard_device()
        {
            if (vjp_discard_ == nullptr) {
                vjp_discard_
                    = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
            }
            return vjp_discard_;
        }

        // mass_matvec_vjp()/inverse_mass_matvec_vjp() scratch and I/O, allocated together on first
        // use.
        void ensure_inverse_mass_matvec_vjp_scratch_storage()
        {
            if (inverse_mass_matvec_vjp_zero_v_ != nullptr) {
                return;
            }
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            inverse_mass_matvec_vjp_zero_v_ = detail::allocate_zeroed_buffer<T>(count);
            inverse_mass_matvec_vjp_y_bar_ = detail::allocate_buffer<T>(count);
            mass_matvec_vjp_q_bar_ = detail::allocate_buffer<T>(count);
            mass_matvec_vjp_x_bar_ = detail::allocate_buffer<T>(count);
            inverse_mass_matvec_vjp_q_bar_ = detail::allocate_buffer<T>(count);
            inverse_mass_matvec_vjp_x_bar_ = detail::allocate_buffer<T>(count);
            inverse_mass_matvec_vjp_tau0_ = detail::allocate_buffer<T>(count);
        }

        // Cotangent input shared by both entry points: mass_matvec_vjp's own y_bar
        // (cotangent on mass_matvec_Mx_device()) and inverse_mass_matvec_vjp's own z_bar (cotangent
        // on inverse_mass_matvec_z_device()). Same robot-major layout.
        void upload_inverse_mass_matvec_vjp_y_bar(const std::vector<T>& values)
        {
            require_coordinate_values(values, "inverse_mass_matvec_vjp y_bar");
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            detail::copy_to_device(inverse_mass_matvec_vjp_y_bar_, values.data(),
                static_cast<std::size_t>(model_.nv) * batch_size_);
        }

        T* inverse_mass_matvec_vjp_y_bar_data()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return inverse_mass_matvec_vjp_y_bar_;
        }

        T* inverse_mass_matvec_vjp_zero_v_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return inverse_mass_matvec_vjp_zero_v_;
        }

        T* mass_matvec_vjp_q_bar_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return mass_matvec_vjp_q_bar_;
        }

        T* mass_matvec_vjp_x_bar_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return mass_matvec_vjp_x_bar_;
        }

        T* inverse_mass_matvec_vjp_q_bar_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return inverse_mass_matvec_vjp_q_bar_;
        }

        T* inverse_mass_matvec_vjp_x_bar_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return inverse_mass_matvec_vjp_x_bar_;
        }

        T* inverse_mass_matvec_vjp_tau0_device()
        {
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            return inverse_mass_matvec_vjp_tau0_;
        }

        // Downloads any of the nv x batch JVP outputs above (or the primal
        // tau_data()/a_data() buffers) into a flat, robot-major host vector, resizing it first.
        void download(const T* source, std::vector<T>& output) const
        {
            output.resize(static_cast<std::size_t>(model_.nv) * batch_size_);
            download(source, output.data());
        }

        // The same into host memory of (batch, nv).
        void download(const T* source, T* output) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            if (count == 0) {
                return;
            }
            detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy JVP output D2H");
        }

        SE3<T>* frame_pose_device()
        {
            ensure_frame_pose_storage();
            return frame_pose_;
        }

        T* jacobian_device()
        {
            ensure_jacobian_storage();
            return jacobian_;
        }

        /// Scratch arrays a binding can use for one call, `scratch_slots` of them.
        static constexpr int scratch_slots = 12;

        /**
         * @brief Scratch device array `slot` with room for `count` values, for one call at a time
         * (a staged result before its download): allocated at
         * first use, and again only for a request larger than any before, which only a larger
         * contact set makes. `upload_contacts(set, true)` gives them back.
         */
        T* scratch_device(int slot, std::size_t count)
        {
            if (slot < 0 || slot >= scratch_slots) {
                throw std::out_of_range("CUDA scratch slot is out of range");
            }
            const auto index = static_cast<std::size_t>(slot);
            if (count > scratch_capacity_[index]) {
                scratch_[index].reset();
                scratch_[index] = nullptr; // not dangling if the allocation below throws
                scratch_capacity_[index] = 0;
                scratch_[index] = detail::allocate_buffer<T>(count);
                scratch_capacity_[index] = count;
            }
            return scratch_[index];
        }

        /** @brief The last body or frame Jacobian time derivative, `(6 * nv, batch)` column-major.
         */
        const T* jacobian_time_derivative_device() const { return jacobian_derivative_; }

        /** @brief The last center-of-mass Jacobian time derivative, `(3 * nv, batch)` column-major.
         */
        const T* center_of_mass_jacobian_time_derivative_device() const
        {
            return com_jacobian_derivative_;
        }

        T* mass_matrix_device()
        {
            ensure_mass_matrix_storage();
            return mass_matrix_;
        }

        // Dense nv x nv outputs, robot-major and row-major per robot:
        // out[(environment * nv + row) * nv + column]. Allocated on first use.
        T* dtau_dq_device()
        {
            ensure_derivative_storage();
            return dtau_dq_;
        }

        T* dtau_dv_device()
        {
            ensure_derivative_storage();
            return dtau_dv_;
        }

        T* inverse_mass_matrix_device()
        {
            ensure_minv_storage();
            return minv_;
        }

        T* ddq_dq_device()
        {
            ensure_derivative_storage();
            return ddq_dq_;
        }

        T* ddq_dv_device()
        {
            ensure_derivative_storage();
            return ddq_dv_;
        }

        bool has_rnea_derivatives() const { return rnea_derivatives_valid_; }
        bool has_body_velocities() const { return body_velocities_valid_; }
        bool has_body_accelerations() const { return body_accelerations_valid_; }
        bool has_inverse_mass_matrix() const { return minv_valid_; }
        bool has_aba_derivatives() const { return aba_derivatives_valid_; }

        void download_rnea_derivatives(std::vector<T>& dtau_dq, std::vector<T>& dtau_dv) const
        {
            download_matrix(dtau_dq, dtau_dq_, rnea_derivatives_valid_, "dtau/dq");
            download_matrix(dtau_dv, dtau_dv_, rnea_derivatives_valid_, "dtau/dv");
        }

        void download_inverse_mass_matrix(std::vector<T>& output) const
        {
            download_matrix(output, minv_, minv_valid_, "mass matrix inverse");
        }

        // da/dtau is the mass-matrix inverse.
        void download_aba_derivatives(
            std::vector<T>& ddq_dq, std::vector<T>& ddq_dv, std::vector<T>& ddq_dtau) const
        {
            download_matrix(ddq_dq, ddq_dq_, aba_derivatives_valid_, "da/dq");
            download_matrix(ddq_dv, ddq_dv_, aba_derivatives_valid_, "da/dv");
            download_matrix(ddq_dtau, minv_, aba_derivatives_valid_, "da/dtau");
        }

        // The same three into host memory of batch * nv * nv values each, which a caller can
        // allocate without initializing it (the download overwrites all of it).
        void download_rnea_derivatives(T* dtau_dq, T* dtau_dv) const
        {
            download_matrix(dtau_dq, dtau_dq_, rnea_derivatives_valid_, "dtau/dq");
            download_matrix(dtau_dv, dtau_dv_, rnea_derivatives_valid_, "dtau/dv");
        }

        void download_inverse_mass_matrix(T* output) const
        {
            download_matrix(output, minv_, minv_valid_, "mass matrix inverse");
        }

        void download_aba_derivatives(T* ddq_dq, T* ddq_dv, T* ddq_dtau) const
        {
            download_matrix(ddq_dq, ddq_dq_, aba_derivatives_valid_, "da/dq");
            download_matrix(ddq_dv, ddq_dv_, aba_derivatives_valid_, "da/dv");
            download_matrix(ddq_dtau, minv_, aba_derivatives_valid_, "da/dtau");
        }

        ModelView<T> model_view() const { return model_; }

        // Host output is robot-major: poses[environment * num_bodies + body].
        void download_body_poses(std::vector<SE3<T>>& poses) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (poses.size() != count) {
                throw std::invalid_argument("Body pose output has an incorrect size");
            }
#endif
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!body_poses_valid_) {
                throw std::logic_error("No batched body poses have been computed");
            }
#endif
            detail::check(
                cudaMemcpy(poses.data(), pose_, count * sizeof(SE3<T>), cudaMemcpyDeviceToHost),
                "cudaMemcpy body poses D2H");
            to_robot_major(poses, static_cast<std::size_t>(model_.njoints), batch_size_);
        }

        // Host output is robot-major: poses[environment * num_frames + frame].
        void download_frame_poses(std::vector<SE3<T>>& poses) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.nframes) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (poses.size() != count) {
                throw std::invalid_argument("Frame pose output has an incorrect size");
            }
#endif
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!frame_poses_valid_) {
                throw std::logic_error("No batched frame poses have been computed");
            }
#endif
            detail::check(cudaMemcpy(poses.data(), frame_pose_, count * sizeof(SE3<T>),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy frame poses D2H");
            to_robot_major(poses, static_cast<std::size_t>(model_.nframes), batch_size_);
        }

        // Host output is robot-major, each robot's Jacobian column-major:
        // output[(environment * nv + column) * 6 + row].
        void download_jacobian(std::vector<T>& output) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != static_cast<std::size_t>(6) * model_.nv * batch_size_) {
                throw std::invalid_argument("Jacobian output has an incorrect size");
            }
#endif
            download_jacobian(output.data());
        }

        // The same into host memory of batch * 6 * nv values.
        void download_jacobian(T* output) const
        {
            const std::size_t count = static_cast<std::size_t>(6) * model_.nv * batch_size_;
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!jacobian_valid_) {
                throw std::logic_error("No batched Jacobian has been computed");
            }
#endif
            detail::check(cudaMemcpy(output, jacobian_, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy Jacobian D2H");
        }

        // Center-of-mass results, robot-major. Vectors: output[environment * 3 + component];
        // Jacobians (3 x nv, column-major): output[(environment * nv + column) * 3 + row].
        void download_center_of_mass(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(com_, 3, com_valid_, output, "center of mass");
        }

        void download_center_of_mass_velocity(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(
                com_velocity_, 3, com_velocity_valid_, output, "center-of-mass velocity");
        }

        void download_center_of_mass_acceleration(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(com_acceleration_, 3, com_acceleration_valid_, output,
                "center-of-mass acceleration");
        }

        void download_center_of_mass_jacobian(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(com_jacobian_, 3 * model_.nv, com_jacobian_valid_,
                output, "center-of-mass Jacobian");
        }

        void download_center_of_mass_jacobian_time_derivative(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(com_jacobian_derivative_, 3 * model_.nv,
                com_jacobian_derivative_valid_, output, "center-of-mass Jacobian derivative");
        }

        // Time derivative of the last body/frame Jacobian: output[(environment * nv + column) * 6 +
        // row], like download_jacobian.
        void download_jacobian_time_derivative(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(jacobian_derivative_, 6 * model_.nv,
                jacobian_derivative_valid_, output, "Jacobian time derivative");
        }

        // The same five into host memory of the sizes above (batch * 3 values for the vectors,
        // batch * 3 * nv or batch * 6 * nv for the Jacobians).
        void download_center_of_mass(T* output) const
        {
            download_center_of_mass_buffer(com_, 3, com_valid_, output, "center of mass");
        }

        void download_center_of_mass_velocity(T* output) const
        {
            download_center_of_mass_buffer(
                com_velocity_, 3, com_velocity_valid_, output, "center-of-mass velocity");
        }

        void download_center_of_mass_acceleration(T* output) const
        {
            download_center_of_mass_buffer(com_acceleration_, 3, com_acceleration_valid_, output,
                "center-of-mass acceleration");
        }

        void download_center_of_mass_jacobian(T* output) const
        {
            download_center_of_mass_buffer(com_jacobian_, 3 * model_.nv, com_jacobian_valid_,
                output, "center-of-mass Jacobian");
        }

        void download_center_of_mass_jacobian_time_derivative(T* output) const
        {
            download_center_of_mass_buffer(com_jacobian_derivative_, 3 * model_.nv,
                com_jacobian_derivative_valid_, output, "center-of-mass Jacobian derivative");
        }

        void download_jacobian_time_derivative(T* output) const
        {
            download_center_of_mass_buffer(jacobian_derivative_, 6 * model_.nv,
                jacobian_derivative_valid_, output, "Jacobian time derivative");
        }

        // Host output is robot-major, each robot's matrix row-major:
        // output[(environment * nv + row) * nv + column].
        void download_mass_matrix(std::vector<T>& output) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_) {
                throw std::invalid_argument("Mass matrix output has an incorrect size");
            }
#endif
            download_mass_matrix(output.data());
        }

        // The same into host memory of batch * nv * nv values.
        void download_mass_matrix(T* output) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_;
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!mass_matrix_valid_) {
                throw std::logic_error("No batched mass matrix has been computed");
            }
#endif
            detail::check(
                cudaMemcpy(output, mass_matrix_, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy mass matrix D2H");
        }

        void download_matrix(
            std::vector<T>& output, const T* source, bool valid, const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != matrix_count()) {
                throw std::invalid_argument(std::string(label) + " output has an incorrect size");
            }
#endif
            download_matrix(output.data(), source, valid, label);
        }

        void download_matrix(T* output, const T* source, bool valid, const char* label) const
        {
            const std::size_t count = matrix_count();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (count != 0 && !valid) {
                throw std::logic_error(std::string("No batched ") + label + " has been computed");
            }
#else
            (void)valid;
            (void)label;
#endif
            if (count == 0) {
                return;
            }
            detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy derivative D2H");
        }

        void upload_state(const articulus::BatchState<T>& state)
        {
            validate_state(state);
            detail::copy_to_device(q_, state.q.data(), state.q.size());
            detail::copy_to_device(v_device_, state.v.data(), state.v.size());
            detail::copy_to_device(a_device_, state.a.data(), state.a.size());
            invalidate_computed_state();
        }

        // One state array from host memory, robot-major ((batch, nq) for q, (batch, nv) for v, a
        // and tau): an algorithm that reads only some of them uploads only those (CRBA and the
        // kinematics only q). Uploading q, v or a invalidates the computed state, as upload_state
        // does; tau only the accelerations, as upload_tau does.
        void upload_q(const T* values)
        {
            detail::copy_to_device(q_, values, static_cast<std::size_t>(model_.nq) * batch_size_);
            invalidate_computed_state();
        }

        void upload_v(const T* values)
        {
            detail::copy_to_device(
                v_device_, values, static_cast<std::size_t>(model_.nv) * batch_size_);
            invalidate_computed_state();
        }

        void upload_a(const T* values)
        {
            detail::copy_to_device(
                a_device_, values, static_cast<std::size_t>(model_.nv) * batch_size_);
            invalidate_computed_state();
        }

        void upload_tau(const T* values)
        {
            detail::copy_to_device(tau_, values, static_cast<std::size_t>(model_.nv) * batch_size_);
            generalized_accelerations_valid_ = false;
        }

        void download_state(articulus::BatchState<T>& state) const
        {
            validate_state(state);
            if (state.q.empty() && state.v.empty() && state.a.empty() && state.tau.empty()) {
                return;
            }
            detail::check(
                cudaMemcpy(state.q.data(), q_, state.q.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy q D2H");
            detail::check(cudaMemcpy(state.v.data(), v_device_, state.v.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy v D2H");
            detail::check(cudaMemcpy(state.a.data(), a_device_, state.a.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy a D2H");
            detail::check(cudaMemcpy(state.tau.data(), tau_, state.tau.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy tau D2H");
        }

        void download_tau(articulus::BatchState<T>& state) const
        {
            validate_state(state);
            if (state.tau.empty()) {
                return;
            }
            detail::check(cudaMemcpy(state.tau.data(), tau_, state.tau.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy D2H");
        }

        void upload_tau(const articulus::BatchState<T>& state)
        {
            validate_state(state);
            detail::copy_to_device(tau_, state.tau.data(), state.tau.size());
            generalized_accelerations_valid_ = false;
        }

        void download_accelerations(articulus::BatchState<T>& state) const
        {
            validate_state(state);
            if (state.a.empty()) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!generalized_accelerations_valid_) {
                throw std::logic_error("No batched generalized accelerations have been computed");
            }
#endif
            detail::check(cudaMemcpy(state.a.data(), a_device_, state.a.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy accelerations D2H");
        }

        // The same two downloads into host memory of (batch, nv), robot-major.
        void download_tau(T* output) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            if (count == 0) {
                return;
            }
            detail::check(cudaMemcpy(output, tau_, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy D2H");
        }

        void download_accelerations(T* output) const
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!generalized_accelerations_valid_) {
                throw std::logic_error("No batched generalized accelerations have been computed");
            }
#endif
            detail::check(cudaMemcpy(output, a_device_, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy accelerations D2H");
        }

        // Host output is robot-major: values[environment * num_bodies + body].
        // Workspace motion is local by default. LocalWorldAligned converts the axes while
        // retaining the body's origin; World also moves the reference point to the world origin,
        // matching the CPU ReferenceFrame API.
        void download_body_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(v_, output, reference, "body velocities");
        }

        void download_body_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(a_, output, reference, "body accelerations");
        }

        // Host output is robot-major: values[environment * num_frames + frame].
        void download_frame_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(frame_v_, output, reference, "frame velocities");
        }

        void download_frame_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(frame_a_, output, reference, "frame accelerations");
        }

        // Host output contains the selected frame for each environment.
        // Unlike the all-frame download, this copies only one frame from the
        // device. World-frame conversion additionally copies the poses of the
        // selected frame's parent body.
        void download_frame_velocity(int frame, std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_target_frame_motion(
                frame_v_, frame, output, reference, "frame velocity", false);
        }

        void download_frame_acceleration(int frame, std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_target_frame_motion(
                frame_a_, frame, output, reference, "frame acceleration", true);
        }

    private:
        ModelView<T> model_ { };
        const DeviceModel<T>* model_owner_ { };
        int batch_size_ { };
        std::vector<FrameModelView<T>> frame_descriptors_;
        mutable std::vector<SE3<T>> host_pose_scratch_;
        LaunchConfig launch_config_ { };
        int automatic_forward_kinematics_threads_ { };
        int automatic_update_frames_threads_ { };
        int automatic_jacobian_threads_ { };
        int automatic_target_jacobian_threads_ { };
        int automatic_joint_jacobian_rates_threads_ { };
        int automatic_frame_velocity_threads_ { };
        int automatic_frame_acceleration_threads_ { };
        int automatic_body_jacobian_jvp_threads_ { };
        int automatic_body_jacobian_vjp_threads_ { };
        int automatic_center_of_mass_threads_ { };
        int automatic_center_of_mass_jacobian_threads_ { };
        int automatic_center_of_mass_vjp_threads_ { };
        int automatic_center_of_mass_jacobian_jvp_threads_ { };
        int automatic_center_of_mass_jacobian_vjp_threads_ { };
        int automatic_nonlinear_effects_threads_ { };
        int automatic_nonlinear_effects_jvp_threads_ { };
        int automatic_nonlinear_effects_vjp_threads_ { };
        // contact_jacobian, J_c^T lambda and the contact accelerations, with their JVPs and VJPs.
        int automatic_contact_threads_[7] { };
        int automatic_dynamics_product_extra_threads_[16] { };
        int automatic_coriolis_matvec_threads_ { };
        int automatic_coriolis_transpose_matvec_threads_ { };
        int automatic_coriolis_matvec_jvp_threads_ { };
        int automatic_coriolis_transpose_matvec_jvp_threads_ { };
        int automatic_coriolis_matvec_vjp_threads_ { };
        int automatic_centroidal_momentum_threads_ { };
        int automatic_centroidal_momentum_jvp_threads_ { };
        int automatic_centroidal_momentum_vjp_threads_ { };
        int automatic_centroidal_momentum_keep_center_threads_ { };
        int automatic_centroidal_momentum_vjp_from_center_threads_ { };
        int automatic_centroidal_map_transpose_matvec_threads_ { };
        int automatic_centroidal_map_transpose_matvec_jvp_threads_ { };
        int automatic_centroidal_momentum_time_variation_threads_ { };
        int automatic_centroidal_momentum_time_variation_jvp_threads_ { };
        int automatic_centroidal_momentum_time_variation_vjp_threads_ { };
        int automatic_centroidal_map_rate_transpose_matvec_threads_ { };
        int automatic_centroidal_map_rate_matvec_jvp_threads_ { };
        int automatic_centroidal_map_rate_matvec_vjp_threads_ { };
        int automatic_centroidal_map_rate_transpose_matvec_jvp_threads_ { };
        int automatic_coriolis_matrix_threads_ { };
        int compute_capability_ { -1 };
        int automatic_centroidal_map_threads_ { };
        int automatic_centroidal_dynamics_derivatives_threads_ { };
        int automatic_dense_jvp_threads_ { };
        int automatic_dense_vjp_threads_ { };
        int automatic_generalized_gravity_threads_ { };
        int automatic_generalized_gravity_jvp_threads_ { };
        int automatic_generalized_gravity_vjp_threads_ { };
        int automatic_potential_energy_threads_ { };
        int automatic_kinetic_energy_threads_ { };
        int automatic_jacobian_time_derivative_threads_ { };
        int automatic_velocity_derivatives_threads_ { };
        int automatic_rnea_threads_ { };
        int automatic_forward_velocities_threads_ { };
        int automatic_update_frame_velocities_threads_ { };
        int automatic_forward_accelerations_threads_ { };
        int automatic_update_frame_accelerations_threads_ { };
        int automatic_aba_threads_ { };
        int automatic_aba_shared_threads_ { };
        // Robots per block of the block-scratch ABA/JVP/VJP launches (0: workspace kernels), -1
        // until the first launch decides (src/cuda/detail/block_scratch.hpp). ABA's, indexed by
        // whether the inertias are shared: each kernel instantiation raises its own shared memory
        // limit, so a cached count is valid only for the kernel it was decided with.
        int block_scratch_aba_robots_[2] { -1, -1 };
        int block_scratch_aba_jvp_robots_ { -1 };
        int block_scratch_aba_vjp_robots_ { -1 };
        // One cache per kernel instantiation: their register use, and so their best block size,
        // differ (the staged CRBA, the derivatives at rest, the factor kernels' shared variant).
        int automatic_crba_threads_ { };
        int automatic_crba_staged_threads_ { };
        int automatic_configuration_integrate_threads_ { };
        // The step kernels (src/cuda/step.cu): update, its tangent and cotangent, and the finish.
        int automatic_step_threads_[4] { };
        // The kept-factor ABA and its VJP (algorithm/cuda/detail/aba_factors.hpp), and their
        // block-scratch robots per block (as block_scratch_aba_robots_, [kernel][shared]).
        int automatic_aba_factor_threads_[2][2] { }; // [forward, VJP][per-robot, shared]
        int block_scratch_aba_factor_robots_[2][2] { { -1, -1 }, { -1, -1 } };
        // The kept-state RNEA and its VJP (algorithm/cuda/detail/rnea_state.hpp).
        int automatic_rnea_state_threads_[8] { };
        // The kept-factor inverse_mass_matvec and its VJP (algorithm/cuda/detail/aba_factors.hpp).
        int automatic_inverse_mass_factor_threads_[2] { };
        // The configuration derivative kernels (src/cuda/configuration_derivatives.cu): the JVP,
        // VJP and dense Jacobians of integrate, difference and interpolate.
        int automatic_configuration_derivative_threads_[9] { };
        int automatic_configuration_interpolate_threads_ { };
        int automatic_configuration_difference_threads_ { };
        int automatic_configuration_distance_threads_ { };
        int automatic_configuration_zero_threads_ { };
        int automatic_configuration_neutral_threads_ { };
        int automatic_configuration_random_threads_ { };
        int automatic_configuration_valid_threads_ { };
        // Whether each array, by BatchArray, is bound to caller memory, and the batch's own
        // allocation of each bound one (null for zero-size storage, so not the binding's flag).
        std::array<bool, static_cast<std::size_t>(BatchArray::contact_force_bar) + 1> bound_ { };
        // Whether each bound array was present (presence_flag) before its binding.
        std::array<bool, static_cast<std::size_t>(BatchArray::contact_force_bar) + 1>
            own_presence_ { };
        detail::DeviceBuffer<T> q_;
        detail::DeviceBuffer<T> v_device_;
        detail::DeviceBuffer<T> a_device_;
        detail::DeviceBuffer<T> tau_;
        detail::DeviceBuffer<SpatialTransform<T>> Xup_;
        detail::DeviceBuffer<SpatialMotion<T>> v_;
        detail::DeviceBuffer<SpatialMotion<T>> a_;
        detail::DeviceBuffer<SpatialMotion<T>> c_;
        detail::DeviceBuffer<SpatialForce<T>> f_;
        detail::DeviceBuffer<SE3<T>> pose_;
        detail::DeviceBuffer<SpatialMotion<T>> frame_v_;
        detail::DeviceBuffer<SpatialMotion<T>> frame_a_;
        detail::DeviceBuffer<SpatialMatrix6<T>> articulated_inertia_;
        detail::DeviceBuffer<SpatialForce<T>> articulated_U_;
        detail::DeviceBuffer<SpatialForce<T>> articulated_bias_;
        detail::DeviceBuffer<T> articulated_D_factor_;
        detail::DeviceBuffer<T> articulated_D_inverse_scalar_;
        detail::DeviceBuffer<T> articulated_u_;
        detail::DeviceBuffer<SpatialInertia<T>> crba_composite_inertia_;
        detail::DeviceBuffer<T> external_forces_;
        detail::DeviceBuffer<CompactInertia<T>> robot_inertia_;
        detail::DeviceBuffer<T> robot_joint_inertia_tolerance_;
        // Model::joint_inertia_tolerance_geometry, for the device-side inertia uploads.
        detail::DeviceBuffer<T> tolerance_geometry_;
        detail::DeviceBuffer<Vec3<T>> robot_gravity_;
        struct SupportList
        {
            detail::DeviceBuffer<int> device;
            int count;
        };
        std::map<std::vector<int>, SupportList> frame_lists_;
        int frame_support_count_ { };
        std::map<int, SupportList> body_supports_;
        std::map<std::vector<int>, SupportList> body_lists_;
        int body_support_count_ { };
        detail::DeviceBuffer<T> robot_armature_;
        detail::DeviceBuffer<T> robot_damping_;
        detail::DeviceBuffer<T> robot_friction_;
        detail::DeviceBuffer<T> robot_friction_velocity_;
        bool has_external_forces_ { false };
        detail::DeviceBuffer<SE3<T>> frame_pose_;
        detail::DeviceBuffer<SpatialMotion<T>> joint_jacobian_;
        detail::DeviceBuffer<SpatialMotion<T>> joint_jacobian_rate_;
        detail::DeviceBuffer<T> jacobian_;
        // Time derivative of the last body/frame Jacobian, 6 x nv, like jacobian_.
        detail::DeviceBuffer<T> jacobian_derivative_;
        // Center of mass (allocated on first use), robot-major: vectors out[environment * 3 +
        // component]; the 3 x nv Jacobians column-major, out[(environment * nv + column) * 3 +
        // row].
        detail::DeviceBuffer<T> com_subtree_mass_;
        detail::DeviceBuffer<Vec3<T>> com_subtree_moment_;
        detail::DeviceBuffer<Vec3<T>> com_subtree_moment_rate_;
        detail::DeviceBuffer<T> com_;
        detail::DeviceBuffer<T> com_velocity_;
        detail::DeviceBuffer<T> com_acceleration_;
        detail::DeviceBuffer<T> com_jacobian_;
        detail::DeviceBuffer<T> com_jacobian_derivative_;
        detail::DeviceBuffer<T> mass_matrix_;
        // Analytical-derivative scratch and outputs (allocated on first use).
        detail::DeviceBuffer<SpatialTransform<T>> world_transform_;
        detail::DeviceBuffer<SpatialMotion<T>> world_subspace_;
        detail::DeviceBuffer<SpatialForce<T>> subtree_force_;
        detail::DeviceBuffer<SpatialForce<T>> minv_fcrb_;
        detail::DeviceBuffer<SpatialForce<T>> minv_u_;
        detail::DeviceBuffer<SpatialForce<T>> minv_udinv_;
        detail::DeviceBuffer<SpatialMotion<T>> world_v_;
        detail::DeviceBuffer<SpatialMotion<T>> world_a_;
        detail::DeviceBuffer<SpatialMatrix6<T>> inertia6_;
        // The dense JVPs and VJPs (ensure_dense_derivative_storage): tangent composites, and two
        // 6 x nv arrays per robot for a mimic model's tree layout.
        detail::DeviceBuffer<SpatialMatrix6<T>> tangent_inertia6_;
        detail::DeviceBuffer<SpatialMatrix6<T>> tangent_coriolis6_;
        detail::DeviceBuffer<T> dense_frames_;
        detail::DeviceBuffer<SpatialMatrix6<T>> coriolis6_;
        detail::DeviceBuffer<SpatialMotion<T>> coord_c0_;
        detail::DeviceBuffer<SpatialMotion<T>> coord_dv_;
        detail::DeviceBuffer<SpatialMotion<T>> coord_e_;
        detail::DeviceBuffer<T> minv_;
        detail::DeviceBuffer<SpatialForce<T>> mimic_force_;
        detail::DeviceBuffer<T> mimic_scalar_;
        std::unique_ptr<Batch> tree_batch_;
        // tangent_batch(): `tangent_batch_count_` rows per robot.
        std::unique_ptr<Batch> tangent_batch_;
        int tangent_batch_count_ { };
        detail::DeviceBuffer<T> tangent_state_scratch_;
        std::size_t tangent_state_capacity_ { };
        detail::DeviceBuffer<T> tangent_factor_scratch_;
        std::size_t tangent_factor_capacity_ { };
        detail::DeviceBuffer<T> tangent_row_scratch_;
        std::size_t tangent_row_capacity_ { };
        detail::DeviceBuffer<T> dtau_dq_;
        detail::DeviceBuffer<T> dtau_dv_;
        detail::DeviceBuffer<T> ddq_dq_;
        detail::DeviceBuffer<T> ddq_dv_;
        // One nv x nv matrix per robot of coordinate-major staging for the dense derivative
        // kernels (src/cuda/detail/staged_matrices.hpp).
        detail::DeviceBuffer<T> matrix_stage_;
        // JVP tangent scratch (allocated on first use): one spatial quantity per body,
        // like v_/a_/f_ above.
        detail::DeviceBuffer<SpatialMotion<T>> jvp_tangent_velocity_;
        detail::DeviceBuffer<SpatialMotion<T>> jvp_tangent_acceleration_;
        detail::DeviceBuffer<SpatialForce<T>> jvp_tangent_force_;
        // JVP tangent inputs (allocated together on first use). da_ doubles as
        // mass_matvec's input direction x; dtau_ doubles as inverse_mass_matvec's x.
        detail::DeviceBuffer<T> dq_;
        detail::DeviceBuffer<T> dv_;
        detail::DeviceBuffer<T> da_;
        detail::DeviceBuffer<T> dtau_;
        detail::DeviceBuffer<T> external_force_tangent_;
        bool has_external_force_tangent_ { false };
        // The attached contact set (upload_contacts): its host arrays, kept for the tree batch,
        // and their device copies; the forces, their tangents and the VJPs' cotangents,
        // robot * force_dimension + entry; and the per-body scratch, allocated with the first set.
        int contact_count_ { };
        int contact_dimension_ { };
        // What the contact arrays hold room for: the largest set since the last reallocation.
        int contact_capacity_count_ { };
        detail::DeviceBuffer<T> staging_;
        std::array<detail::DeviceBuffer<T>, scratch_slots> scratch_;
        std::array<std::size_t, scratch_slots> scratch_capacity_ { };
        int contact_capacity_dimension_ { };
        std::vector<std::int32_t> contact_host_index_;
        std::vector<std::uint8_t> contact_host_flags_;
        std::vector<SpatialTransform<T>> contact_host_placement_;
        detail::DeviceBuffer<std::int32_t> contact_index_;
        detail::DeviceBuffer<std::uint8_t> contact_flags_;
        detail::DeviceBuffer<SpatialTransform<T>> contact_placement_;
        // contact_view() in device memory, for BatchWorkspaceView::contact_set_device.
        detail::DeviceBuffer<ContactSetView<T>> contact_view_device_;
        detail::DeviceBuffer<T> contact_forces_;
        detail::DeviceBuffer<T> contact_force_tangent_;
        bool has_contact_force_tangent_ { false };
        detail::DeviceBuffer<T> contact_force_bar_;
        detail::DeviceBuffer<SpatialForce<T>> contact_wrench_;
        detail::DeviceBuffer<SpatialForce<T>> contact_tangent_;
        detail::DeviceBuffer<SpatialMotion<T>> contact_motion_;
        // The constrained dynamics' scratch (ensure_constraint_storage): its frame forces, bases
        // and offsets, and in one array the step, base, coordinate vectors, contact values and
        // residuals; and the dense scratch (ensure_constraint_dense_storage).
        int constraint_count_ { };
        int constraint_dimension_ { };
        detail::DeviceBuffer<SpatialForce<T>> constraint_force_;
        detail::DeviceBuffer<SpatialForce<T>> constraint_base_force_;
        detail::DeviceBuffer<SpatialMotion<T>> constraint_offset_;
        detail::DeviceBuffer<T> constraint_scalars_;
        detail::DeviceBuffer<int>
            constraint_iterations_; // batch_size_ + 1: the last is a flag of the VJPs
        detail::DeviceBuffer<T> constraint_dense_;
        std::size_t constraint_dense_size_ { };
        // Batch-layout matrices of the direct solver and the dense derivatives
        // (ensure_constraint_matrices_storage), and the kernels' thread counts.
        detail::DeviceBuffer<T> constraint_matrices_;
        std::size_t constraint_matrices_size_ { };
        int automatic_constraint_threads_[32] { };
        // JVP outputs (each allocated independently on first use, nv x batch).
        detail::DeviceBuffer<T> rnea_jvp_dtau_;
        detail::DeviceBuffer<T> mass_matvec_Mx_;
        detail::DeviceBuffer<T> aba_jvp_da_;
        detail::DeviceBuffer<T> inverse_mass_matvec_z_;
        // VJP cotangent scratch (allocated on first use): one spatial quantity per
        // body, like jvp_tangent_*_ above. aba_vjp()'s own matrix-free mass solve
        // reuses jvp_tangent_force_/jvp_tangent_acceleration_ (same scratch role
        // aba_jvp()'s identical solve already plays them), not a separate buffer.
        detail::DeviceBuffer<SpatialForce<T>> vjp_velocity_cotangent_;
        detail::DeviceBuffer<SpatialForce<T>> vjp_acceleration_cotangent_;
        detail::DeviceBuffer<SpatialMotion<T>> vjp_force_cotangent_;
        // VJP cotangent inputs (allocated together on first use).
        detail::DeviceBuffer<T> vjp_tau_bar_;
        detail::DeviceBuffer<T> vjp_a_bar_;
        // VJP outputs (each allocated independently on first use, nv x batch).
        detail::DeviceBuffer<T> rnea_vjp_q_bar_;
        detail::DeviceBuffer<T> rnea_vjp_v_bar_;
        detail::DeviceBuffer<T> rnea_vjp_a_bar_;
        detail::DeviceBuffer<T> aba_vjp_tau_bar_;
        detail::DeviceBuffer<T> aba_vjp_q_bar_;
        detail::DeviceBuffer<T> aba_vjp_v_bar_;
        detail::DeviceBuffer<T> vjp_discard_;
        // mass_matvec_vjp()/inverse_mass_matvec_vjp() scratch and I/O, allocated together on first
        // use (nv x batch each). inverse_mass_matvec_vjp_zero_v_ is a persistent zero buffer (never
        // written again after allocation): mass_matvec_vjp has no v of its own, but its
        // internal rnea() primal pass still dereferences a real v pointer.
        // inverse_mass_matvec_vjp_y_bar_ is shared by both entry points (same role: a cotangent on
        // the respective function's own nv output).
        // inverse_mass_matvec_vjp_tau0_ takes the M z that inverse_mass_matvec_vjp's internal
        // mass_matvec_vjp computes and discards.
        detail::DeviceBuffer<T> inverse_mass_matvec_vjp_zero_v_;
        detail::DeviceBuffer<T> inverse_mass_matvec_vjp_y_bar_;
        detail::DeviceBuffer<T> mass_matvec_vjp_q_bar_;
        detail::DeviceBuffer<T> mass_matvec_vjp_x_bar_;
        detail::DeviceBuffer<T> inverse_mass_matvec_vjp_q_bar_;
        detail::DeviceBuffer<T> inverse_mass_matvec_vjp_x_bar_;
        detail::DeviceBuffer<T> inverse_mass_matvec_vjp_tau0_;
        int automatic_mass_matvec_vjp_threads_ { };
        int automatic_inverse_mass_matvec_vjp_threads_ { };
        bool minv_valid_ { false };
        bool rnea_derivatives_valid_ { false };
        bool aba_derivatives_valid_ { false };
        int automatic_rnea_derivatives_threads_ { };
        int automatic_rnea_derivatives_mass_threads_ { };
        int automatic_rnea_derivatives_at_rest_threads_ { };
        int automatic_inverse_mass_matrix_threads_ { };
        int automatic_aba_derivatives_threads_ { };
        int automatic_rnea_jvp_threads_ { };
        int automatic_mass_matvec_threads_ { };
        int automatic_aba_jvp_threads_ { };
        int automatic_inverse_mass_matvec_threads_ { };
        int automatic_rnea_vjp_threads_ { };
        int automatic_frame_kinematics_threads_ { };
        int automatic_body_states_threads_ { };
        int automatic_frame_kinematics_jvp_threads_ { };
        int automatic_frame_kinematics_vjp_threads_ { };
        int automatic_frame_jacobian_jvp_threads_ { };
        int automatic_frame_jacobian_vjp_threads_ { };
        int automatic_aba_vjp_threads_ { };
        bool mass_matrix_valid_ { false };
        bool body_poses_valid_ { false };
        bool frame_poses_valid_ { false };
        bool body_velocities_valid_ { false };
        bool frame_velocities_valid_ { false };
        bool body_accelerations_valid_ { false };
        bool frame_accelerations_valid_ { false };
        bool frame_velocity_target_valid_ { false };
        int frame_velocity_target_ { -1 };
        bool frame_acceleration_target_valid_ { false };
        int frame_acceleration_target_ { -1 };
        bool generalized_accelerations_valid_ { false };
        bool jacobian_valid_ { false };
        bool jacobians_valid_ { false };
        bool jacobian_rates_valid_ { false };
        bool jacobian_derivative_valid_ { false };
        bool com_valid_ { false };
        bool com_velocity_valid_ { false };
        bool com_acceleration_valid_ { false };
        bool com_jacobian_valid_ { false };
        bool com_jacobian_derivative_valid_ { false };

        static int checked_batch_size(int value)
        {
            if (value < 0) {
                throw std::invalid_argument("CUDA batch size cannot be negative");
            }
            return value;
        }

        void validate_state(const articulus::BatchState<T>& state) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            state.validate();
            if (state.batch_size != batch_size_) {
                throw std::invalid_argument("CUDA batch size does not match BatchState");
            }
            if (state.nq != model_.nq || state.nv != model_.nv) {
                throw std::invalid_argument("CUDA batch state dimensions do not match DeviceModel");
            }
#else
            (void)state;
#endif
        }

        void ensure_frame_pose_storage()
        {
            if (frame_pose_ == nullptr) {
                frame_pose_ = detail::allocate_buffer<SE3<T>>(
                    static_cast<std::size_t>(model_.nframes) * batch_size_);
            }
        }

        // The batch of the tree layout has the same bodies, so it reads these arrays instead of
        // holding its own copies.
        void share_parameters_with_tree_batch()
        {
            if (tree_batch_ != nullptr) {
                tree_batch_->model_.compact_inertia = model_.compact_inertia;
                tree_batch_->model_.joint_inertia_tolerance = model_.joint_inertia_tolerance;
                tree_batch_->model_.inertia_stride = model_.inertia_stride;
                tree_batch_->model_.robot_gravity = model_.robot_gravity;
                tree_batch_->invalidate_computed_state();
            }
        }

        void check_robots(const std::vector<int>& robots) const
        {
            std::vector<bool> seen(static_cast<std::size_t>(batch_size_));
            for (const int robot : robots) {
                if (robot < 0 || robot >= batch_size_) {
                    throw std::invalid_argument("CUDA robot index is out of range");
                }
                if (seen[static_cast<std::size_t>(robot)]) {
                    throw std::invalid_argument("CUDA robot index is repeated");
                }
                seen[static_cast<std::size_t>(robot)] = true;
            }
        }

        // The values and robot indices of a partial upload, sent to the device in one transfer
        // and then copied into place on the device.
        class RobotStaging
        {
        public:
            struct Target
            {
                T* destination;
                std::size_t words;
            };

            // `words` numbers per robot, over all the targets of `scatter`.
            RobotStaging(const std::vector<int>& robots, std::size_t words) :
                robots_(robots),
                value_count_(robots.size() * words),
                host_(value_count_ + (robots.size() * sizeof(int) + sizeof(T) - 1) / sizeof(T))
            {
                if (!robots.empty()) {
                    std::memcpy(
                        host_.data() + value_count_, robots.data(), robots.size() * sizeof(int));
                }
            }

            T* values() { return host_.data(); }

            // `device` is the batch's staging buffer (staging_device), room for any upload.
            void scatter(T* device, std::initializer_list<Target> targets)
            {
                if (robots_.empty()) {
                    return;
                }
                detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
                detail::copy_to_device(device, host_.data(), host_.size());
                const int* device_robots = reinterpret_cast<const int*>(device + value_count_);
                const T* source = device;
                for (const Target& target : targets) {
                    detail::scatter_robot_words(target.destination, source, device_robots,
                        static_cast<int>(robots_.size()), static_cast<int>(target.words));
                    source += robots_.size() * target.words;
                }
                detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            }

        private:
            const std::vector<int>& robots_;
            std::size_t value_count_;
            std::vector<T> host_;
        };

        // The staging buffer of the per-robot uploads, allocated at the first one with room for the
        // largest any upload needs (every robot's inertias and tolerances, gravity, or two joint
        // arrays) and the robot indices, so that no upload allocates again.
        T* staging_device()
        {
            if (staging_ == nullptr) {
                const std::size_t batch = static_cast<std::size_t>(batch_size_);
                const std::size_t words = std::max({ static_cast<std::size_t>(model_.njoints) * 11,
                    std::size_t { 3 }, static_cast<std::size_t>(model_.nv) * 2 });
                staging_ = detail::allocate_buffer<T>(
                    batch * words + (batch * sizeof(int) + sizeof(T) - 1) / sizeof(T));
            }
            return staging_;
        }

        // First per-robot upload: every robot starts from the model's values.
        void ensure_inertia_overrides()
        {
            if (robot_inertia_ != nullptr) {
                return;
            }
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            const std::size_t entries = bodies * batch_size_;
            const Model<T>& host = model_owner_->host_model();
            const ModelView<T> view = host.view();
            const std::vector<CompactInertia<T>> compact
                = detail::compact_inertias(view.inertia, bodies);
            std::vector<CompactInertia<T>> inertias(entries);
            std::vector<T> tolerances(entries);
            for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
                std::copy_n(compact.begin(), bodies, inertias.begin() + robot * bodies);
                std::copy_n(
                    view.joint_inertia_tolerance, bodies, tolerances.begin() + robot * bodies);
            }
            robot_inertia_ = detail::allocate_buffer<CompactInertia<T>>(entries);
            robot_joint_inertia_tolerance_ = detail::allocate_buffer<T>(entries);
            detail::copy_to_device(robot_inertia_, inertias.data(), entries);
            detail::copy_to_device(robot_joint_inertia_tolerance_, tolerances.data(), entries);
            if (tolerance_geometry_ == nullptr) {
                const std::vector<T> geometry = host.joint_inertia_tolerance_geometry();
                tolerance_geometry_ = detail::allocate_buffer<T>(geometry.size());
                detail::copy_to_device(tolerance_geometry_, geometry.data(), geometry.size());
            }
            model_.compact_inertia = robot_inertia_;
            model_.joint_inertia_tolerance = robot_joint_inertia_tolerance_;
            model_.inertia_stride = bodies;
            share_parameters_with_tree_batch();
        }

        std::size_t joint_value_arrays() const
        {
            return static_cast<std::size_t>(robot_armature_ != nullptr)
                + static_cast<std::size_t>(robot_damping_ != nullptr)
                + static_cast<std::size_t>(robot_friction_ != nullptr)
                + static_cast<std::size_t>(robot_friction_velocity_ != nullptr);
        }

        std::vector<int> all_robots() const
        {
            std::vector<int> robots(static_cast<std::size_t>(batch_size_));
            for (int robot = 0; robot < batch_size_; ++robot) {
                robots[static_cast<std::size_t>(robot)] = robot;
            }
            return robots;
        }

        struct JointValues
        {
            const std::vector<T>* values;
            bool positive;
            const char* name;
            T unset;
            detail::DeviceBuffer<T>* robot_array;
            const T** view;
            const T* shared;
        };

        // The first upload starts every robot from the model's values, or from `unset` when the
        // model has none. The new values of all `arrays` then go to the device in one transfer.
        void upload_joint_values(const std::vector<int>& robots,
            std::initializer_list<JointValues> arrays, std::size_t& stride)
        {
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            for (const JointValues& array : arrays) {
                if (array.values->size() != nv * robots.size()) {
                    throw std::invalid_argument(std::string("CUDA joint ") + array.name
                        + " needs one entry per velocity coordinate and robot");
                }
                for (std::size_t i = 0; i < nv * robots.size(); ++i) {
                    const T value = (*array.values)[i];
                    if (!std::isfinite(value) || value < T(0)
                        || (array.positive && value == T(0))) {
                        throw std::invalid_argument(
                            std::string("CUDA joint ") + array.name + " has an invalid value");
                    }
                }
            }
            check_robots(robots);
            if (nv == 0 || robots.empty()) {
                return;
            }
            ensure_joint_values(arrays, stride);
            RobotStaging staging(robots, nv * arrays.size());
            T* staged = staging.values();
            for (const JointValues& array : arrays) {
                for (std::size_t i = 0; i < robots.size(); ++i) {
                    for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                        staged[i * nv + coordinate] = (*array.values)[i * nv + coordinate];
                    }
                }
                staged += robots.size() * nv;
            }
            if (arrays.size() == 1) {
                staging.scatter(staging_device(), { { *arrays.begin()->robot_array, nv } });
            } else {
                staging.scatter(staging_device(),
                    { { *arrays.begin()->robot_array, nv },
                        { *(arrays.begin() + 1)->robot_array, nv } });
            }
            invalidate_computed_state();
        }

        // The first upload of each of `arrays` starts every robot from the model's values, or from
        // `unset` when the model has none.
        void ensure_joint_values(std::initializer_list<JointValues> arrays, std::size_t& stride)
        {
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            for (const JointValues& array : arrays) {
                if (*array.robot_array != nullptr) {
                    continue;
                }
                const std::size_t entries = nv * batch_size_;
                *array.robot_array = detail::allocate_buffer<T>(entries);
                std::vector<T> initial(entries, array.unset);
                if (array.shared != nullptr) {
                    const std::vector<T>& model_values = joint_values_of(array.shared);
                    for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_);
                        ++robot) {
                        std::copy(
                            model_values.begin(), model_values.end(), initial.begin() + robot * nv);
                    }
                }
                detail::copy_to_device(*array.robot_array, initial.data(), entries);
                *array.view = *array.robot_array;
            }
            stride = nv;
        }

        // The device-side joint uploads: `sources[k]` holds the rows of `arrays[k]`.
        void upload_joint_values_device(const int* robots, int count,
            std::initializer_list<JointValues> arrays, std::initializer_list<const T*> sources,
            std::size_t& stride, cudaStream_t stream)
        {
            check_device_rows(robots, count);
            if (model_.nv == 0) {
                return;
            }
            ensure_joint_values(arrays, stride);
            const T* const* source = sources.begin();
            for (const JointValues& array : arrays) {
                detail::scatter_robot_rows(array.robot_array->get(), *source++, robots, count,
                    model_.nv, batch_size_, stream);
            }
            invalidate_computed_state();
        }

        void check_device_rows(const int* robots, int count) const
        {
            if (count < 0 || (robots == nullptr && count != batch_size_)) {
                throw std::invalid_argument(
                    "CUDA device-side upload needs one row per robot, or robot indices");
            }
        }

        // The host copy of a device array of the model's.
        const std::vector<T>& joint_values_of(const T* shared) const
        {
            const Model<T>& host = model_owner_->host_model();
            const ModelView<T> view = model_owner_->view();
            return shared == view.armature ? host.armature()
                : shared == view.damping   ? host.damping()
                : shared == view.friction  ? host.friction()
                                           : host.friction_velocity();
        }

        void ensure_gravity_override()
        {
            if (robot_gravity_ != nullptr) {
                return;
            }
            const std::vector<Vec3<T>> nominal(
                static_cast<std::size_t>(batch_size_), model_.gravity);
            robot_gravity_ = detail::allocate_buffer<Vec3<T>>(nominal.size());
            detail::copy_to_device(robot_gravity_, nominal.data(), nominal.size());
            model_.robot_gravity = robot_gravity_;
            share_parameters_with_tree_batch();
        }

        void attach_contact_arrays(int count, int dimension, const std::vector<std::int32_t>& index,
            const std::vector<std::uint8_t>& flags,
            const std::vector<SpatialTransform<T>>& placement)
        {
            detach_contacts();
            if (count == 0) {
                return;
            }
            if (count > contact_capacity_count_) {
                contact_index_.reset();
                contact_flags_.reset();
                contact_placement_.reset();
                // Not dangling, and reallocated next time, if an allocation below throws.
                contact_index_ = nullptr;
                contact_flags_ = nullptr;
                contact_placement_ = nullptr;
                contact_capacity_count_ = 0;
                contact_index_ = detail::allocate_buffer<std::int32_t>(index.size());
                contact_flags_ = detail::allocate_buffer<std::uint8_t>(flags.size());
                contact_placement_ = detail::allocate_buffer<SpatialTransform<T>>(placement.size());
                contact_capacity_count_ = count;
            }
            const std::size_t values = static_cast<std::size_t>(dimension) * batch_size_;
            if (dimension > contact_capacity_dimension_) {
                contact_forces_.reset();
                contact_force_tangent_.reset();
                contact_force_bar_.reset();
                contact_forces_ = nullptr;
                contact_force_tangent_ = nullptr;
                contact_force_bar_ = nullptr;
                contact_capacity_dimension_ = 0;
                contact_forces_ = detail::allocate_buffer<T>(values);
                contact_force_tangent_ = detail::allocate_buffer<T>(values);
                contact_force_bar_ = detail::allocate_buffer<T>(values);
                contact_capacity_dimension_ = dimension;
            }
            contact_count_ = count;
            contact_dimension_ = dimension;
            contact_host_index_ = index;
            contact_host_flags_ = flags;
            contact_host_placement_ = placement;
            detail::copy_to_device(contact_index_, index.data(), index.size());
            detail::copy_to_device(contact_flags_, flags.data(), flags.size());
            detail::copy_to_device(contact_placement_, placement.data(), placement.size());
            if (contact_view_device_ == nullptr) {
                contact_view_device_ = detail::allocate_buffer<ContactSetView<T>>(1);
            }
            const ContactSetView<T> view = contact_view();
            detail::copy_to_device(contact_view_device_, &view, 1);
            for (T* array :
                { contact_forces_.get(), contact_force_tangent_.get(), contact_force_bar_.get() }) {
                detail::check(
                    cudaMemset(array, 0, values * sizeof(T)), "cudaMemset contact values");
            }
            if (contact_wrench_ == nullptr) {
                const std::size_t bodies = static_cast<std::size_t>(model_.njoints) * batch_size_;
                contact_wrench_ = detail::allocate_buffer<SpatialForce<T>>(bodies);
                contact_tangent_ = detail::allocate_buffer<SpatialForce<T>>(bodies);
                contact_motion_ = detail::allocate_buffer<SpatialMotion<T>>(bodies);
            }
            // Forces in world coordinates read the bodies' transforms from the world.
            ensure_world_transform_storage();
            generalized_accelerations_valid_ = false;
        }

        void release_constraint_storage()
        {
            constraint_force_.reset();
            constraint_base_force_.reset();
            constraint_offset_.reset();
            constraint_scalars_.reset();
            constraint_iterations_.reset();
            constraint_force_ = nullptr;
            constraint_base_force_ = nullptr;
            constraint_offset_ = nullptr;
            constraint_scalars_ = nullptr;
            constraint_iterations_ = nullptr;
            constraint_count_ = 0;
            constraint_dimension_ = 0;
        }

        // Every contact-sized array, the constrained dynamics' included, freed; they are allocated
        // again for the next set.
        void free_contact_storage()
        {
            detach_contacts();
            contact_index_.reset();
            contact_flags_.reset();
            contact_placement_.reset();
            contact_forces_.reset();
            contact_force_tangent_.reset();
            contact_force_bar_.reset();
            contact_view_device_.reset();
            contact_index_ = nullptr;
            contact_flags_ = nullptr;
            contact_placement_ = nullptr;
            contact_view_device_ = nullptr;
            contact_forces_ = nullptr;
            contact_force_tangent_ = nullptr;
            contact_force_bar_ = nullptr;
            contact_capacity_count_ = 0;
            contact_capacity_dimension_ = 0;
            for (std::size_t slot = 0; slot < scratch_.size(); ++slot) {
                scratch_[slot].reset();
                scratch_[slot] = nullptr;
                scratch_capacity_[slot] = 0;
            }
            release_constraint_storage();
            constraint_dense_.reset();
            constraint_matrices_.reset();
            constraint_dense_ = nullptr;
            constraint_matrices_ = nullptr;
            constraint_dense_size_ = 0;
            constraint_matrices_size_ = 0;
        }

        // No set attached; the arrays stay for the next one.
        void detach_contacts()
        {
            contact_count_ = 0;
            contact_dimension_ = 0;
            has_contact_force_tangent_ = false;
            contact_host_index_.clear();
            contact_host_flags_.clear();
            contact_host_placement_.clear();
        }

        // nv values per robot, robot-major.
        void require_coordinate_values(const std::vector<T>& values, const char* what) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (values.size() != static_cast<std::size_t>(model_.nv) * batch_size_) {
                throw std::invalid_argument(
                    std::string("CUDA ") + what + " input has an incorrect size");
            }
#else
            (void)values;
            (void)what;
#endif
        }

        void require_contact_values(const std::vector<T>& values, const char* what) const
        {
            if (contact_count_ == 0) {
                throw std::logic_error(std::string("CUDA ") + what + ": no contact set attached");
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (values.size() != static_cast<std::size_t>(contact_dimension_) * batch_size_) {
                throw std::invalid_argument(
                    std::string("CUDA ") + what + " input has an incorrect size");
            }
#else
            (void)values;
#endif
        }

        void ensure_external_force_storage()
        {
            if (external_forces_ == nullptr) {
                external_forces_ = detail::allocate_buffer<T>(
                    static_cast<std::size_t>(6) * model_.njoints * batch_size_);
            }
        }

        const T* external_forces_device() const
        {
            return has_external_forces_ ? external_forces_.get() : nullptr;
        }

        // JVP tangent scratch: one spatial quantity per body, allocated on first use
        // (plain rnea/aba/crba/inverse_mass_matrix never pay for it).
        void ensure_jvp_scratch_storage()
        {
            if (jvp_tangent_force_ != nullptr) {
                return;
            }
            const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
            jvp_tangent_velocity_ = detail::allocate_buffer<SpatialMotion<T>>(count);
            jvp_tangent_acceleration_ = detail::allocate_buffer<SpatialMotion<T>>(count);
            jvp_tangent_force_ = detail::allocate_buffer<SpatialForce<T>>(count);
        }

        // JVP tangent inputs (dq, dv, da, dtau), allocated together on first use.
        void ensure_jvp_input_storage()
        {
            if (dq_ != nullptr) {
                return;
            }
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            dq_ = detail::allocate_buffer<T>(count);
            dv_ = detail::allocate_buffer<T>(count);
            da_ = detail::allocate_buffer<T>(count);
            dtau_ = detail::allocate_buffer<T>(count);
        }

        // VJP cotangent scratch: one spatial quantity per body, allocated on first use
        // (plain rnea/aba and the JVP algorithms never pay for it).
        void ensure_vjp_scratch_storage()
        {
            if (vjp_force_cotangent_ != nullptr) {
                return;
            }
            const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
            vjp_velocity_cotangent_ = detail::allocate_buffer<SpatialForce<T>>(count);
            vjp_acceleration_cotangent_ = detail::allocate_buffer<SpatialForce<T>>(count);
            vjp_force_cotangent_ = detail::allocate_buffer<SpatialMotion<T>>(count);
        }

        // VJP cotangent inputs (tau_bar, a_bar), allocated together on first use.
        void ensure_vjp_input_storage()
        {
            if (vjp_tau_bar_ != nullptr) {
                return;
            }
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            vjp_tau_bar_ = detail::allocate_buffer<T>(count);
            vjp_a_bar_ = detail::allocate_buffer<T>(count);
        }

        void ensure_external_force_tangent_storage()
        {
            if (external_force_tangent_ == nullptr) {
                external_force_tangent_ = detail::allocate_buffer<T>(
                    static_cast<std::size_t>(6) * model_.njoints * batch_size_);
            }
        }

        const T* external_force_tangent_device() const
        {
            return has_external_force_tangent_ ? external_force_tangent_.get() : nullptr;
        }

        void mark_body_poses()
        {
            body_poses_valid_ = true;
            frame_poses_valid_ = false;
            body_velocities_valid_ = false;
            frame_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            frame_accelerations_valid_ = false;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
            generalized_accelerations_valid_ = false;
            jacobian_valid_ = false;
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
            invalidate_center_of_mass_results(0);
            mass_matrix_valid_ = false;
            minv_valid_ = false;
            rnea_derivatives_valid_ = false;
            aba_derivatives_valid_ = false;
        }

        void require_body_poses() const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (batch_size_ > 0 && model_.nframes > 0 && !body_poses_valid_) {
                throw std::logic_error("Body poses must be computed before updating frames");
            }
#endif
        }

        void require_body_velocities() const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (batch_size_ > 0 && model_.nframes > 0 && !body_velocities_valid_) {
                throw std::logic_error(
                    "Body velocities must be computed before updating frame velocities");
            }
#endif
        }

        void require_body_accelerations() const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (batch_size_ > 0 && model_.nframes > 0 && !body_accelerations_valid_) {
                throw std::logic_error(
                    "Body accelerations must be computed before updating frame accelerations");
            }
#endif
        }

        void mark_frame_poses() { frame_poses_valid_ = true; }

        void mark_body_velocities()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            frame_poses_valid_ = false;
            frame_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            frame_accelerations_valid_ = false;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
            generalized_accelerations_valid_ = false;
            jacobian_valid_ = false;
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
            invalidate_center_of_mass_results(1);
            mass_matrix_valid_ = false;
            minv_valid_ = false;
            rnea_derivatives_valid_ = false;
            aba_derivatives_valid_ = false;
        }

        void mark_frame_velocities()
        {
            frame_velocities_valid_ = true;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
        }

        void mark_frame_velocity_target(int frame)
        {
            frame_velocity_target_valid_ = true;
            frame_velocity_target_ = frame;
        }

        void mark_body_accelerations()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = true;
            frame_poses_valid_ = false;
            frame_velocities_valid_ = false;
            frame_accelerations_valid_ = false;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
            generalized_accelerations_valid_ = false;
            jacobian_valid_ = false;
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
            invalidate_center_of_mass_results(2);
            mass_matrix_valid_ = false;
            minv_valid_ = false;
            rnea_derivatives_valid_ = false;
            aba_derivatives_valid_ = false;
        }

        void mark_frame_accelerations()
        {
            frame_accelerations_valid_ = true;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
        }

        void mark_frame_acceleration_target(int frame)
        {
            frame_acceleration_target_valid_ = true;
            frame_acceleration_target_ = frame;
        }

        void mark_generalized_accelerations() { generalized_accelerations_valid_ = true; }

        // `level` 0 drops every center-of-mass result (new poses), 1 the ones that depend on
        // the velocities, 2 only the acceleration.
        void invalidate_center_of_mass_results(int level)
        {
            if (level <= 0) {
                com_valid_ = false;
                com_jacobian_valid_ = false;
            }
            if (level <= 1) {
                jacobian_derivative_valid_ = false;
                com_velocity_valid_ = false;
                com_jacobian_derivative_valid_ = false;
            }
            com_acceleration_valid_ = false;
        }

        void mark_jacobian() { jacobian_valid_ = true; }

        void mark_jacobians() { jacobians_valid_ = true; }

        void invalidate_computed_state()
        {
            body_poses_valid_ = false;
            frame_poses_valid_ = false;
            body_velocities_valid_ = false;
            frame_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            frame_accelerations_valid_ = false;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
            generalized_accelerations_valid_ = false;
            jacobian_valid_ = false;
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
            invalidate_center_of_mass_results(0);
            mass_matrix_valid_ = false;
            minv_valid_ = false;
            rnea_derivatives_valid_ = false;
            aba_derivatives_valid_ = false;
        }

        void mark_mass_matrix() { mass_matrix_valid_ = true; }
        void mark_inverse_mass_matrix() { minv_valid_ = true; }
        void mark_rnea_derivatives() { rnea_derivatives_valid_ = true; }
        void mark_aba_derivatives() { aba_derivatives_valid_ = true; }

        std::size_t matrix_count() const
        {
            return static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_;
        }

        // Mimic-joint scratch: one contiguous region per environment for the cluster ABA / Minv
        // (zero-initialized, allocated on first use).
        void ensure_mimic_cluster_storage()
        {
            if (mimic_force_ != nullptr || model_.nmimic == 0) {
                return;
            }
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const MimicLayout<T>& layout = model_owner_->mimic_layout();
            const std::size_t slots = static_cast<std::size_t>(layout.k);
            const std::size_t scalars = 2 * static_cast<std::size_t>(layout.k2) + 2 * slots
                + static_cast<std::size_t>(model_.ncluster) + static_cast<std::size_t>(layout.tmp)
                + static_cast<std::size_t>(layout.e) + static_cast<std::size_t>(layout.y);
            mimic_force_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(2 * slots * batch);
            mimic_scalar_ = detail::allocate_zeroed_buffer<T>(scalars * batch);
        }

        void ensure_world_transform_storage()
        {
            if (world_transform_ == nullptr) {
                world_transform_ = detail::allocate_zeroed_buffer<SpatialTransform<T>>(
                    static_cast<std::size_t>(model_.njoints) * batch_size_);
            }
        }

        // World frame, Minv passes and the Minv output.
        void ensure_minv_storage()
        {
            if (minv_ != nullptr || model_.nv == 0) {
                return;
            }
            ensure_world_transform_storage();
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            // Host-derived: DeviceModel already computed these building the tables it uploaded
            // (subtree_column_offset, minv_carry_slot), so this avoids a device round trip here.
            const int subtree_total = model_owner_->subtree_column_total();
            const std::size_t carry_slots
                = static_cast<std::size_t>(model_owner_->minv_carry_slot_count());
            world_subspace_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
            subtree_force_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(
                static_cast<std::size_t>(subtree_total) * batch);
            minv_fcrb_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(carry_slots * nv * batch);
            minv_u_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(nv * batch);
            minv_udinv_ = detail::allocate_zeroed_buffer<SpatialForce<T>>(nv * batch);
            minv_ = detail::allocate_zeroed_buffer<T>(matrix_count());
        }

        // The RNEA-derivative scratch, the dense JVPs' tangent composites and their frame arrays.
        void ensure_dense_derivative_storage()
        {
            ensure_derivative_storage();
            if (tangent_inertia6_ != nullptr || model_.nv == 0) {
                return;
            }
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            tangent_inertia6_ = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
            tangent_coriolis6_ = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
            dense_frames_ = detail::allocate_zeroed_buffer<T>(
                (static_cast<std::size_t>(model_.nv) * 12 + 36) * batch);
        }

        // Everything above plus the RNEA-derivative scratch and outputs.
        void ensure_derivative_storage()
        {
            ensure_minv_storage();
            if (dtau_dq_ != nullptr || model_.nv == 0) {
                return;
            }
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            world_v_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(bodies * batch);
            world_a_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(bodies * batch);
            inertia6_ = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
            coriolis6_ = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
            coord_c0_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
            coord_dv_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
            coord_e_ = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
            dtau_dq_ = detail::allocate_zeroed_buffer<T>(matrix_count());
            dtau_dv_ = detail::allocate_zeroed_buffer<T>(matrix_count());
            ddq_dq_ = detail::allocate_zeroed_buffer<T>(matrix_count());
            ddq_dv_ = detail::allocate_zeroed_buffer<T>(matrix_count());
        }

        // Allocated once, never resized: captured CUDA graphs keep the pointer.
        T* ensure_matrix_stage()
        {
            if (matrix_stage_ == nullptr) {
                matrix_stage_ = detail::allocate_buffer<T>(matrix_count());
            }
            return matrix_stage_;
        }

        void ensure_mass_matrix_storage()
        {
            if (mass_matrix_ == nullptr) {
                mass_matrix_ = detail::allocate_buffer<T>(
                    static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_);
            }
        }

        // The member holding `array` (the batch's own allocation, or the bound memory).
        detail::DeviceBuffer<T>& array_member(BatchArray array)
        {
            switch (array) {
            case BatchArray::q:
                return q_;
            case BatchArray::v:
                return v_device_;
            case BatchArray::a:
                return a_device_;
            case BatchArray::tau:
                return tau_;
            case BatchArray::dq:
                return dq_;
            case BatchArray::dv:
                return dv_;
            case BatchArray::da:
                return da_;
            case BatchArray::dtau:
                return dtau_;
            case BatchArray::tau_bar:
                return vjp_tau_bar_;
            case BatchArray::a_bar:
                return vjp_a_bar_;
            case BatchArray::mass_matrix:
                return mass_matrix_;
            case BatchArray::inverse_mass_matrix:
                return minv_;
            case BatchArray::dtau_dq:
                return dtau_dq_;
            case BatchArray::dtau_dv:
                return dtau_dv_;
            case BatchArray::ddq_dq:
                return ddq_dq_;
            case BatchArray::ddq_dv:
                return ddq_dv_;
            case BatchArray::rnea_jvp_dtau:
                return rnea_jvp_dtau_;
            case BatchArray::aba_jvp_da:
                return aba_jvp_da_;
            case BatchArray::rnea_vjp_q_bar:
                return rnea_vjp_q_bar_;
            case BatchArray::rnea_vjp_v_bar:
                return rnea_vjp_v_bar_;
            case BatchArray::rnea_vjp_a_bar:
                return rnea_vjp_a_bar_;
            case BatchArray::aba_vjp_tau_bar:
                return aba_vjp_tau_bar_;
            case BatchArray::aba_vjp_q_bar:
                return aba_vjp_q_bar_;
            case BatchArray::aba_vjp_v_bar:
                return aba_vjp_v_bar_;
            case BatchArray::jacobian:
                return jacobian_;
            case BatchArray::jacobian_time_derivative:
                return jacobian_derivative_;
            case BatchArray::center_of_mass:
                return com_;
            case BatchArray::center_of_mass_velocity:
                return com_velocity_;
            case BatchArray::center_of_mass_acceleration:
                return com_acceleration_;
            case BatchArray::center_of_mass_jacobian_time_derivative:
                return com_jacobian_derivative_;
            case BatchArray::mass_matvec_Mx:
                return mass_matvec_Mx_;
            case BatchArray::inverse_mass_matvec_z:
                return inverse_mass_matvec_z_;
            case BatchArray::mass_matvec_vjp_q_bar:
                return mass_matvec_vjp_q_bar_;
            case BatchArray::mass_matvec_vjp_x_bar:
                return mass_matvec_vjp_x_bar_;
            case BatchArray::inverse_mass_matvec_vjp_q_bar:
                return inverse_mass_matvec_vjp_q_bar_;
            case BatchArray::inverse_mass_matvec_vjp_x_bar:
                return inverse_mass_matvec_vjp_x_bar_;
            case BatchArray::y_bar:
                return inverse_mass_matvec_vjp_y_bar_;
            case BatchArray::external_forces:
                return external_forces_;
            case BatchArray::external_force_tangents:
                return external_force_tangent_;
            case BatchArray::contact_forces:
                return contact_forces_;
            case BatchArray::contact_force_tangents:
                return contact_force_tangent_;
            case BatchArray::contact_force_bar:
                return contact_force_bar_;
            }
            throw std::invalid_argument("CUDA batch: unknown array");
        }

        // The flag that makes `array` present to the algorithms (nullptr: always read).
        bool* presence_flag(BatchArray array)
        {
            switch (array) {
            case BatchArray::external_forces:
                return &has_external_forces_;
            case BatchArray::external_force_tangents:
                return &has_external_force_tangent_;
            case BatchArray::contact_force_tangents:
                return &has_contact_force_tangent_;
            default:
                return nullptr;
            }
        }

        // Unbinds the contact arrays: their size is the attached set's.
        void unbind_contact_arrays()
        {
            unbind(BatchArray::contact_forces);
            unbind(BatchArray::contact_force_tangents);
            unbind(BatchArray::contact_force_bar);
        }

        // Allocates the batch's own storage of `array` (and what is allocated with it).
        void ensure_array_storage(BatchArray array)
        {
            switch (array) {
            case BatchArray::dq:
            case BatchArray::dv:
            case BatchArray::da:
            case BatchArray::dtau:
                ensure_jvp_input_storage();
                break;
            case BatchArray::tau_bar:
            case BatchArray::a_bar:
                ensure_vjp_input_storage();
                break;
            case BatchArray::mass_matrix:
                ensure_mass_matrix_storage();
                break;
            case BatchArray::inverse_mass_matrix:
                ensure_minv_storage();
                break;
            case BatchArray::dtau_dq:
            case BatchArray::dtau_dv:
            case BatchArray::ddq_dq:
            case BatchArray::ddq_dv:
                ensure_derivative_storage();
                break;
            case BatchArray::rnea_jvp_dtau:
                rnea_jvp_dtau_device();
                break;
            case BatchArray::aba_jvp_da:
                aba_jvp_da_device();
                break;
            case BatchArray::rnea_vjp_q_bar:
                rnea_vjp_q_bar_device();
                break;
            case BatchArray::rnea_vjp_v_bar:
                rnea_vjp_v_bar_device();
                break;
            case BatchArray::rnea_vjp_a_bar:
                rnea_vjp_a_bar_device();
                break;
            case BatchArray::aba_vjp_tau_bar:
                aba_vjp_tau_bar_device();
                break;
            case BatchArray::aba_vjp_q_bar:
                aba_vjp_q_bar_device();
                break;
            case BatchArray::aba_vjp_v_bar:
                aba_vjp_v_bar_device();
                break;
            case BatchArray::jacobian:
                ensure_jacobian_storage();
                break;
            case BatchArray::jacobian_time_derivative:
                ensure_jacobian_derivative_storage();
                break;
            case BatchArray::center_of_mass:
            case BatchArray::center_of_mass_velocity:
            case BatchArray::center_of_mass_acceleration:
            case BatchArray::center_of_mass_jacobian_time_derivative:
                ensure_center_of_mass_storage();
                break;
            case BatchArray::mass_matvec_Mx:
                mass_matvec_Mx_device();
                break;
            case BatchArray::inverse_mass_matvec_z:
                inverse_mass_matvec_z_device();
                break;
            case BatchArray::mass_matvec_vjp_q_bar:
            case BatchArray::mass_matvec_vjp_x_bar:
            case BatchArray::inverse_mass_matvec_vjp_q_bar:
            case BatchArray::inverse_mass_matvec_vjp_x_bar:
            case BatchArray::y_bar:
                ensure_inverse_mass_matvec_vjp_scratch_storage();
                break;
            case BatchArray::external_forces:
                ensure_external_force_storage();
                break;
            case BatchArray::external_force_tangents:
                ensure_external_force_tangent_storage();
                break;
            case BatchArray::contact_forces:
            case BatchArray::contact_force_tangents:
            case BatchArray::contact_force_bar:
                if (contact_count_ == 0) {
                    throw std::logic_error("CUDA batch: no contact set attached");
                }
                break;
            default:
                break;
            }
        }

        void ensure_center_of_mass_storage()
        {
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints) * batch_size_;
            const std::size_t vectors = static_cast<std::size_t>(3) * batch_size_;
            const std::size_t matrices = static_cast<std::size_t>(3) * model_.nv * batch_size_;
            if (com_subtree_mass_ == nullptr) {
                com_subtree_mass_ = detail::allocate_buffer<T>(bodies);
                com_subtree_moment_ = detail::allocate_buffer<Vec3<T>>(bodies);
                com_subtree_moment_rate_ = detail::allocate_buffer<Vec3<T>>(bodies);
                com_ = detail::allocate_buffer<T>(vectors);
                com_velocity_ = detail::allocate_buffer<T>(vectors);
                com_acceleration_ = detail::allocate_buffer<T>(vectors);
                com_jacobian_ = detail::allocate_buffer<T>(matrices);
                com_jacobian_derivative_ = detail::allocate_buffer<T>(matrices);
            }
        }

        void ensure_jacobian_rate_storage()
        {
            if (joint_jacobian_rate_ == nullptr) {
                joint_jacobian_rate_ = detail::allocate_buffer<SpatialMotion<T>>(
                    static_cast<std::size_t>(model_.njoints) * 6 * batch_size_);
            }
        }

        void ensure_jacobian_derivative_storage()
        {
            if (jacobian_derivative_ == nullptr) {
                jacobian_derivative_ = detail::allocate_buffer<T>(
                    static_cast<std::size_t>(6) * model_.nv * batch_size_);
            }
        }

        void ensure_jacobian_storage()
        {
            if (joint_jacobian_ == nullptr) {
                joint_jacobian_ = detail::allocate_buffer<SpatialMotion<T>>(
                    static_cast<std::size_t>(model_.njoints) * 6 * batch_size_);
            }
            if (jacobian_ == nullptr) {
                jacobian_ = detail::allocate_buffer<T>(
                    static_cast<std::size_t>(6) * model_.nv * batch_size_);
            }
        }

        void download_center_of_mass_buffer(const T* source, int per_environment, bool valid,
            std::vector<T>& output, const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != static_cast<std::size_t>(per_environment) * batch_size_) {
                throw std::invalid_argument(std::string(label) + " output has an incorrect size");
            }
#endif
            download_center_of_mass_buffer(source, per_environment, valid, output.data(), label);
        }

        void download_center_of_mass_buffer(
            const T* source, int per_environment, bool valid, T* output, const char* label) const
        {
            const std::size_t count = static_cast<std::size_t>(per_environment) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (count != 0 && !valid) {
                throw std::logic_error(std::string("No batched ") + label + " has been computed");
            }
#else
            (void)valid;
            (void)label;
#endif
            if (count == 0) {
                return;
            }
            detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy center of mass D2H");
        }

        // The workspace's per-body/per-frame device arrays hold item * batch + robot; the host
        // outputs are robot-major, values[robot * items + item].
        template <class U>
        static void to_robot_major(std::vector<U>& values, std::size_t items, std::size_t robots)
        {
            const std::vector<U> device_order(values);
            for (std::size_t robot = 0; robot < robots; ++robot) {
                for (std::size_t item = 0; item < items; ++item) {
                    values[robot * items + item] = device_order[item * robots + robot];
                }
            }
        }

        void download_body_motions(const SpatialMotion<T>* source,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
#else
            (void)label;
#endif
            const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != count) {
                throw std::invalid_argument(std::string(label) + " output has an incorrect size");
            }
#endif
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const bool valid = std::string(label) == "body velocities" ? body_velocities_valid_
                                                                       : body_accelerations_valid_;
            if (!valid) {
                throw std::logic_error(std::string("No batched ") + label + " have been computed");
            }
            if (reference != ReferenceFrame::Local && !body_poses_valid_) {
                throw std::logic_error("Body poses must be computed before world-frame output");
            }
#endif
            detail::check(cudaMemcpy(output.data(), source, count * sizeof(SpatialMotion<T>),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy body motion D2H");
            if (reference != ReferenceFrame::Local) {
                const SE3<T>* poses = download_poses(pose_, count);
                for (std::size_t index = 0; index < count; ++index) {
                    output[index]
                        = articulus::express_motion(output[index], poses[index], reference);
                }
            }
            to_robot_major(output, static_cast<std::size_t>(model_.njoints), batch_size_);
        }

        // Host staging for a world-frame conversion: sized once, on the first such download.
        const SE3<T>* download_poses(const SE3<T>* source, std::size_t count) const
        {
            if (host_pose_scratch_.size() < count) {
                host_pose_scratch_.resize(count);
            }
            detail::check(cudaMemcpy(host_pose_scratch_.data(), source, count * sizeof(SE3<T>),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy body poses D2H");
            return host_pose_scratch_.data();
        }

        void download_frame_motions(const SpatialMotion<T>* source,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
#else
            (void)label;
#endif
            const std::size_t count = static_cast<std::size_t>(model_.nframes) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != count) {
                throw std::invalid_argument(std::string(label) + " output has an incorrect size");
            }
#endif
            if (count == 0) {
                return;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const bool valid = std::string(label) == "frame velocities"
                ? frame_velocities_valid_
                : frame_accelerations_valid_;
            if (!valid) {
                throw std::logic_error(std::string("No batched ") + label + " have been computed");
            }
            if (reference != ReferenceFrame::Local && !body_poses_valid_) {
                throw std::logic_error("Body poses must be computed before world-frame output");
            }
#endif
            detail::check(cudaMemcpy(output.data(), source, count * sizeof(SpatialMotion<T>),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy frame motion D2H");
            if (reference == ReferenceFrame::Local) {
                to_robot_major(output, static_cast<std::size_t>(model_.nframes), batch_size_);
                return;
            }
            const std::size_t body_count = static_cast<std::size_t>(model_.njoints) * batch_size_;
            const SE3<T>* body_poses = download_poses(pose_, body_count);
            for (std::size_t index = 0; index < count; ++index) {
                const int frame = static_cast<int>(index / static_cast<std::size_t>(batch_size_));
                const int env = static_cast<int>(index % static_cast<std::size_t>(batch_size_));
                const int parent = frame_descriptors_[frame].parent_body;
                const SE3<T> frame_pose
                    = body_poses[static_cast<std::size_t>(parent) * batch_size_ + env]
                    * frame_descriptors_[frame].Xframe.to_pose();
                output[index] = articulus::express_motion(output[index], frame_pose, reference);
            }
            to_robot_major(output, static_cast<std::size_t>(model_.nframes), batch_size_);
        }

        void download_target_frame_motion(const SpatialMotion<T>* source, int frame,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, const char* label,
            bool acceleration) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            if (frame < 0 || frame >= model_.nframes) {
                throw std::out_of_range(std::string(label) + " index is out of range");
            }
#else
            (void)label;
            (void)acceleration;
#endif
            const std::size_t count = static_cast<std::size_t>(batch_size_);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (output.size() != count) {
                throw std::invalid_argument(std::string(label) + " output has an incorrect size");
            }
            const bool all_valid
                = acceleration ? frame_accelerations_valid_ : frame_velocities_valid_;
            const bool target_valid = acceleration
                ? frame_acceleration_target_valid_ && frame_acceleration_target_ == frame
                : frame_velocity_target_valid_ && frame_velocity_target_ == frame;
            if (!all_valid && !target_valid) {
                throw std::logic_error(std::string("No batched ") + label + " has been computed");
            }
            if (reference != ReferenceFrame::Local && !body_poses_valid_) {
                throw std::logic_error("Body poses must be computed before world-frame output");
            }
#endif
            if (count == 0) {
                return;
            }
            const std::size_t offset = static_cast<std::size_t>(frame) * batch_size_;
            detail::check(cudaMemcpy(output.data(), source + offset,
                              count * sizeof(SpatialMotion<T>), cudaMemcpyDeviceToHost),
                "cudaMemcpy target frame motion D2H");
            if (reference == ReferenceFrame::Local) {
                return;
            }

            const int parent = frame_descriptors_[frame].parent_body;
            const std::size_t body_offset = static_cast<std::size_t>(parent) * batch_size_;
            const SE3<T>* body_poses = download_poses(pose_ + body_offset, count);
            const SE3<T> frame_transform = frame_descriptors_[frame].Xframe.to_pose();
            for (std::size_t environment = 0; environment < count; ++environment) {
                output[environment] = articulus::express_motion(
                    output[environment], body_poses[environment] * frame_transform, reference);
            }
        }

        template <class U>
        friend void body_jacobian_jvp(
            const DeviceModel<U>&, Batch<U>&, int, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_jacobian_jvp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&, U*,
            U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_jacobian_vjp(
            const DeviceModel<U>&, Batch<U>&, int, const U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_jacobian_vjp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&,
            const U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_jvp(
            const DeviceModel<U>&, Batch<U>&, int, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_jvp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&,
            U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_vjp(
            const DeviceModel<U>&, Batch<U>&, int, const U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_vjp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&,
            const U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void center_of_mass_jacobian_jvp(
            const DeviceModel<U>&, Batch<U>&, U*, U*, cudaStream_t);
        template <class U>
        friend void center_of_mass_jacobian_vjp(
            const DeviceModel<U>&, Batch<U>&, const U*, cudaStream_t);
        template <class U> friend struct detail::DynamicsProductAccess;
        template <class U> friend struct detail::DenseDerivativeAccess;
        template <class U> friend struct detail::ContactAccess;
        template <class U> friend struct detail::ConstraintAccess;
        template <class U> friend struct detail::StepAccess;
        template <class U> friend struct detail::ConfigurationAccess;
        template <class U> friend struct detail::RneaStateAccess;
        template <class U> friend struct detail::TangentGroupAccess;
        template <class U>
        friend void detail::aba_keep_factors(const DeviceModel<U>&, Batch<U>&, U*, cudaStream_t);
        template <class U>
        friend void detail::aba_vjp_from_factors(
            const DeviceModel<U>&, Batch<U>&, const U*, cudaStream_t);
        template <class U>
        friend void detail::inverse_mass_matvec_keep_factors(
            const DeviceModel<U>&, Batch<U>&, U*, cudaStream_t);
        template <class U>
        friend void detail::inverse_mass_matvec_vjp_from_factors(
            const DeviceModel<U>&, Batch<U>&, const U*, cudaStream_t);
        template <class U>
        friend void detail::rnea_keep_state(const DeviceModel<U>&, Batch<U>&, U*, cudaStream_t);
        template <class U>
        friend void detail::rnea_vjp_from_state(
            const DeviceModel<U>&, Batch<U>&, const U*, cudaStream_t);
        template <class U>
        friend void coriolis_matrix(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void centroidal_map_columns(
            const DeviceModel<U>&, Batch<U>&, U*, U*, U*, cudaStream_t);
        template <class U>
        friend void centroidal_map_jvp(
            const DeviceModel<U>&, Batch<U>&, U*, U*, U*, U*, cudaStream_t);
        template <class U>
        friend void centroidal_dynamics_derivatives(
            const DeviceModel<U>&, Batch<U>&, U*, U*, U*, U*, cudaStream_t);
        template <class U>
        friend void center_of_mass_vjp(const DeviceModel<U>&, Batch<U>&, const U*, cudaStream_t);
        template <class U>
        friend void frame_kinematics(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&, U*,
            U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_states(
            const DeviceModel<U>&, Batch<U>&, U*, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_kinematics_jvp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&,
            U*, U*, U*, U*, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_kinematics_vjp(const DeviceModel<U>&, Batch<U>&, const std::vector<int>&,
            const U*, const U*, const U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void forward_kinematics(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void update_frames(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void forward_frame_kinematics(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void body_jacobian(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void compute_jacobians(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void center_of_mass(const DeviceModel<U>&, Batch<U>&, int, cudaStream_t);
        template <class U>
        friend void center_of_mass_jvp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void compute_jacobians_time_derivative(
            const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void target_jacobian_derivative_launch(
            const DeviceModel<U>&, Batch<U>&, int, int, ReferenceFrame, cudaStream_t);
        template <class U, bool IsFrame>
        friend void targets_jacobian_derivative_launch(const DeviceModel<U>&, Batch<U>&,
            const std::vector<int>&, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void target_velocity_derivatives_launch(
            const DeviceModel<U>&, Batch<U>&, int, int, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void center_of_mass_jacobian(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void center_of_mass_jacobian_time_derivative(
            const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void body_jacobian_time_derivative(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_jacobian_time_derivative(const DeviceModel<U>&, Batch<U>&,
            const std::vector<int>&, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_time_derivative(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_jacobian_time_derivative(const DeviceModel<U>&, Batch<U>&,
            const std::vector<int>&, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void body_velocity_derivatives(
            const DeviceModel<U>&, Batch<U>&, int, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void frame_velocity_derivatives(
            const DeviceModel<U>&, Batch<U>&, int, U*, U*, ReferenceFrame, cudaStream_t);
        template <class U> friend void rnea(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void forward_velocities(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void update_frame_velocities(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void frame_velocity(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void forward_frame_velocities(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void forward_accelerations(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void update_frame_accelerations(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void frame_acceleration(
            const DeviceModel<U>&, Batch<U>&, int, ReferenceFrame, cudaStream_t);
        template <class U>
        friend void forward_frame_accelerations(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void aba(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void crba(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void crba_if(const DeviceModel<U>&, Batch<U>&, const int*, cudaStream_t);
        template <class U>
        friend void rnea_derivatives(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void rnea_derivatives(const DeviceModel<U>&, Batch<U>&, bool, cudaStream_t);
        template <class U>
        friend void rnea_derivatives_at_rest(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void inverse_mass_matrix(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void aba_derivatives(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void rnea_jvp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void mass_matvec(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void aba_jvp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void inverse_mass_matvec(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void rnea_vjp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U> friend void aba_vjp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void mass_matvec_vjp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void inverse_mass_matvec_vjp(const DeviceModel<U>&, Batch<U>&, cudaStream_t);
        template <class U>
        friend void integrate(
            const DeviceModel<U>&, Batch<U>&, const U*, const U*, U, U*, cudaStream_t);
        template <class U>
        friend void interpolate(
            const DeviceModel<U>&, Batch<U>&, const U*, const U*, U, U*, cudaStream_t);
        template <class U>
        friend void difference(
            const DeviceModel<U>&, Batch<U>&, const U*, const U*, U*, cudaStream_t);
        template <class U>
        friend void distance(
            const DeviceModel<U>&, Batch<U>&, const U*, const U*, U*, cudaStream_t);
        template <class U> friend void zero(const DeviceModel<U>&, Batch<U>&, U*, cudaStream_t);
        template <class U> friend void neutral(const DeviceModel<U>&, Batch<U>&, U*, cudaStream_t);
        template <class U>
        friend void random_configuration(
            const DeviceModel<U>&, Batch<U>&, std::uint64_t, U*, U, cudaStream_t);
        template <class U>
        friend void is_configuration_valid(
            const DeviceModel<U>&, Batch<U>&, const U*, U, std::uint8_t*, cudaStream_t);
    };

    extern template class DeviceModel<float>;
    extern template class DeviceModel<double>;
    extern template class Batch<float>;
    extern template class Batch<double>;

} // namespace articulus::cuda
