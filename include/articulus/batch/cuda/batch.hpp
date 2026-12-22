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
        // Execution regime for multi-regime CUDA kernels:
        //   automatic: choose per launch (ARTICULUS_CUDA_REGIME overrides when set)
        //   thread:    one thread per robot (ThreadPerItem)
        //   warp:      one 32-thread warp per robot in shared memory (WarpPerItem)
        //   block:     one thread block per robot in shared memory (BlockPerItem)
        enum class Regime
        {
            automatic,
            thread,
            warp,
            block,
        };

        // A value of zero requests CUDA occupancy-based selection.
        static constexpr int automatic = 0;

        // Two warps are a compact default for the register-heavy articulated
        // kernels. Occupancy-based selection remains available explicitly via
        // automatic_config(), and callers can still select another block size.
        static constexpr int default_threads_per_block = 64;
        int threads_per_block { default_threads_per_block };
        // Small batches: ABA and its JVP/VJP keep each robot's per-body scratch in
        // shared memory, one robot per thread, while the whole batch fits on the
        // device at once (`threads_per_block` applies to ThreadPerItem only). False
        // always uses the workspace kernels and also opts out of shared-memory
        // cooperative regimes when `regime == Regime::automatic`.
        bool block_scratch { true };
        // CRBA's and the inverse mass matrix's output path (see MatrixStaging).
        MatrixStaging matrix_staging { MatrixStaging::automatic };
        // Execution regime of multi-regime kernels (see Regime).
        Regime regime { Regime::automatic };
        // Cooperative-regime batch-size crossover (0 = automatic heuristic).
        // When > 0 and `regime == Regime::automatic`, cooperative execution
        // (`WarpPerItem` / `BlockPerItem`) is used while
        // `batch_size < cooperative_batch_limit` and `ThreadPerItem` once
        // `batch_size >= cooperative_batch_limit`.
        int cooperative_batch_limit { 0 };
        // Threads per block when `BlockPerItem` is selected (0 = automatic
        // heuristic, typically 64 or 128). Rounded up to a warp multiple (32)
        // and clamped to [32, 1024].
        int cooperative_block_threads { 0 };

        static constexpr LaunchConfig automatic_config() { return { automatic }; }
    };

    // Process-wide default regime policy consulted whenever a `Batch`'s
    // `LaunchConfig` leaves `regime == automatic`, `cooperative_batch_limit == 0`,
    // or `cooperative_block_threads == 0`. Takes effect immediately on the fly
    // across C++, Python (`articulus.cuda`), PyTorch (`articulus.torch`), and
    // JAX (`articulus.jax`).
    struct DefaultRegimeConfig
    {
        LaunchConfig::Regime regime { LaunchConfig::Regime::automatic };
        int cooperative_batch_limit { 0 };
        int cooperative_block_threads { 0 };
    };

    void set_default_regime_config(const DefaultRegimeConfig& config) noexcept;
    DefaultRegimeConfig default_regime_config() noexcept;
    void reset_default_regime_config() noexcept;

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
        struct BatchAccess;
    } // namespace detail

    namespace detail
    {

        inline void check(cudaError_t status, const char* operation)
        {
            if (status != cudaSuccess) {
                throw std::runtime_error(
                    std::string(operation) + ": " + cudaGetErrorString(status));
            }
        }

        // Device memory from cudaMalloc, freed with its owner, so a constructor or a
        // reallocation that throws leaks nothing and leaves nothing dangling. It
        // converts to `get()`, the memory the kernels use: the owned memory, or memory
        // bound in its place (Batch::bind), which it never frees.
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
            // A temporary's memory is freed at the end of the expression: no pointer to
            // it.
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

        // A parameter type that takes no part in deduction: a DeviceBuffer converts to
        // it.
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

        // dst[robots[i] * words + word] = src[i * words + word] for `count` robots of
        // `words` numbers each, asynchronous on the default stream. `robots` must not
        // repeat.
        template <class T>
        void scatter_robot_words(T* dst, const T* src, const int* robots, int count, int words);

        extern template void scatter_robot_words<float>(float*, const float*, const int*, int, int);
        extern template void scatter_robot_words<double>(
            double*, const double*, const int*, int, int);

        // dst[robot * words + word] = src[i * words + word] for robot = robots[i] (i
        // when `robots` is null), enqueued on `stream`; robots outside [0, batch_size)
        // are skipped.
        template <class T>
        void scatter_robot_rows(T* dst, const T* src, const int* robots, int count, int words,
            int batch_size, cudaStream_t stream);

        // The device-side inertia upload: compact inertias (10 numbers per body) and
        // ABA floors per body and robot, from batch-first mass, com and inertia_com
        // rows (src/cuda/batch.cu).
        template <class T>
        void upload_inertia_rows(T* inertias, T* tolerances, const SpatialTransform<T>* xtrees,
            std::size_t xtree_stride, const T* mass, const T* com, const T* inertia_com,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream);

        // The device-side placement upload: per-robot SpatialTransform<T> from batch-first
        // (count, bodies * 7) [qw, qx, qy, qz, tx, ty, tz] rows, plus ABA floors.
        template <class T>
        void upload_placement_rows(SpatialTransform<T>* xtrees, T* tolerances,
            const CompactInertia<T>* inertias, std::size_t inertia_stride, const T* poses,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream);

        // The device-side translation upload: overwrites Xtree.r from batch-first
        // (count, bodies * 3) rows while keeping Xtree.E unchanged, plus ABA floors.
        template <class T>
        void upload_translation_rows(SpatialTransform<T>* xtrees, T* tolerances,
            const CompactInertia<T>* inertias, std::size_t inertia_stride, const T* translations,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream);

        // Recompute ABA floors for `count` robots from their current device inertias and
        // placements (robots == nullptr updates all `count` robots [0, count)).
        template <class T>
        void recompute_tolerance_rows(T* tolerances, const CompactInertia<T>* inertias,
            std::size_t inertia_stride, const SpatialTransform<T>* xtrees, std::size_t xtree_stride,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream);

        // Pack per-robot inertias / placements / translations and ABA floors into caller-owned
        // device buffers in one kernel launch (zero-copy bindable via bind_*_device).
        template <class T>
        void pack_model_params_rows(CompactInertia<T>* dst_ci, SpatialTransform<T>* dst_xt,
            T* dst_tol, const CompactInertia<T>* shared_ci, const SpatialTransform<T>* shared_xt,
            const T* mass, const T* com, const T* inertia_com, const T* poses,
            const T* translations, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream);

        extern template void scatter_robot_rows<float>(
            float*, const float*, const int*, int, int, int, cudaStream_t);
        extern template void scatter_robot_rows<double>(
            double*, const double*, const int*, int, int, int, cudaStream_t);
        extern template void upload_inertia_rows<float>(float*, float*,
            const SpatialTransform<float>*, std::size_t, const float*, const float*, const float*,
            const int*, int, int, int, const float*, cudaStream_t);
        extern template void upload_inertia_rows<double>(double*, double*,
            const SpatialTransform<double>*, std::size_t, const double*, const double*,
            const double*, const int*, int, int, int, const double*, cudaStream_t);
        extern template void upload_placement_rows<float>(SpatialTransform<float>*, float*,
            const CompactInertia<float>*, std::size_t, const float*, const int*, int, int, int,
            const float*, cudaStream_t);
        extern template void upload_placement_rows<double>(SpatialTransform<double>*, double*,
            const CompactInertia<double>*, std::size_t, const double*, const int*, int, int, int,
            const double*, cudaStream_t);
        extern template void upload_translation_rows<float>(SpatialTransform<float>*, float*,
            const CompactInertia<float>*, std::size_t, const float*, const int*, int, int, int,
            const float*, cudaStream_t);
        extern template void upload_translation_rows<double>(SpatialTransform<double>*, double*,
            const CompactInertia<double>*, std::size_t, const double*, const int*, int, int, int,
            const double*, cudaStream_t);
        extern template void recompute_tolerance_rows<float>(float*, const CompactInertia<float>*,
            std::size_t, const SpatialTransform<float>*, std::size_t, const int*, int, int, int,
            const float*, cudaStream_t);
        extern template void recompute_tolerance_rows<double>(double*,
            const CompactInertia<double>*, std::size_t, const SpatialTransform<double>*,
            std::size_t, const int*, int, int, int, const double*, cudaStream_t);
        extern template void pack_model_params_rows<float>(CompactInertia<float>*,
            SpatialTransform<float>*, float*, const CompactInertia<float>*,
            const SpatialTransform<float>*, const float*, const float*, const float*, const float*,
            const float*, int, int, const float*, cudaStream_t);
        extern template void pack_model_params_rows<double>(CompactInertia<double>*,
            SpatialTransform<double>*, double*, const CompactInertia<double>*,
            const SpatialTransform<double>*, const double*, const double*, const double*,
            const double*, const double*, int, int, const double*, cudaStream_t);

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

    // clang-format off
    /**
     * @brief Device-owned copy of static model topology and numerical metadata.
     *
     * Constructing a device model performs the host-to-device copy. Keep the
     * owning host `Model` alive while using its views and construct one device
     * model per scalar type/model needed by CUDA batches.
     */
    // clang-format on
    template <class T> class DeviceModel
    {
    public:
        explicit DeviceModel(const Model<T>& model);

        DeviceModel(const DeviceModel&) = delete;
        DeviceModel& operator=(const DeviceModel&) = delete;

        ModelView<T> view() const { return view_; }
        bool has_mimic() const { return view_.nmimic > 0; }
        const MimicLayout<T>& mimic_layout() const { return layout_; }
        // The same model with every mimic joint an ordinary joint (CRBA and the
        // derivatives run on it and are projected onto the independent coordinates);
        // null without mimic joints.
        const DeviceModel* tree_model() const { return tree_.get(); }
        // Host copy of the model's layout sizes (Batch allocates the cluster scratch
        // from them).
        int mimic_tree_nv() const { return tree_nv_; }
        // Total subtree-column count (last entry of the CSR offset array uploaded as
        // subtree_column_offset): computed host-side in the constructor, so Batch's
        // lazy Minv scratch allocation can read it directly instead of a device round
        // trip.
        int subtree_column_total() const { return subtree_total_; }
        // Rows of the inverse mass matrix's root-to-leaf scratch (minv_carry_slots of
        // the view).
        int minv_carry_slot_count() const { return minv_carry_slots_; }

        const std::vector<FrameModelView<T>>& host_frames() const { return host_frames_; }

        // A copy of the model on the host: per-robot inertia uploads derive their
        // tolerances from it.
        const Model<T>& host_model() const { return host_model_; }

        const articulus::detail::TreeScheduleView* tree_schedule_device() const
        {
            return tree_schedule_device_;
        }

        int tree_schedule_max_level_width() const { return tree_schedule_max_level_width_; }

    private:
        Model<T> host_model_;

        template <class Element> Element* upload_extra(const std::vector<Element>& host);

        // Mimic joints: cluster tables (see ModelView), per-robot scratch layout, the
        // tree layout's coordinate maps, and a device model of the tree layout.
        void upload_mimic(const Model<T>& model, const ModelView<T>& host,
            const articulus::detail::SubtreeColumns& subtree);

        std::vector<detail::DeviceBuffer<void>> extra_allocations_;
        MimicLayout<T> layout_ { };
        std::unique_ptr<DeviceModel> tree_;
        int tree_nv_ { };
        int subtree_total_ { };
        int minv_carry_slots_ { };
        int tree_schedule_max_level_width_ { };
        const articulus::detail::TreeScheduleView* tree_schedule_device_ { };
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

        friend struct detail::BatchAccess;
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

        void invalidate_jacobians();

        // Discard every cached pose, motion and Jacobian so the next query
        // recomputes what it needs from q (for a target Jacobian, only the
        // support path). Mirrors Workspace::invalidate_body_state on the CPU.
        void invalidate_body_state()
        {
            invalidate_computed_state();
            invalidate_jacobians();
        }

        void validate_model(const DeviceModel<T>& model) const;

        void set_launch_config(LaunchConfig launch_config);

        // The batch of the model's tree layout (mimic joints as ordinary
        // coordinates), created on first use. CRBA and the derivatives run on it and
        // are projected onto this batch.
        Batch& mimic_tree_batch();

        // Dedicated grow-only device buffers for multi-tangent JVP kept primal state,
        // kept factors, and optional global tangent-row fallback scratch (never
        // colliding with scratch_device()).
        T* tangent_state_scratch(std::size_t entries);

        T* tangent_factor_scratch(std::size_t entries);

        T* tangent_row_scratch(std::size_t entries);

        // The batch of `count` rows per robot that a tangent group's tangents are
        // solved on (created on first use, and again for another count). Row r reads
        // the per-robot parameters of robot r / count of this batch
        // (parameter_group), without copies, and it holds this batch's contacts. Its
        // inputs and scratch are its own.
        Batch& tangent_batch(int count);

        // Copies this batch's external forces (if any) to `other`, same layout.
        void copy_external_forces_to(Batch& other, cudaStream_t stream);

        BatchWorkspaceView<T> workspace_view();

        // The constrained dynamics' scratch for the attached set, allocated on first
        // use (and again when the set grows).
        void ensure_constraint_storage();

        // The dense scratch of the direct solver, the dense derivatives and the
        // projections, `size` values per robot.
        void ensure_constraint_dense_storage(std::size_t size);

        // Batch-layout matrices of the direct solver and the dense derivatives,
        // `size` values.
        T* ensure_constraint_matrices_storage(std::size_t size);

        // Each robot's refinements and final residual of the last constrained call.
        int* constraint_iterations_device() { return constraint_iterations_; }

        T* constraint_residual_device();

        void download_constraint_status(std::vector<int>& iterations, std::vector<T>& residuals);

        // The set's arrays on the device, as the cores read them.
        ContactSetView<T> contact_view() const;

        // Gives `other` this batch's contacts and forces (its tree batch), same
        // layout.
        void copy_contacts_to(Batch& other, cudaStream_t stream);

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
        void bind(BatchArray array, T* data);

        /** @brief Restore the batch's own array (no-op when `array` is not bound). */
        void unbind(BatchArray array);

        /** @brief Restore every bound array. */
        void unbind_all()
        {
            for (std::size_t index = 0; index < bound_.size(); ++index) {
                unbind(static_cast<BatchArray>(index));
            }
        }

        /** @brief The device memory of `array`: the bound memory, or the batch's own.
         */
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
        std::size_t array_dims(BatchArray array) const;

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
        void upload_inertias(
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true);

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
        void upload_inertias(const std::vector<int>& robots,
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true);

        // clang-format off
        /**
         * @brief Give every robot its own fixed body placements (`Xtree`), without changing the
         * model.
         * @param placements Child-to-parent poses at zero joint position,
         * `placements[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong, a placement is not finite, or a
         * rotation is not proper.
         */
        // clang-format on
        void upload_placements(const std::vector<SE3<T>>& placements);

        // clang-format off
        /**
         * @brief `upload_placements` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param placements `placements[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_placements(
            const std::vector<int>& robots, const std::vector<SE3<T>>& placements);

        // clang-format off
        /**
         * @brief Give every robot its own fixed body placement translations (`Xtree.r`), keeping
         * the current placement rotations unchanged.
         * @param translations `translations[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong or a vector is not finite.
         */
        // clang-format on
        void upload_translations(const std::vector<Vec3<T>>& translations);

        // clang-format off
        /**
         * @brief `upload_translations` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param translations `translations[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_translations(
            const std::vector<int>& robots, const std::vector<Vec3<T>>& translations);

        // clang-format off
        /**
         * @brief Give every robot its own gravity, without changing the model.
         * @param gravity One vector per robot.
         * @throws std::invalid_argument When the size is wrong or a vector is not finite.
         */
        // clang-format on
        void upload_gravity(const std::vector<Vec3<T>>& gravity);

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
        void upload_gravity(const std::vector<int>& robots, const std::vector<Vec3<T>>& gravity);

        // clang-format off
        /**
         * @brief Give every robot its own armature, without changing the model.
         * @param armature `armature[robot * nv + coordinate]`.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        void upload_armature(const std::vector<T>& armature);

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
        void upload_armature(const std::vector<int>& robots, const std::vector<T>& armature);

        // clang-format off
        /**
         * @brief Give every robot its own joint damping, without changing the model.
         * @param damping `damping[robot * nv + coordinate]`.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        void upload_damping(const std::vector<T>& damping);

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
        void upload_damping(const std::vector<int>& robots, const std::vector<T>& damping);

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
            const std::vector<T>& velocity_scale);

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
         * @param count Number of rows to upload.
         * @param stream Stream the copy is enqueued on.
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
                robot_joint_inertia_tolerance_.get(), model_.Xtree, model_.xtree_stride, mass, com,
                inertia_com, robots, count, batch_size_, model_.njoints, tolerance_geometry_.get(),
                stream);
            invalidate_computed_state();
        }

        /**
         * @brief `upload_placements` from device memory, `poses[(i * num_bodies + body) * 7 + k]`
         * in `(qw, qx, qy, qz, tx, ty, tz)` order; see `upload_inertias_device`.
         */
        void upload_placements_device(
            const T* poses, const int* robots, int count, cudaStream_t stream = { })
        {
            check_device_rows(robots, count);
            ensure_placement_overrides();
            if (count == 0) {
                return;
            }
            detail::upload_placement_rows(robot_Xtree_.get(), robot_joint_inertia_tolerance_.get(),
                model_.compact_inertia, model_.inertia_stride, poses, robots, count, batch_size_,
                model_.njoints, tolerance_geometry_.get(), stream);
            invalidate_computed_state();
        }

        /**
         * @brief `upload_translations` from device memory,
         * `translations[(i * num_bodies + body) * 3 + axis]`; see `upload_inertias_device`.
         */
        void upload_translations_device(
            const T* translations, const int* robots, int count, cudaStream_t stream = { })
        {
            check_device_rows(robots, count);
            ensure_placement_overrides();
            if (count == 0) {
                return;
            }
            detail::upload_translation_rows(robot_Xtree_.get(),
                robot_joint_inertia_tolerance_.get(), model_.compact_inertia, model_.inertia_stride,
                translations, robots, count, batch_size_, model_.njoints, tolerance_geometry_.get(),
                stream);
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
            if (count == 0) {
                return;
            }
            ensure_gravity_override();
            static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
            detail::scatter_robot_rows(reinterpret_cast<T*>(robot_gravity_.get()), gravity, robots,
                count, 3, batch_size_, stream);
            invalidate_computed_state();
        }

        /**
         * @brief `upload_armature` from device memory, `armature[i * nv +
         * coordinate]`; see `upload_inertias_device`.
         */
        void upload_armature_device(
            const T* armature, const int* robots, int count, cudaStream_t stream = { })
        {
            upload_joint_values_device(robots, count,
                { { nullptr, false, "armature", T(0), &robot_armature_, &model_.armature,
                    model_owner_->view().armature } },
                { armature }, model_.armature_stride, stream);
        }

        /** @brief `upload_damping` from device memory; see `upload_armature_device`.
         */
        void upload_damping_device(
            const T* damping, const int* robots, int count, cudaStream_t stream = { })
        {
            upload_joint_values_device(robots, count,
                { { nullptr, false, "damping", T(0), &robot_damping_, &model_.damping,
                    model_owner_->view().damping } },
                { damping }, model_.damping_stride, stream);
        }

        /** @brief `upload_friction` from device memory; see `upload_armature_device`.
         */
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
        void clear_parameter_overrides();

        /** @brief Ensure static tolerance geometry is uploaded to the device (safe before capture).
         */
        void ensure_tolerance_geometry()
        {
            if (tolerance_geometry_ == nullptr) {
                const std::vector<T> geometry
                    = model_owner_->host_model().joint_inertia_tolerance_geometry();
                tolerance_geometry_ = detail::allocate_buffer<T>(geometry.size());
                detail::copy_to_device(tolerance_geometry_, geometry.data(), geometry.size());
            }
        }

        /** @brief Pack raw per-robot inertias / placements / translations into caller-owned device
         * buffers. */
        void pack_model_params_device(CompactInertia<T>* dst_ci, SpatialTransform<T>* dst_xt,
            T* dst_tol, const T* mass, const T* com, const T* inertia_com, const T* poses,
            const T* translations, int count, cudaStream_t stream = { })
        {
            ensure_tolerance_geometry();
            const ModelView<T> shared = model_owner_->view();
            detail::pack_model_params_rows(dst_ci, dst_xt, dst_tol, shared.compact_inertia,
                shared.Xtree, mass, com, inertia_com, poses, translations, count, model_.njoints,
                tolerance_geometry_.get(), stream);
        }

        /** @brief Zero-copy bind caller-owned packed per-robot parameter buffers for this call. */
        void bind_compact_inertias_device(const CompactInertia<T>* compact, const T* tolerances)
        {
            model_.compact_inertia = compact;
            model_.inertia_stride = static_cast<std::size_t>(model_.njoints);
            if (tolerances != nullptr) {
                model_.joint_inertia_tolerance = tolerances;
                model_.tolerance_stride = static_cast<std::size_t>(model_.njoints);
            }
            params_bound_ = true;
            share_parameters_with_tree_batch();
            invalidate_computed_state();
        }

        void bind_placements_device(const SpatialTransform<T>* xtrees, const T* tolerances)
        {
            model_.Xtree = xtrees;
            model_.xtree_stride = static_cast<std::size_t>(model_.njoints);
            if (tolerances != nullptr) {
                model_.joint_inertia_tolerance = tolerances;
                model_.tolerance_stride = static_cast<std::size_t>(model_.njoints);
            }
            params_bound_ = true;
            share_parameters_with_tree_batch();
            invalidate_computed_state();
        }

        void bind_gravity_device(const Vec3<T>* gravity)
        {
            model_.robot_gravity = gravity;
            params_bound_ = true;
            share_parameters_with_tree_batch();
            invalidate_computed_state();
        }

        void bind_armature_device(const T* armature)
        {
            model_.armature = armature;
            model_.armature_stride = static_cast<std::size_t>(model_.nv);
            params_bound_ = true;
            invalidate_computed_state();
        }

        void bind_damping_device(const T* damping)
        {
            model_.damping = damping;
            model_.damping_stride = static_cast<std::size_t>(model_.nv);
            params_bound_ = true;
            invalidate_computed_state();
        }

        void bind_friction_device(const T* friction, const T* velocity_scale)
        {
            model_.friction = friction;
            model_.friction_velocity = velocity_scale;
            model_.friction_stride = static_cast<std::size_t>(model_.nv);
            params_bound_ = true;
            invalidate_computed_state();
        }

        /** @brief Restore any zero-copy bound parameter views back to the batch's own buffers. */
        void unbind_parameters()
        {
            if (!params_bound_) {
                return;
            }
            const ModelView<T> shared = model_owner_->view();
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
            const std::size_t nv = static_cast<std::size_t>(model_.nv);
            model_.compact_inertia
                = robot_inertia_ != nullptr ? robot_inertia_.get() : shared.compact_inertia;
            model_.inertia_stride = robot_inertia_ != nullptr ? bodies : 0;
            model_.Xtree = robot_Xtree_ != nullptr ? robot_Xtree_.get() : shared.Xtree;
            model_.xtree_stride = robot_Xtree_ != nullptr ? bodies : 0;
            model_.joint_inertia_tolerance = robot_joint_inertia_tolerance_ != nullptr
                ? robot_joint_inertia_tolerance_.get()
                : shared.joint_inertia_tolerance;
            model_.tolerance_stride = robot_joint_inertia_tolerance_ != nullptr ? bodies : 0;
            model_.robot_gravity = robot_gravity_ != nullptr ? robot_gravity_.get() : nullptr;
            model_.armature = robot_armature_ != nullptr ? robot_armature_.get() : shared.armature;
            model_.armature_stride = robot_armature_ != nullptr ? nv : 0;
            model_.damping = robot_damping_ != nullptr ? robot_damping_.get() : shared.damping;
            model_.damping_stride = robot_damping_ != nullptr ? nv : 0;
            model_.friction = robot_friction_ != nullptr ? robot_friction_.get() : shared.friction;
            model_.friction_velocity = robot_friction_velocity_ != nullptr
                ? robot_friction_velocity_.get()
                : shared.friction_velocity;
            model_.friction_stride = robot_friction_ != nullptr ? nv : 0;
            params_bound_ = false;
            share_parameters_with_tree_batch();
            invalidate_computed_state();
        }

        /** @brief Device bytes held by the per-robot uploads (zero until the first
         * upload). */
        std::size_t parameter_override_bytes() const;

        // Forces are robot-major:
        // forces[(environment * num_bodies + body) * 6 + component]. Components
        // are torque x/y/z followed by force x/y/z. They are expressed in the
        // corresponding body frame, including the root at body zero.
        void upload_external_forces(const std::vector<T>& forces);

        // The device array of upload_external_forces(), in its layout, for a
        // device-side upload (e.g. a transpose kernel enqueued on the caller's
        // stream); the forces count as uploaded.
        T* external_forces_upload_device();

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
        // The set's arrays are kept when the set changes, and grow only for a set
        // larger than any the batch has held: a loop that attaches and detaches sets
        // allocates nothing. With `reallocate`, every contact-sized array (the
        // constrained dynamics' too) is freed first and allocated again for this set,
        // to give back what a larger earlier set took.
        void upload_contacts(const ContactSet<T>& set, bool reallocate = false);

        // Detach the set: the dynamics no longer take contacts. Its arrays are kept
        // for the next.
        void clear_contacts()
        {
            unbind_contact_arrays();
            detach_contacts();
            generalized_accelerations_valid_ = false;
        }

        bool has_contacts() const { return contact_count_ > 0; }
        int contact_force_dimension() const { return contact_dimension_; }
        int contact_count() const { return contact_count_; }

        // forces[robot * force_dimension() + entry], the set's force_dimension()
        // entries per robot.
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

        // The JVPs' force tangent, same layout; zero (fixed forces) when never
        // uploaded.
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

        void download_contact_force_bar(std::vector<T>& values) const;

        // JVP tangent inputs: dq/dv use the same right (body-local) tangent layout as
        // q/v; da is also mass_matvec's own input direction x; dtau is also
        // inverse_mass_matvec's own input direction x. Same robot-major layout as
        // v_data()/tau_data().
        void upload_dq(const std::vector<T>& values);

        void upload_dv(const std::vector<T>& values);

        void upload_da(const std::vector<T>& values);

        void upload_dtau(const std::vector<T>& values);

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
        void upload_external_force_tangent(const std::vector<T>& forces);

        // As external_forces_upload_device(), for the tangent of
        // upload_external_force_tangent().
        T* external_force_tangent_upload_device()
        {
            ensure_external_force_tangent_storage();
            has_external_force_tangent_ = true;
            return external_force_tangent_;
        }

        void clear_external_force_tangent() { has_external_force_tangent_ = false; }

        // JVP outputs, same robot-major layout as tau_data()/a_data(); allocated on
        // first use.
        T* rnea_jvp_dtau_device();

        T* mass_matvec_Mx_device();

        T* aba_jvp_da_device();

        T* inverse_mass_matvec_z_device();

        // VJP cotangent inputs: tau_bar is rnea_vjp's own input (cotangent on
        // tau_data()); a_bar is aba_vjp's own input (cotangent on a_data()). Same
        // robot-major layout as tau_data()/a_data().
        void upload_tau_bar(const std::vector<T>& values);

        void upload_a_bar(const std::vector<T>& values);

        /** @brief The center of mass after `cuda::center_of_mass`: `(3, batch)`, on
         * the device. */
        const T* center_of_mass_device() const { return com_; }

        /** @brief Its velocity after `cuda::center_of_mass` at level 1 or above. */
        const T* center_of_mass_velocity_device() const { return com_velocity_; }

        /** @brief Its acceleration after `cuda::center_of_mass` at level 2. */
        const T* center_of_mass_acceleration_device() const { return com_acceleration_; }

        // The frames of frame_kinematics on the device. Every list asked for is kept
        // for the batch's lifetime: a loop alternates between a few lists (IK: all
        // its frames for the placements, then one per Jacobian), and a list built
        // once needs no synchronization, allocation or copy later, which also keeps
        // the calls capturable in a CUDA graph.
        const int* frame_list_device(const std::vector<int>& frames, cudaStream_t stream = nullptr);

        int frame_support_count() const { return frame_support_count_; }

        // A body and its ancestors on the device, every one kept as frame_list_device
        // does.
        const int* body_support_device(int body, cudaStream_t stream = nullptr);

        int body_support_count() const { return body_support_count_; }

        // A list of bodies, their union support, and per-body ancestor chains on the
        // device, kept for the batch's lifetime just like frame_list_device.
        const int* body_list_device(const std::vector<int>& bodies, cudaStream_t stream = nullptr);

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

        // VJP outputs, same robot-major layout as tau_data()/a_data(); allocated on
        // first use.
        T* rnea_vjp_q_bar_device();

        T* rnea_vjp_v_bar_device();

        T* rnea_vjp_a_bar_device();

        T* aba_vjp_tau_bar_device();

        T* aba_vjp_q_bar_device();

        T* aba_vjp_v_bar_device();

        // aba_vjp() only: discards rnea_vjp_reverse()'s own a_bar output, which has
        // no meaning for aba_vjp (ABA has no acceleration input of its own; that
        // differentiation already happens via the mass solve that produces aba_vjp's
        // tau_bar output). Must not alias any real output buffer: the reverse pass's
        // accumulate_a_bar() does a read-modify-write that would otherwise corrupt
        // whatever answer is still sitting there.
        T* vjp_discard_device();

        // mass_matvec_vjp()/inverse_mass_matvec_vjp() scratch and I/O, allocated
        // together on first use.
        void ensure_inverse_mass_matvec_vjp_scratch_storage();

        // Cotangent input shared by both entry points: mass_matvec_vjp's own y_bar
        // (cotangent on mass_matvec_Mx_device()) and inverse_mass_matvec_vjp's own
        // z_bar (cotangent on inverse_mass_matvec_z_device()). Same robot-major
        // layout.
        void upload_inverse_mass_matvec_vjp_y_bar(const std::vector<T>& values);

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
        // tau_data()/a_data() buffers) into a flat, robot-major host vector, resizing
        // it first.
        void download(const T* source, std::vector<T>& output) const
        {
            output.resize(static_cast<std::size_t>(model_.nv) * batch_size_);
            download(source, output.data());
        }

        // The same into host memory of (batch, nv).
        void download(const T* source, T* output) const;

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
        static constexpr int scratch_slots = 16;

        /**
         * @brief Scratch device array `slot` with room for `count` values, for one
         * call at a time (a staged result before its download): allocated at first
         * use, and again only for a request larger than any before, which only a
         * larger contact set makes. `upload_contacts(set, true)` gives them back.
         */
        T* scratch_device(int slot, std::size_t count);

        /** @brief The last body or frame Jacobian time derivative, `(6 * nv, batch)`
         * column-major.
         */
        const T* jacobian_time_derivative_device() const { return jacobian_derivative_; }

        /** @brief The last center-of-mass Jacobian time derivative, `(3 * nv, batch)`
         * column-major.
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
            std::vector<T>& ddq_dq, std::vector<T>& ddq_dv, std::vector<T>& ddq_dtau) const;

        // The same three into host memory of batch * nv * nv values each, which a
        // caller can allocate without initializing it (the download overwrites all of
        // it).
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
        void download_body_poses(std::vector<SE3<T>>& poses) const;

        // Host output is robot-major: poses[environment * num_frames + frame].
        void download_frame_poses(std::vector<SE3<T>>& poses) const;

        // Host output is robot-major, each robot's Jacobian column-major:
        // output[(environment * nv + column) * 6 + row].
        void download_jacobian(std::vector<T>& output) const;

        // The same into host memory of batch * 6 * nv values.
        void download_jacobian(T* output) const;

        // Center-of-mass results, robot-major. Vectors: output[environment * 3 +
        // component]; Jacobians (3 x nv, column-major): output[(environment * nv +
        // column) * 3 + row].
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

        // Time derivative of the last body/frame Jacobian: output[(environment * nv +
        // column) * 6 + row], like download_jacobian.
        void download_jacobian_time_derivative(std::vector<T>& output) const
        {
            download_center_of_mass_buffer(jacobian_derivative_, 6 * model_.nv,
                jacobian_derivative_valid_, output, "Jacobian time derivative");
        }

        // The same five into host memory of the sizes above (batch * 3 values for the
        // vectors, batch * 3 * nv or batch * 6 * nv for the Jacobians).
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
        void download_mass_matrix(std::vector<T>& output) const;

        // The same into host memory of batch * nv * nv values.
        void download_mass_matrix(T* output) const;

        void download_matrix(
            std::vector<T>& output, const T* source, bool valid, const char* label) const;

        void download_matrix(T* output, const T* source, bool valid, const char* label) const;

        void upload_state(const articulus::BatchState<T>& state);

        // One state array from host memory, robot-major ((batch, nq) for q, (batch,
        // nv) for v, a and tau): an algorithm that reads only some of them uploads
        // only those (CRBA and the kinematics only q). Uploading q, v or a
        // invalidates the computed state, as upload_state does; tau only the
        // accelerations, as upload_tau does.
        void upload_q(const T* values)
        {
            const std::size_t count = static_cast<std::size_t>(model_.nq) * batch_size_;
            articulus::detail::require_buffer(values, count, "CUDA q input");
            detail::copy_to_device(q_, values, count);
            invalidate_computed_state();
        }

        void upload_v(const T* values)
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            articulus::detail::require_buffer(values, count, "CUDA v input");
            detail::copy_to_device(v_device_, values, count);
            invalidate_computed_state();
        }

        void upload_a(const T* values)
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            articulus::detail::require_buffer(values, count, "CUDA a input");
            detail::copy_to_device(a_device_, values, count);
            invalidate_computed_state();
        }

        void upload_tau(const T* values)
        {
            const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
            articulus::detail::require_buffer(values, count, "CUDA tau input");
            detail::copy_to_device(tau_, values, count);
            generalized_accelerations_valid_ = false;
        }

        void download_state(articulus::BatchState<T>& state) const;

        void download_tau(articulus::BatchState<T>& state) const;

        void upload_tau(const articulus::BatchState<T>& state)
        {
            validate_state(state);
            detail::copy_to_device(tau_, state.tau.data(), state.tau.size());
            generalized_accelerations_valid_ = false;
        }

        void download_accelerations(articulus::BatchState<T>& state) const;

        // The same two downloads into host memory of (batch, nv), robot-major.
        void download_tau(T* output) const;

        void download_accelerations(T* output) const;

        // Host output is robot-major: values[environment * num_bodies + body].
        // Workspace motion is local by default. LocalWorldAligned converts the axes
        // while retaining the body's origin; World also moves the reference point to
        // the world origin, matching the CPU ReferenceFrame API.
        void download_body_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(v_, output, reference, body_velocities_valid_, "body velocities");
        }

        void download_body_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(
                a_, output, reference, body_accelerations_valid_, "body accelerations");
        }

        // Host output is robot-major: values[environment * num_frames + frame].
        void download_frame_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(
                frame_v_, output, reference, frame_velocities_valid_, "frame velocities");
        }

        void download_frame_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(
                frame_a_, output, reference, frame_accelerations_valid_, "frame accelerations");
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
        int automatic_center_of_mass_velocity_vjp_threads_ { };
        int automatic_center_of_mass_acceleration_vjp_threads_ { };
        int automatic_center_of_mass_jacobian_jvp_threads_ { };
        int automatic_center_of_mass_jacobian_vjp_threads_ { };
        int automatic_nonlinear_effects_threads_ { };
        int automatic_nonlinear_effects_jvp_threads_ { };
        int automatic_nonlinear_effects_vjp_threads_ { };
        // contact_jacobian, J_c^T lambda and the contact accelerations, with their
        // JVPs, VJPs, and multi-tangent primal kernels.
        int automatic_contact_threads_[9] { };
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
        int automatic_potential_energy_jvp_threads_ { };
        int automatic_kinetic_energy_threads_ { };
        int automatic_kinetic_energy_jvp_threads_ { };
        int automatic_jacobian_time_derivative_threads_ { };
        int automatic_body_jacobians_time_derivative_threads_ { };
        int automatic_frame_jacobians_time_derivative_threads_ { };
        int automatic_velocity_derivatives_threads_ { };
        int automatic_rnea_threads_ { };
        int automatic_forward_velocities_threads_ { };
        int automatic_update_frame_velocities_threads_ { };
        int automatic_forward_accelerations_threads_ { };
        int automatic_update_frame_accelerations_threads_ { };
        int automatic_aba_threads_ { };
        int automatic_aba_shared_threads_ { };
        // Robots per block of the block-scratch ABA/JVP/VJP launches (0: workspace
        // kernels), -1 until the first launch decides
        // (src/cuda/detail/block_scratch.hpp). ABA's, indexed by whether the inertias
        // are shared: each kernel instantiation raises its own shared memory limit,
        // so a cached count is valid only for the kernel it was decided with.
        int block_scratch_aba_robots_[2] { -1, -1 };
        int block_scratch_aba_jvp_robots_ { -1 };
        int block_scratch_aba_vjp_robots_ { -1 };
        // One cache per kernel instantiation: their register use, and so their best
        // block size, differ (the staged CRBA, the derivatives at rest, the factor
        // kernels' shared variant).
        int automatic_crba_threads_ { };
        int automatic_crba_staged_threads_ { };
        int automatic_configuration_integrate_threads_ { };
        // The step kernels (src/cuda/step.cu): update, its tangent and cotangent, and
        // the finish.
        int automatic_step_threads_[5] { };
        // The kept-factor ABA and its VJP (algorithm/cuda/detail/aba_factors.hpp),
        // and their block-scratch robots per block (as block_scratch_aba_robots_,
        // [kernel][shared]).
        int automatic_aba_factor_threads_[2][2] { }; // [forward, VJP][per-robot, shared]
        int automatic_aba_keep_state_threads_[2] { }; // [per-robot, shared]
        int automatic_inverse_mass_keep_state_threads_[2] { }; // [per-robot, shared]
        int automatic_mass_matvec_keep_state_threads_ { };
        int block_scratch_aba_factor_robots_[2][2] { { -1, -1 }, { -1, -1 } };
        // The kept-state RNEA and its VJP (algorithm/cuda/detail/rnea_state.hpp).
        int automatic_rnea_state_threads_[8] { };
        // The kept-factor inverse_mass_matvec and its VJP
        // (algorithm/cuda/detail/aba_factors.hpp).
        int automatic_inverse_mass_factor_threads_[2] { };
        // The configuration derivative kernels
        // (src/cuda/configuration_derivatives.cu): the JVP, VJP and dense Jacobians
        // of integrate, difference and interpolate.
        int automatic_configuration_derivative_threads_[9] { };
        int automatic_configuration_interpolate_threads_ { };
        int automatic_configuration_difference_threads_ { };
        int automatic_configuration_distance_threads_ { };
        int automatic_configuration_zero_threads_ { };
        int automatic_configuration_neutral_threads_ { };
        int automatic_configuration_random_threads_ { };
        int automatic_configuration_valid_threads_ { };
        // Whether each array, by BatchArray, is bound to caller memory, and the
        // batch's own allocation of each bound one (null for zero-size storage, so
        // not the binding's flag).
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
        detail::DeviceBuffer<SpatialTransform<T>> robot_Xtree_;
        detail::DeviceBuffer<T> robot_joint_inertia_tolerance_;
        // Model::joint_inertia_tolerance_geometry, for the device-side inertia
        // uploads.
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
        bool params_bound_ { false };
        bool has_external_forces_ { false };
        detail::DeviceBuffer<SE3<T>> frame_pose_;
        detail::DeviceBuffer<SpatialMotion<T>> joint_jacobian_;
        detail::DeviceBuffer<SpatialMotion<T>> joint_jacobian_rate_;
        detail::DeviceBuffer<T> jacobian_;
        // Time derivative of the last body/frame Jacobian, 6 x nv, like jacobian_.
        detail::DeviceBuffer<T> jacobian_derivative_;
        // Center of mass (allocated on first use), robot-major: vectors
        // out[environment * 3 + component]; the 3 x nv Jacobians column-major,
        // out[(environment * nv + column) * 3 + row].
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
        // The dense JVPs and VJPs (ensure_dense_derivative_storage): tangent
        // composites, and two 6 x nv arrays per robot for a mimic model's tree
        // layout.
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
        // One nv x nv matrix per robot of coordinate-major staging for the dense
        // derivative kernels (src/cuda/detail/staged_matrices.hpp).
        detail::DeviceBuffer<T> matrix_stage_;
        // JVP tangent scratch (allocated on first use): one spatial quantity per
        // body, like v_/a_/f_ above.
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
        // The attached contact set (upload_contacts): its host arrays, kept for the
        // tree batch, and their device copies; the forces, their tangents and the
        // VJPs' cotangents, robot * force_dimension + entry; and the per-body
        // scratch, allocated with the first set.
        int contact_count_ { };
        int contact_dimension_ { };
        // What the contact arrays hold room for: the largest set since the last
        // reallocation.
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
        // contact_view() in device memory, for
        // BatchWorkspaceView::contact_set_device.
        detail::DeviceBuffer<ContactSetView<T>> contact_view_device_;
        detail::DeviceBuffer<T> contact_forces_;
        detail::DeviceBuffer<T> contact_force_tangent_;
        bool has_contact_force_tangent_ { false };
        detail::DeviceBuffer<T> contact_force_bar_;
        detail::DeviceBuffer<SpatialForce<T>> contact_wrench_;
        detail::DeviceBuffer<SpatialForce<T>> contact_tangent_;
        detail::DeviceBuffer<SpatialMotion<T>> contact_motion_;
        // The constrained dynamics' scratch (ensure_constraint_storage): its frame
        // forces, bases and offsets, and in one array the step, base, coordinate
        // vectors, contact values and residuals; and the dense scratch
        // (ensure_constraint_dense_storage).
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
        // mass_matvec_vjp()/inverse_mass_matvec_vjp() scratch and I/O, allocated
        // together on first use (nv x batch each). inverse_mass_matvec_vjp_zero_v_ is
        // a persistent zero buffer (never written again after allocation):
        // mass_matvec_vjp has no v of its own, but its internal rnea() primal pass
        // still dereferences a real v pointer. inverse_mass_matvec_vjp_y_bar_ is
        // shared by both entry points (same role: a cotangent on the respective
        // function's own nv output). inverse_mass_matvec_vjp_tau0_ takes the M z that
        // inverse_mass_matvec_vjp's internal mass_matvec_vjp computes and discards.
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
        ReferenceFrame frame_velocity_target_reference_ { ReferenceFrame::Local };
        bool frame_acceleration_target_valid_ { false };
        int frame_acceleration_target_ { -1 };
        ReferenceFrame frame_acceleration_target_reference_ { ReferenceFrame::Local };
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

        static int checked_batch_size(int value);

        void validate_state(const articulus::BatchState<T>& state) const;

        void ensure_frame_pose_storage();

        // The batch of the tree layout has the same bodies, so it reads these arrays
        // instead of holding its own copies.
        void share_parameters_with_tree_batch();

        void check_robots(const std::vector<int>& robots) const;

        // The values and robot indices of a partial upload, sent to the device in one
        // transfer and then copied into place on the device.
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

            // `device` is the batch's staging buffer (staging_device), room for any
            // upload.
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

        // The staging buffer of the per-robot uploads, allocated at the first one
        // with room for the largest any upload needs (every robot's inertias and
        // tolerances, gravity, or two joint arrays) and the robot indices, so that no
        // upload allocates again.
        T* staging_device();

        // First per-robot upload: every robot starts from the model's values.
        void ensure_tolerance_overrides();
        void ensure_inertia_overrides();
        void ensure_placement_overrides();

        std::size_t joint_value_arrays() const;

        std::vector<int> all_robots() const;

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

        // The first upload starts every robot from the model's values, or from
        // `unset` when the model has none. The new values of all `arrays` then go to
        // the device in one transfer.
        void upload_joint_values(const std::vector<int>& robots,
            std::initializer_list<JointValues> arrays, std::size_t& stride);

        // The first upload of each of `arrays` starts every robot from the model's
        // values, or from `unset` when the model has none.
        void ensure_joint_values(std::initializer_list<JointValues> arrays, std::size_t& stride);

        // The device-side joint uploads: `sources[k]` holds the rows of `arrays[k]`.
        void upload_joint_values_device(const int* robots, int count,
            std::initializer_list<JointValues> arrays, std::initializer_list<const T*> sources,
            std::size_t& stride, cudaStream_t stream);

        void check_device_rows(const int* robots, int count) const;

        // The host copy of a device array of the model's.
        const std::vector<T>& joint_values_of(const T* shared) const;

        void ensure_gravity_override();

        void attach_contact_arrays(int count, int dimension, const std::vector<std::int32_t>& index,
            const std::vector<std::uint8_t>& flags,
            const std::vector<SpatialTransform<T>>& placement);

        void release_constraint_storage();

        // Every contact-sized array, the constrained dynamics' included, freed; they
        // are allocated again for the next set.
        void free_contact_storage();

        // No set attached; the arrays stay for the next one.
        void detach_contacts();

        // nv values per robot, robot-major.
        void require_coordinate_values(const std::vector<T>& values, const char* what) const;

        void require_contact_values(const std::vector<T>& values, const char* what) const;

        void ensure_external_force_storage();

        const T* external_forces_device() const
        {
            return has_external_forces_ ? external_forces_.get() : nullptr;
        }

        // JVP tangent scratch: one spatial quantity per body, allocated on first use
        // (plain rnea/aba/crba/inverse_mass_matrix never pay for it).
        void ensure_jvp_scratch_storage();

        // JVP tangent inputs (dq, dv, da, dtau), allocated together on first use.
        void ensure_jvp_input_storage();

        // VJP cotangent scratch: one spatial quantity per body, allocated on first
        // use (plain rnea/aba and the JVP algorithms never pay for it).
        void ensure_vjp_scratch_storage();

        // VJP cotangent inputs (tau_bar, a_bar), allocated together on first use.
        void ensure_vjp_input_storage();

        void ensure_external_force_tangent_storage();

        const T* external_force_tangent_device() const
        {
            return has_external_force_tangent_ ? external_force_tangent_.get() : nullptr;
        }

        void mark_body_poses();

        void require_body_poses() const;

        void require_body_velocities() const;

        void require_body_accelerations() const;

        void mark_frame_poses() { frame_poses_valid_ = true; }

        void mark_body_velocities();

        void mark_frame_velocities()
        {
            frame_velocities_valid_ = true;
            frame_velocity_target_valid_ = false;
            frame_velocity_target_ = -1;
            frame_velocity_target_reference_ = ReferenceFrame::Local;
        }

        void mark_frame_velocity_target(int frame, ReferenceFrame reference = ReferenceFrame::Local)
        {
            if (reference != ReferenceFrame::Local) {
                frame_velocities_valid_ = false;
            }
            frame_velocity_target_valid_ = true;
            frame_velocity_target_ = frame;
            frame_velocity_target_reference_ = reference;
        }

        void mark_body_accelerations();

        void mark_frame_accelerations()
        {
            frame_accelerations_valid_ = true;
            frame_acceleration_target_valid_ = false;
            frame_acceleration_target_ = -1;
            frame_acceleration_target_reference_ = ReferenceFrame::Local;
        }

        void mark_frame_acceleration_target(
            int frame, ReferenceFrame reference = ReferenceFrame::Local)
        {
            if (reference != ReferenceFrame::Local) {
                frame_accelerations_valid_ = false;
            }
            frame_acceleration_target_valid_ = true;
            frame_acceleration_target_ = frame;
            frame_acceleration_target_reference_ = reference;
        }

        void mark_generalized_accelerations() { generalized_accelerations_valid_ = true; }

        // `level` 0 drops every center-of-mass result (new poses), 1 the ones that
        // depend on the velocities, 2 only the acceleration.
        void invalidate_center_of_mass_results(int level);

        void mark_jacobian() { jacobian_valid_ = true; }

        void mark_jacobians() { jacobians_valid_ = true; }

        void invalidate_computed_state();

        void mark_mass_matrix() { mass_matrix_valid_ = true; }
        void mark_inverse_mass_matrix() { minv_valid_ = true; }
        void mark_rnea_derivatives() { rnea_derivatives_valid_ = true; }
        void mark_aba_derivatives() { aba_derivatives_valid_ = true; }

        std::size_t matrix_count() const
        {
            return static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_;
        }

        // Mimic-joint scratch: one contiguous region per environment for the cluster
        // ABA / Minv (zero-initialized, allocated on first use).
        void ensure_mimic_cluster_storage();

        void ensure_world_transform_storage();

        // World frame, Minv passes and the Minv output.
        void ensure_minv_storage();

        // The RNEA-derivative scratch, the dense JVPs' tangent composites and their
        // frame arrays.
        void ensure_dense_derivative_storage();

        // Everything above plus the RNEA-derivative scratch and outputs.
        void ensure_derivative_storage();

        // Allocated once, never resized: captured CUDA graphs keep the pointer.
        T* ensure_matrix_stage();

        void ensure_mass_matrix_storage();

        // The member holding `array` (the batch's own allocation, or the bound
        // memory).
        detail::DeviceBuffer<T>& array_member(BatchArray array);

        // The flag that makes `array` present to the algorithms (nullptr: always
        // read).
        bool* presence_flag(BatchArray array);

        // Unbinds the contact arrays: their size is the attached set's.
        void unbind_contact_arrays()
        {
            unbind(BatchArray::contact_forces);
            unbind(BatchArray::contact_force_tangents);
            unbind(BatchArray::contact_force_bar);
        }

        // Allocates the batch's own storage of `array` (and what is allocated with
        // it).
        void ensure_array_storage(BatchArray array);

        void ensure_center_of_mass_storage();

        void ensure_jacobian_rate_storage();

        void ensure_jacobian_derivative_storage();

        void ensure_jacobian_storage();

        void download_center_of_mass_buffer(const T* source, int per_environment, bool valid,
            std::vector<T>& output, const char* label) const;

        void download_center_of_mass_buffer(
            const T* source, int per_environment, bool valid, T* output, const char* label) const;

        // The workspace's per-body/per-frame device arrays hold item * batch + robot;
        // the host outputs are robot-major, values[robot * items + item].
        template <class U>
        static void to_robot_major(std::vector<U>& values, std::size_t items, std::size_t robots);

        void download_body_motions(const SpatialMotion<T>* source,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, bool valid,
            const char* label) const;

        // Host staging for a world-frame conversion: sized once, on the first such
        // download.
        const SE3<T>* download_poses(const SE3<T>* source, std::size_t count) const;

        void download_frame_motions(const SpatialMotion<T>* source,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, bool valid,
            const char* label) const;

        void download_target_frame_motion(const SpatialMotion<T>* source, int frame,
            std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, const char* label,
            bool acceleration) const;

        friend struct detail::BatchAccess;
    };

    extern template class DeviceModel<float>;
    extern template class DeviceModel<double>;
    extern template class Batch<float>;
    extern template class Batch<double>;

} // namespace articulus::cuda
