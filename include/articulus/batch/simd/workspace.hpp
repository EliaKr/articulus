#pragma once

// clang-format off
/**
 * @file workspace.hpp
 * @brief Packed CPU SIMD workspace and its reusable execution storage.
 */
// clang-format on

#include <articulus/algorithm/detail/subtree_columns.hpp>
#include <articulus/batch/simd/detail/aligned_allocator.hpp>
#include <articulus/batch/simd/detail/cpu_topology.hpp>
#include <articulus/batch/simd/detail/thread_pool.hpp>
#include <articulus/batch/simd/detail/workspace_scratch.hpp>
#include <articulus/model/model.hpp>
#include <articulus/simd/pack.hpp>
#include <articulus/spatial/reference.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Reusable packed CPU workspace for independent robot environments.
     *
     * SIMD lanes represent independent robots. The workspace owns the batch
     * shape, packed kinematics/dynamics scratch, and optional lazy derivative
     * storage. It is not safe for overlapping operations; its thread pool
     * parallelizes packed robot groups, not dependent body recursion levels.
     *
     * @tparam T Underlying scalar type.
     * @tparam Width Number of lanes in one packed group.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>> class Workspace
    {
    public:
        static_assert(Width > 0, "SIMD workspace width must be positive");

        using pack_type = Pack<T, Width>;
        using packed_pose_type = SE3<pack_type>;
        using packed_transform_type = SpatialTransform<pack_type>;

        using DerivativeStorage = detail::DerivativeStorage<T, Width>;
        using JvpStorage = detail::JvpStorage<T, Width>;
        using VjpStorage = detail::VjpStorage<T, Width>;
        using StepStorage = detail::StepStorage<T>;

        // Not thread-safe: call before parallel_for.
        JvpStorage& jvp_storage(int min_workers = 0)
        {
            const int need = min_workers > thread_pool_->thread_count()
                ? min_workers
                : thread_pool_->thread_count();
            if (!jvp_storage_.ready || jvp_storage_.workers < need) {
                const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
                const std::size_t packed = static_cast<std::size_t>(need);
                jvp_storage_.tangent_velocity.resize(bodies * packed);
                jvp_storage_.tangent_acceleration.resize(bodies * packed);
                jvp_storage_.tangent_force.resize(bodies * packed);
                jvp_storage_.tangent_u.resize(joint_dof_offset_.back() * packed);
                jvp_storage_.aba_failed.resize(static_cast<std::size_t>(packed_batch_size_));
                jvp_storage_.workers = need;
                jvp_storage_.ready = true;
            }
            return jvp_storage_;
        }

        // Not thread-safe: call before parallel_for.
        VjpStorage& vjp_storage()
        {
            if (!vjp_storage_.ready) {
                const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
                const std::size_t packed = static_cast<std::size_t>(thread_pool_->thread_count());
                vjp_storage_.velocity_cotangent.resize(bodies * packed);
                vjp_storage_.acceleration_cotangent.resize(bodies * packed);
                vjp_storage_.force_cotangent.resize(bodies * packed);
                const std::size_t flat = static_cast<std::size_t>(model_->nv())
                    * static_cast<std::size_t>(batch_size());
                vjp_storage_.mass_y.resize(flat);
                vjp_storage_.mass_x_bar.resize(flat);
                vjp_storage_.ready = true;
            }
            return vjp_storage_;
        }

        // Not thread-safe: call before parallel_for.
        StepStorage& step_storage()
        {
            if (!step_storage_.ready) {
                const std::size_t flat = static_cast<std::size_t>(model_->nv())
                    * static_cast<std::size_t>(batch_size());
                for (auto* array :
                    { &step_storage_.tau, &step_storage_.dtau, &step_storage_.a, &step_storage_.da,
                        &step_storage_.a_bar, &step_storage_.q_bar, &step_storage_.v_bar }) {
                    array->resize(flat);
                }
                step_storage_.ready = true;
            }
            return step_storage_;
        }

        // Not thread-safe: call before parallel_for.
        DerivativeStorage& minv_storage()
        {
            if (derivative_storage_.subtree.offset.empty()) {
                const std::size_t nv = static_cast<std::size_t>(model_->nv());
                const std::size_t packed = static_cast<std::size_t>(thread_pool_->thread_count());
                derivative_storage_.subtree = articulus::detail::build_subtree_columns(*model_);
                derivative_storage_.subtree_total = derivative_storage_.subtree.offset.back();
                derivative_storage_.subtree_force.resize(
                    static_cast<std::size_t>(derivative_storage_.subtree_total) * packed);
                derivative_storage_.minv_fcrb.resize(
                    static_cast<std::size_t>(derivative_storage_.subtree.carry_slots) * nv
                    * packed);
                derivative_storage_.minv_u.resize(nv * packed);
                derivative_storage_.minv_udinv.resize(nv * packed);
                derivative_storage_.minv.resize(nv * nv * packed);
            }
            return derivative_storage_;
        }

        DerivativeStorage& derivative_storage()
        {
            DerivativeStorage& storage = minv_storage();
            if (!storage.derivatives_ready) {
                const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
                const std::size_t nv = static_cast<std::size_t>(model_->nv());
                const std::size_t packed = static_cast<std::size_t>(thread_pool_->thread_count());
                storage.world_v.resize(bodies * packed);
                storage.world_a.resize(bodies * packed);
                storage.inertia6.resize(bodies * packed);
                storage.coriolis6.resize(bodies * packed);
                storage.tangent_inertia6.resize(bodies * packed);
                storage.tangent_coriolis6.resize(bodies * packed);
                storage.coord_c0.resize(nv * packed);
                storage.coord_dv.resize(nv * packed);
                storage.coord_e.resize(nv * packed);
                storage.dtau_dq.resize(nv * nv * packed);
                storage.dtau_dv.resize(nv * nv * packed);
                storage.acceleration.resize(nv * static_cast<std::size_t>(batch_size_));
                storage.derivatives_ready = true;
            }
            return storage;
        }

        // `threads == 1` keeps execution serial. `threads == 0` selects one
        // thread per physical core, capped by the number of packed robot groups
        // in this workspace.
        Workspace(const Model<T>& model, int batch_size, int threads = 1) :
            Workspace(model, batch_size, threads, ExternalThreadTeam { })
        { }

        // clang-format off
        /**
         * @brief A workspace that runs its jobs on `team` and starts no threads of its own.
         * @throws std::invalid_argument When `team` has no `parallel` or no threads.
         */
        // clang-format on
        Workspace(const Model<T>& model, int batch_size, ExternalThreadTeam team) :
            Workspace(model, batch_size, checked_team(team).threads, team)
        { }

    private:
        // `shared_pool`: run on that pool (the mimic tree workspace on its parent's, which never
        // runs at the same time) instead of starting one.
        Workspace(const Model<T>& model, int batch_size, int threads, ExternalThreadTeam team,
            detail::ThreadPool* shared_pool = nullptr) :
            model_(&model),
            batch_size_(batch_size),
            packed_batch_size_(checked_packed_batch_size(batch_size)),
            joint_dof_offset_(joint_offsets(model, 1)),
            joint_matrix_offset_(joint_offsets(model, 2)),
            scratch_slots_(checked_thread_count(threads, packed_batch_size_)),
            pack_block_stride_(pack_block_stride(model)),
            pack_blocks_(pack_block_stride_ * scratch_slots_),
            output_tiles_(output_tile_capacity(packed_batch_size_, scratch_slots_)),
            Xup_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            pose_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            frame_pose_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            Xtree_transform_(static_cast<std::size_t>(model.num_bodies())),
            frame_transform_(static_cast<std::size_t>(model.num_frames())),
            compact_inertia_(static_cast<std::size_t>(model.num_bodies())),
            joint_inertia_tolerance_(static_cast<std::size_t>(model.num_bodies())),
            gravity_ { pack_type(model.gravity().x), pack_type(model.gravity().y),

                pack_type(model.gravity().z) },

            joint_nv_(static_cast<std::size_t>(model.num_bodies())),
            joint_subspace_(static_cast<std::size_t>(model.num_bodies()) * 6),
            v_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            a_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            frame_v_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            frame_a_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            joint_jacobian_(static_cast<std::size_t>(model.num_bodies()) * 6 * packed_batch_size_),
            joint_jacobian_rate_(
                static_cast<std::size_t>(model.num_bodies()) * 6 * packed_batch_size_),
            com_subtree_mass_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            com_subtree_moment_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            com_subtree_moment_rate_(
                static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            c_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            f_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            articulated_inertia_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            crba_composite_inertia_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            world_transform_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            contact_wrench_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            contact_tangent_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            contact_motion_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            world_subspace_(static_cast<std::size_t>(model.nv()) * scratch_slots_),
            articulated_U_(static_cast<std::size_t>(joint_dof_offset_.back()) * scratch_slots_),
            articulated_bias_(static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            articulated_D_factor_(
                static_cast<std::size_t>(joint_matrix_offset_.back()) * scratch_slots_),
            articulated_D_inverse_scalar_(
                static_cast<std::size_t>(model.num_bodies()) * scratch_slots_),
            articulated_u_(static_cast<std::size_t>(joint_dof_offset_.back()) * scratch_slots_),
            own_thread_pool_(shared_pool != nullptr
                    ? nullptr
                    : std::make_unique<detail::ThreadPool>(
                          checked_thread_count(threads, packed_batch_size_), team)),
            thread_pool_(shared_pool != nullptr ? shared_pool : own_thread_pool_.get()),
            requested_threads_(threads),
            external_team_(team)
        {
            const ModelView<T> model_view = model.view();
            for (int body = 0; body < model.num_bodies(); ++body) {
                Xtree_transform_[static_cast<std::size_t>(body)]
                    = pack_transform(model.Xtree()[body]);
                compact_inertia_[static_cast<std::size_t>(body)]
                    = pack_compact_inertia(CompactInertia<T>::from(model.inertia()[body]));
                joint_inertia_tolerance_[static_cast<std::size_t>(body)]
                    = pack_type(model_view.joint_inertia_tolerance[body]);
                joint_nv_[static_cast<std::size_t>(body)] = model_view.joint_nv[body];
                for (int column = 0; column < 6; ++column) {
                    joint_subspace_[static_cast<std::size_t>(body) * 6 + column]
                        = pack_motion(model_view.joint_subspaces[body * 6 + column]);
                }
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                frame_transform_[static_cast<std::size_t>(frame)]
                    = pack_pose(model.frames()[frame].Xframe.to_pose());
            }
            pack_shared_joint_values(model.armature(), armature_);
            pack_shared_joint_values(model.damping(), damping_);
            pack_shared_joint_values(model.friction(), friction_);
            pack_shared_joint_values(model.friction_velocity(), friction_velocity_);
            use_shared_parameters();
            if (model.num_mimic_joints() > 0) {
                mimic_view_ = model_view;
                tree_model_ = std::make_unique<Model<T>>(model.independent_copy());
                // The same batch, so the same threads and per-worker scratch, on this pool.
                tree_workspace_ = std::unique_ptr<Workspace>(
                    new Workspace(*tree_model_, batch_size, threads, team, thread_pool_));
                const std::size_t batch = static_cast<std::size_t>(batch_size);
                tree_state_.nt = model.tree_nv();
                tree_state_.ntq = model.tree_nq();
                tree_state_.q.resize(static_cast<std::size_t>(model.tree_nq()) * batch);
                tree_state_.v.resize(static_cast<std::size_t>(model.tree_nv()) * batch);
                tree_state_.a.resize(static_cast<std::size_t>(model.tree_nv()) * batch);
                tree_state_.dense_a.resize(
                    static_cast<std::size_t>(model.tree_nv()) * model.tree_nv() * batch);
                tree_state_.dense_b.resize(
                    static_cast<std::size_t>(model.tree_nv()) * model.tree_nv() * batch);
                tree_state_.dense_c.resize(
                    static_cast<std::size_t>(model.tree_nv()) * model.tree_nv() * batch);
                tree_state_.reduced_a.resize(
                    static_cast<std::size_t>(model.nv()) * model.nv() * batch);
                tree_state_.reduced_b.resize(
                    static_cast<std::size_t>(model.nv()) * model.nv() * batch);
                tree_state_.dense_vectors.resize(
                    static_cast<std::size_t>(model.tree_nv()) * 3 * batch);
                tree_state_.dense_frames.resize(
                    static_cast<std::size_t>(model.tree_nv()) * 12 * batch);
                model.tree_coordinate_map(tree_state_.map, tree_state_.weight);
            }
        }

    public:
        const Model<T>& model() const { return *model_; }
        int batch_size() const { return batch_size_; }
        int packed_batch_size() const { return packed_batch_size_; }
        int scratch_slots() const { return scratch_slots_; }
        int thread_count() const { return thread_pool_->thread_count(); }

        int tangent_group_thread_count(int tasks) const
        {
            const int selected
                = requested_threads_ == 0 ? detail::physical_core_count() : requested_threads_;
            const int useful = tasks > 0 ? tasks : 1;
            return selected < useful ? selected : useful;
        }

        void ensure_tangent_group_workers(int workers)
        {
            if (workers <= thread_pool_->thread_count()) {
                return;
            }
            const std::size_t need_pack = pack_block_stride_ * static_cast<std::size_t>(workers);
            if (pack_blocks_.size() < need_pack) {
                pack_blocks_.resize(need_pack);
            }
            (void)jvp_storage(workers);
            if (!tangent_group_pool_ || tangent_group_pool_->thread_count() < workers) {
                tangent_group_pool_ = std::make_unique<detail::ThreadPool>(workers, external_team_);
            }
        }

        template <class Fn> void parallel_for_tangent_group(int tasks, Fn&& fn)
        {
            const int workers = tangent_group_thread_count(tasks);
            if (workers <= thread_pool_->thread_count()) {
                thread_pool_->parallel_for(tasks, std::forward<Fn>(fn));
                return;
            }
            ensure_tangent_group_workers(workers);
            tangent_group_pool_->parallel_for(tasks, std::forward<Fn>(fn));
        }

        /** @brief Whether the jobs run on an `ExternalThreadTeam`. */
        bool uses_external_team() const { return thread_pool_->uses_external_team(); }

        bool has_body_poses() const { return body_poses_valid_; }
        bool has_frame_poses() const { return frame_poses_valid_; }
        bool has_body_velocities() const { return body_velocities_valid_; }
        bool has_frame_velocities() const { return frame_velocities_valid_; }
        bool has_body_accelerations() const { return body_accelerations_valid_; }
        bool has_frame_accelerations() const { return frame_accelerations_valid_; }
        bool has_jacobians() const { return jacobians_valid_; }
        bool has_jacobian_rates() const { return jacobian_rates_valid_; }

        void mark_body_poses()
        {
            body_poses_valid_ = true;
            frame_poses_valid_ = false;
            body_velocities_valid_ = false;
            frame_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            frame_accelerations_valid_ = false;
            invalidate_jacobians();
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
            invalidate_jacobians();
        }

        void mark_frame_velocities() { frame_velocities_valid_ = true; }

        void mark_body_accelerations()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = true;
            frame_poses_valid_ = false;
            frame_velocities_valid_ = false;
            frame_accelerations_valid_ = false;
            invalidate_jacobians();
        }

        void mark_frame_accelerations() { frame_accelerations_valid_ = true; }

        void invalidate_body_state()
        {
            body_poses_valid_ = false;
            frame_poses_valid_ = false;
            body_velocities_valid_ = false;
            frame_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            frame_accelerations_valid_ = false;
            invalidate_jacobians();
        }

        void mark_jacobians() { jacobians_valid_ = true; }

        void mark_jacobian_rates() { jacobian_rates_valid_ = true; }

        void invalidate_jacobians()
        {
            jacobians_valid_ = false;
            jacobian_rates_valid_ = false;
        }

        // Room for the bodies a frame kinematics call visits (algorithm_core::frame_support).
        int* frame_support() { return frame_support_.data(); }

        // Room for `count` targets' support chains (algorithm_core::build_frame_chains and
        // build_body_chains): `count + 1` offsets, then `count * num_bodies` bodies. Grown to the
        // largest count seen.
        int* frame_chain_storage(int count)
        {
            const std::size_t needed
                = static_cast<std::size_t>(count) * (frame_support_.size() + 1) + 1;
            if (frame_chains_.size() < needed) {
                frame_chains_.resize(needed);
            }
            return frame_chains_.data();
        }

        // A worker's block for one pack's coordinate arrays (detail::PackBlock).
        T* pack_block(int worker)
        {
            return pack_blocks_.data() + pack_block_stride_ * static_cast<std::size_t>(worker);
        }

        // The end of pack_block(worker): its arrays, without the separation from the next one.
        const T* pack_block_end(int worker) const
        {
            return pack_blocks_.data() + pack_block_stride_ * static_cast<std::size_t>(worker)
                + (pack_block_stride_ - pack_block_separation);
        }

        // Staging for the large outputs of one pack (detail::for_each_output_tile), reserved with
        // the workspace for every worker: one pack of a humanoid's dense derivatives fits.
        static constexpr std::size_t output_tile_bytes = std::size_t(256) << 10;

        // Not thread-safe: call before parallel_for. `per_worker` values of that staging for each
        // worker, from the returned pointer on. Allocated with the workspace (output_tile_bytes per
        // worker); grows only for a model whose one pack of outputs exceeds that.
        T* output_tiles(std::size_t per_worker)
        {
            const std::size_t size
                = per_worker * static_cast<std::size_t>(thread_pool_->thread_count());
            if (output_tiles_.size() < size) {
                output_tiles_.resize(size);
            }
            return output_tiles_.data();
        }

        template <class Function> void parallel_for(int count, Function&& function) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (count < 0) {
                throw std::invalid_argument("SIMD parallel-for count cannot be negative");
            }
#endif
            thread_pool_->parallel_for(count, std::forward<Function>(function));
        }

        template <class Function> void parallel_for_dynamic(int count, Function&& function) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (count < 0) {
                throw std::invalid_argument("SIMD parallel-for count cannot be negative");
            }
#endif
            thread_pool_->parallel_for_dynamic(count, std::forward<Function>(function));
        }

        // Packed state is traversed pack-major: one SIMD pack walks the complete
        // kinematic tree before the next pack is started. The dynamics algorithms
        // keep all of it in one block per worker instead of one per pack, which
        // they pass here in place of the pack, so a pack's scratch is still in
        // cache when it is read back and whole batches do not go through memory.
        // f_, the articulated-body arrays, crba_composite_inertia_, world_transform_
        // and world_subspace_ only exist per worker.
        std::size_t body_index(int body, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * model_->num_bodies() + body;
        }

        std::size_t frame_index(int frame, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * model_->num_frames() + frame;
        }

        std::size_t joint_jacobian_index(int body, int column, int packed_robot) const
        {
            return (static_cast<std::size_t>(packed_robot) * model_->num_bodies() + body) * 6
                + column;
        }

        // ABA joint scratch is packed per robot group: U and u hold `nv` entries
        // per body, D holds an `nv x nv` factor per body.
        std::size_t articulated_U_index(int body, int column, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * joint_dof_offset_.back()
                + joint_dof_offset_[static_cast<std::size_t>(body)] + column;
        }

        std::size_t articulated_D_index(int body, int row, int column, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * joint_matrix_offset_.back()
                + joint_matrix_offset_[static_cast<std::size_t>(body)]
                + row * joint_nv_[static_cast<std::size_t>(body)] + column;
        }

        // Entries of U (and u) and of D per robot group, the strides of the two indices above.
        std::size_t articulated_U_count() const { return joint_dof_offset_.back(); }
        std::size_t articulated_D_count() const { return joint_matrix_offset_.back(); }

        packed_transform_type* Xup_data() { return Xup_.data(); }
        const packed_transform_type* Xup_data() const { return Xup_.data(); }
        packed_pose_type* pose_data() { return pose_.data(); }
        const packed_pose_type* pose_data() const { return pose_.data(); }
        packed_pose_type* frame_pose_data() { return frame_pose_.data(); }
        const packed_pose_type* frame_pose_data() const { return frame_pose_.data(); }

        const packed_transform_type* Xtree_transform_data() const
        {
            return Xtree_transform_.data();
        }

        ARTICULUS_FORCEINLINE const packed_transform_type& xtree_transform(
            int body, int packed_robot) const
        {
            return Xtree_transform_view_[static_cast<std::size_t>(packed_robot) * placement_stride_
                + body];
        }

        const packed_pose_type* frame_transform_data() const { return frame_transform_.data(); }

        // One packed robot's parameters: the model's own, or its per-robot values once uploaded.
        ARTICULUS_FORCEINLINE const CompactInertia<pack_type>& compact_inertia(
            int body, int packed_robot) const
        {
            return compact_inertia_view_[static_cast<std::size_t>(packed_robot) * inertia_stride_
                + body];
        }

        ARTICULUS_FORCEINLINE SpatialInertia<pack_type> spatial_inertia(
            int body, int packed_robot) const
        {
            return compact_inertia(body, packed_robot).expand();
        }

        ARTICULUS_FORCEINLINE SpatialMatrix6<pack_type> inertia_matrix(
            int body, int packed_robot) const
        {
            return SpatialMatrix6<pack_type>::from_inertia(spatial_inertia(body, packed_robot));
        }

        const pack_type& joint_inertia_tolerance(int body, int packed_robot) const
        {
            return joint_inertia_tolerance_view_[static_cast<std::size_t>(packed_robot)
                    * tolerance_stride_
                + body];
        }

        SpatialMotion<pack_type> root_acceleration(int packed_robot) const
        {
            const Vec3<pack_type>& gravity
                = gravity_view_[static_cast<std::size_t>(packed_robot) * gravity_stride_];
            return { { }, { -gravity.x, -gravity.y, -gravity.z } };
        }

        // clang-format off
        /**
         * @brief Give every robot its own body inertias, without changing the model.
         *
         * The first upload allocates the ten numbers of an inertia and one tolerance per body and
         * robot; until then all robots share the model's values at no cost.
         *
         * @param inertias `inertias[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong, an inertia is not finite, or a
         * mass is negative.
         */
        // clang-format on
        void upload_inertias(
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (inertias.size() != bodies * batch_size_) {
                throw std::invalid_argument("SIMD inertias need one entry per body and robot");
            }
            for (const SpatialInertia<T>& inertia : inertias) {
                articulus::detail::check_body_inertia(inertia, validate_physical);
            }
            ensure_inertia_overrides();
            const int full_packs = batch_size_ / Width;
            std::vector<T> tolerances(bodies * static_cast<std::size_t>(Width));
            std::vector<SpatialTransform<T>> robot_xtree;
            if (placement_stride_ != 0) {
                robot_xtree.resize(bodies);
            }
            for (int packed = 0; packed < full_packs; ++packed) {
                const int base_robot = packed * Width;
                for (int lane = 0; lane < Width; ++lane) {
                    const SpatialTransform<T>* xtree = nullptr;
                    if (placement_stride_ != 0) {
                        extract_robot_xtrees(base_robot + lane, robot_xtree.data());
                        xtree = robot_xtree.data();
                    }
                    model_->joint_inertia_tolerances(
                        inertias.data() + static_cast<std::size_t>(base_robot + lane) * bodies, 1,
                        xtree, 1, tolerances.data() + static_cast<std::size_t>(lane) * bodies, 1);
                }
                const std::size_t pack_base = static_cast<std::size_t>(packed) * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    alignas(64) T mass[Width], cx[Width], cy[Width], cz[Width];
                    alignas(64) T xx[Width], xy[Width], xz[Width], yy[Width], yz[Width], zz[Width];
                    alignas(64) T tol[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        const CompactInertia<T> ci = CompactInertia<T>::from(
                            inertias[static_cast<std::size_t>(base_robot + lane) * bodies + body]);
                        mass[lane] = ci.mass;
                        cx[lane] = ci.center.x;
                        cy[lane] = ci.center.y;
                        cz[lane] = ci.center.z;
                        xx[lane] = ci.xx;
                        xy[lane] = ci.xy;
                        xz[lane] = ci.xz;
                        yy[lane] = ci.yy;
                        yz[lane] = ci.yz;
                        zz[lane] = ci.zz;
                        tol[lane] = tolerances[static_cast<std::size_t>(lane) * bodies + body];
                    }
                    CompactInertia<pack_type>& dst = robot_compact_inertia_[pack_base + body];
                    dst.mass = pack_type::load(mass);
                    dst.center.x = pack_type::load(cx);
                    dst.center.y = pack_type::load(cy);
                    dst.center.z = pack_type::load(cz);
                    dst.xx = pack_type::load(xx);
                    dst.xy = pack_type::load(xy);
                    dst.xz = pack_type::load(xz);
                    dst.yy = pack_type::load(yy);
                    dst.yz = pack_type::load(yz);
                    dst.zz = pack_type::load(zz);
                    robot_joint_inertia_tolerance_[pack_base + body] = pack_type::load(tol);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                set_robot_inertias(robot,
                    inertias.data() + static_cast<std::size_t>(robot) * bodies, 1,
                    tolerances.data());
            }
        }

        // clang-format off
        /**
         * @brief `upload_inertias` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param inertias `inertias[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_inertias(const std::vector<int>& robots,
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (inertias.size() != bodies * robots.size()) {
                throw std::invalid_argument("SIMD inertias need one entry per body and robot");
            }
            for (const SpatialInertia<T>& inertia : inertias) {
                articulus::detail::check_body_inertia(inertia, validate_physical);
            }
            check_robots(robots);
            ensure_inertia_overrides();
            std::vector<T> tolerance(bodies);
            for (std::size_t i = 0; i < robots.size(); ++i) {
                set_robot_inertias(robots[i], inertias.data() + i * bodies, 1, tolerance.data());
            }
        }

        // clang-format off
        /**
         * @brief Give every robot its own fixed body placements (`Xtree`), without changing the
         * model.
         *
         * The first upload allocates the per-robot transforms and updates the ABA positivity
         * floors; until then all robots share the model's placements at zero cost.
         *
         * @param placements Child-to-parent poses at zero joint position,
         * `placements[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong, a placement is not finite, or a
         * rotation is not proper.
         */
        // clang-format on
        void upload_placements(const std::vector<SE3<T>>& placements)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (placements.size() != bodies * batch_size_) {
                throw std::invalid_argument("SIMD placements need one entry per body and robot");
            }
            std::vector<SpatialTransform<T>> xtrees;
            xtrees.reserve(placements.size());
            for (const SE3<T>& pose : placements) {
                const SpatialTransform<T> xtree = SpatialTransform<T>::from_pose(pose);
                articulus::detail::check_placement(xtree, "SIMD body placement");
                xtrees.push_back(xtree);
            }
            ensure_placement_overrides();
            const int full_packs = batch_size_ / Width;
            std::vector<T> tolerances(bodies * static_cast<std::size_t>(Width));
            std::vector<SpatialInertia<T>> robot_inertia;
            if (inertia_stride_ != 0) {
                robot_inertia.resize(bodies);
            }
            for (int packed = 0; packed < full_packs; ++packed) {
                const int base_robot = packed * Width;
                for (int lane = 0; lane < Width; ++lane) {
                    const SpatialInertia<T>* inertias = model_->inertia().data();
                    if (inertia_stride_ != 0) {
                        extract_robot_inertias(base_robot + lane, robot_inertia.data());
                        inertias = robot_inertia.data();
                    }
                    model_->joint_inertia_tolerances(inertias, 1,
                        xtrees.data() + static_cast<std::size_t>(base_robot + lane) * bodies, 1,
                        tolerances.data() + static_cast<std::size_t>(lane) * bodies, 1);
                }
                const std::size_t pack_base = static_cast<std::size_t>(packed) * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    alignas(64) T E[9][Width];
                    alignas(64) T r[3][Width];
                    alignas(64) T tol[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        const SpatialTransform<T>& xtree
                            = xtrees[static_cast<std::size_t>(base_robot + lane) * bodies + body];
                        for (int entry = 0; entry < 9; ++entry) {
                            E[entry][lane] = xtree.E.v[entry];
                        }
                        r[0][lane] = xtree.r.x;
                        r[1][lane] = xtree.r.y;
                        r[2][lane] = xtree.r.z;
                        tol[lane] = tolerances[static_cast<std::size_t>(lane) * bodies + body];
                    }
                    packed_transform_type& dst = robot_Xtree_transform_[pack_base + body];
                    for (int entry = 0; entry < 9; ++entry) {
                        dst.E.v[entry] = pack_type::load(E[entry]);
                    }
                    dst.r.x = pack_type::load(r[0]);
                    dst.r.y = pack_type::load(r[1]);
                    dst.r.z = pack_type::load(r[2]);
                    robot_joint_inertia_tolerance_[pack_base + body] = pack_type::load(tol);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                set_robot_placements(robot,
                    xtrees.data() + static_cast<std::size_t>(robot) * bodies, tolerances.data());
            }
            invalidate_body_state();
        }

        // clang-format off
        /**
         * @brief `upload_placements` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param placements `placements[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_placements(
            const std::vector<int>& robots, const std::vector<SE3<T>>& placements)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (placements.size() != bodies * robots.size()) {
                throw std::invalid_argument("SIMD placements need one entry per body and robot");
            }
            std::vector<SpatialTransform<T>> xtrees;
            xtrees.reserve(placements.size());
            for (const SE3<T>& pose : placements) {
                const SpatialTransform<T> xtree = SpatialTransform<T>::from_pose(pose);
                articulus::detail::check_placement(xtree, "SIMD body placement");
                xtrees.push_back(xtree);
            }
            check_robots(robots);
            ensure_placement_overrides();
            std::vector<T> tolerance(bodies);
            for (std::size_t i = 0; i < robots.size(); ++i) {
                set_robot_placements(robots[i], xtrees.data() + i * bodies, tolerance.data());
            }
            invalidate_body_state();
        }

        // clang-format off
        /**
         * @brief Give every robot its own fixed body placement translations (`Xtree.r`), keeping
         * the current placement rotations unchanged.
         * @param translations `translations[robot * num_bodies + body]`.
         * @throws std::invalid_argument When the size is wrong or a vector is not finite.
         */
        // clang-format on
        void upload_translations(const std::vector<Vec3<T>>& translations)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (translations.size() != bodies * batch_size_) {
                throw std::invalid_argument("SIMD translations need one entry per body and robot");
            }
            for (const Vec3<T>& offset : translations) {
                articulus::detail::check_finite_vector(offset, "body translation");
            }
            ensure_placement_overrides();
            std::vector<T> tolerance(bodies);
            for (int robot = 0; robot < batch_size_; ++robot) {
                set_robot_translations(robot,
                    translations.data() + static_cast<std::size_t>(robot) * bodies,
                    tolerance.data());
            }
            invalidate_body_state();
        }

        // clang-format off
        /**
         * @brief `upload_translations` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param translations `translations[i * num_bodies + body]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_translations(
            const std::vector<int>& robots, const std::vector<Vec3<T>>& translations)
        {
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            if (translations.size() != bodies * robots.size()) {
                throw std::invalid_argument("SIMD translations need one entry per body and robot");
            }
            for (const Vec3<T>& offset : translations) {
                articulus::detail::check_finite_vector(offset, "body translation");
            }
            check_robots(robots);
            ensure_placement_overrides();
            std::vector<T> tolerance(bodies);
            for (std::size_t i = 0; i < robots.size(); ++i) {
                set_robot_translations(
                    robots[i], translations.data() + i * bodies, tolerance.data());
            }
            invalidate_body_state();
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
                throw std::invalid_argument("SIMD gravity needs one entry per robot");
            }
            for (const Vec3<T>& value : gravity) {
                articulus::detail::check_finite_vector(value, "gravity");
            }
            ensure_gravity_overrides();
            const std::size_t count = gravity.size();
            const std::size_t width = static_cast<std::size_t>(Width);
            const std::size_t full_packs = count / width;
            for (std::size_t packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = packed * width;
                alignas(64) T gx[Width], gy[Width], gz[Width];
                for (std::size_t lane = 0; lane < width; ++lane) {
                    const Vec3<T>& g = gravity[base_robot + lane];
                    gx[lane] = g.x;
                    gy[lane] = g.y;
                    gz[lane] = g.z;
                }
                Vec3<pack_type>& dst = robot_gravity_[packed];
                dst.x = pack_type::load(gx);
                dst.y = pack_type::load(gy);
                dst.z = pack_type::load(gz);
            }
            for (std::size_t robot = full_packs * width; robot < count; ++robot) {
                Vec3<pack_type>& packed = robot_gravity_[robot / width];
                const int lane = static_cast<int>(robot % width);
                const Vec3<T>& g = gravity[robot];
                set_lane(packed.x, lane, g.x);
                set_lane(packed.y, lane, g.y);
                set_lane(packed.z, lane, g.z);
            }
        }

        // clang-format off
        /**
         * @brief `upload_gravity` for some robots only; the others keep their values.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_gravity(const std::vector<int>& robots, const std::vector<Vec3<T>>& gravity)
        {
            if (gravity.size() != robots.size()) {
                throw std::invalid_argument("SIMD gravity needs one entry per robot");
            }
            for (const Vec3<T>& value : gravity) {
                articulus::detail::check_finite_vector(value, "gravity");
            }
            check_robots(robots);
            ensure_gravity_overrides();
            for (std::size_t i = 0; i < robots.size(); ++i) {
                Vec3<pack_type>& packed
                    = robot_gravity_[static_cast<std::size_t>(robots[i] / Width)];
                const int lane = robots[i] % Width;
                set_lane(packed.x, lane, gravity[i].x);
                set_lane(packed.y, lane, gravity[i].y);
                set_lane(packed.z, lane, gravity[i].z);
            }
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
            upload_all_joint_values(armature, "armature", false, robot_armature_, armature_, T(0),
                armature_view_, armature_stride_);
        }

        // clang-format off
        /**
         * @brief `upload_armature` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param armature `armature[i * nv + coordinate]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_armature(const std::vector<int>& robots, const std::vector<T>& armature)
        {
            upload_joint_values(robots, armature, "armature", false, robot_armature_, armature_,
                T(0), armature_view_, armature_stride_);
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
            upload_all_joint_values(damping, "damping", false, robot_damping_, damping_, T(0),
                damping_view_, damping_stride_);
        }

        // clang-format off
        /**
         * @brief `upload_damping` for some robots only; the others keep their values.
         * @param robots The robots to change, each at most once.
         * @param damping `damping[i * nv + coordinate]` for `robots[i]`.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_damping(const std::vector<int>& robots, const std::vector<T>& damping)
        {
            upload_joint_values(robots, damping, "damping", false, robot_damping_, damping_, T(0),
                damping_view_, damping_stride_);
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
            const std::size_t robots = static_cast<std::size_t>(batch_size_);
            check_joint_values_array(robots, velocity_scale, "friction velocity scale", true);
            check_joint_values_array(robots, friction, "friction", false);
            // Both per-robot arrays first: the friction is in use only with its velocity scale,
            // so an allocation that throws must leave neither published.
            const std::size_t entries = static_cast<std::size_t>(packed_batch_size_)
                * static_cast<std::size_t>(model_->nv());
            robot_friction_.reserve(entries);
            robot_friction_velocity_.reserve(entries);
            write_all_joint_values(
                friction, robot_friction_, friction_, T(0), friction_view_, friction_stride_);
            std::size_t velocity_stride = 0;
            write_all_joint_values(velocity_scale, robot_friction_velocity_, friction_velocity_,
                T(1), friction_velocity_view_, velocity_stride);
        }

        // clang-format off
        /**
         * @brief `upload_friction` for some robots only; the others keep their values.
         * @throws std::invalid_argument As above, or when a robot is not in the batch or repeats.
         */
        // clang-format on
        void upload_friction(const std::vector<int>& robots, const std::vector<T>& friction,
            const std::vector<T>& velocity_scale)
        {
            check_joint_values_array(
                robots.size(), velocity_scale, "friction velocity scale", true);
            check_joint_values_array(robots.size(), friction, "friction", false);
            check_robots(robots);
            // Both per-robot arrays first: the friction is in use only with its velocity scale,
            // so an allocation that throws must leave neither published.
            const std::size_t entries = static_cast<std::size_t>(packed_batch_size_)
                * static_cast<std::size_t>(model_->nv());
            robot_friction_.reserve(entries);
            robot_friction_velocity_.reserve(entries);
            write_joint_values(robots, friction, robot_friction_, friction_, T(0), friction_view_,
                friction_stride_);
            std::size_t velocity_stride = 0;
            write_joint_values(robots, velocity_scale, robot_friction_velocity_, friction_velocity_,
                T(1), friction_velocity_view_, velocity_stride);
        }

        bool has_armature() const { return armature_view_ != nullptr; }

        bool has_friction_velocity() const { return friction_velocity_view_ != nullptr; }

        pack_type friction_velocity(int coordinate, int packed_robot) const
        {
            return friction_velocity_view_[static_cast<std::size_t>(packed_robot) * friction_stride_
                + coordinate];
        }

        bool has_passive_joint_torque() const
        {
            return damping_view_ != nullptr || friction_view_ != nullptr;
        }

        pack_type armature(int coordinate, int packed_robot) const
        {
            return armature_view_ != nullptr
                ? armature_view_[static_cast<std::size_t>(packed_robot) * armature_stride_
                      + coordinate]
                : pack_type(T(0));
        }

        // D v + F v / sqrt(v^2 + s^2), see ModelView::joint_passive_torque.
        pack_type passive_joint_torque(int coordinate, int packed_robot, pack_type velocity) const
        {
            pack_type result(T(0));
            if (damping_view_ != nullptr) {
                result += damping_view_[static_cast<std::size_t>(packed_robot) * damping_stride_
                              + coordinate]
                    * velocity;
            }
            if (friction_view_ != nullptr) {
                const std::size_t index
                    = static_cast<std::size_t>(packed_robot) * friction_stride_ + coordinate;
                const pack_type scale = friction_velocity_view_[index];
                result += friction_view_[index] * velocity
                    / math::sqrt(velocity * velocity + scale * scale);
            }
            return result;
        }

        // D + F s^2 / (v^2 + s^2)^(3/2), see ModelView::joint_passive_slope.
        pack_type passive_joint_slope(int coordinate, int packed_robot, pack_type velocity) const
        {
            pack_type result(T(0));
            if (damping_view_ != nullptr) {
                result += damping_view_[static_cast<std::size_t>(packed_robot) * damping_stride_
                    + coordinate];
            }
            if (friction_view_ != nullptr) {
                const std::size_t index
                    = static_cast<std::size_t>(packed_robot) * friction_stride_ + coordinate;
                const pack_type scale = friction_velocity_view_[index];
                const pack_type squared = velocity * velocity + scale * scale;
                result += friction_view_[index] * scale * scale / (squared * math::sqrt(squared));
            }
            return result;
        }

        /** @brief Zero-allocation pack of pre-compacted per-robot inertias `(B, nb)` and optional
         * tolerances. */
        void upload_compact_inertias_raw(const CompactInertia<T>* inertias, const T* tolerances)
        {
            ensure_inertia_overrides();
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                const std::size_t pack_base = static_cast<std::size_t>(packed) * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    alignas(64) T mass[Width], cx[Width], cy[Width], cz[Width];
                    alignas(64) T xx[Width], xy[Width], xz[Width], yy[Width], yz[Width], zz[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        const CompactInertia<T>& ci = inertias[(base_robot + lane) * bodies + body];
                        mass[lane] = ci.mass;
                        cx[lane] = ci.center.x;
                        cy[lane] = ci.center.y;
                        cz[lane] = ci.center.z;
                        xx[lane] = ci.xx;
                        xy[lane] = ci.xy;
                        xz[lane] = ci.xz;
                        yy[lane] = ci.yy;
                        yz[lane] = ci.yz;
                        zz[lane] = ci.zz;
                    }
                    CompactInertia<pack_type>& dst = robot_compact_inertia_[pack_base + body];
                    dst.mass = pack_type::load(mass);
                    dst.center.x = pack_type::load(cx);
                    dst.center.y = pack_type::load(cy);
                    dst.center.z = pack_type::load(cz);
                    dst.xx = pack_type::load(xx);
                    dst.xy = pack_type::load(xy);
                    dst.xz = pack_type::load(xz);
                    dst.yy = pack_type::load(yy);
                    dst.yz = pack_type::load(yz);
                    dst.zz = pack_type::load(zz);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                const std::size_t packed = static_cast<std::size_t>(robot / Width);
                const int lane = robot % Width;
                const std::size_t base = packed * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    const CompactInertia<T>& ci
                        = inertias[static_cast<std::size_t>(robot) * bodies + body];
                    CompactInertia<pack_type>& dst = robot_compact_inertia_[base + body];
                    set_lane(dst.mass, lane, ci.mass);
                    set_lane(dst.center.x, lane, ci.center.x);
                    set_lane(dst.center.y, lane, ci.center.y);
                    set_lane(dst.center.z, lane, ci.center.z);
                    set_lane(dst.xx, lane, ci.xx);
                    set_lane(dst.xy, lane, ci.xy);
                    set_lane(dst.xz, lane, ci.xz);
                    set_lane(dst.yy, lane, ci.yy);
                    set_lane(dst.yz, lane, ci.yz);
                    set_lane(dst.zz, lane, ci.zz);
                }
            }
            if (tolerances != nullptr) {
                upload_tolerances_raw(tolerances);
            }
            invalidate_body_state();
        }

        /** @brief Zero-allocation pack of pre-compacted per-robot SpatialTransforms `(B, nb)` and
         * optional tolerances. */
        void upload_packed_placements_raw(const SpatialTransform<T>* xtrees, const T* tolerances)
        {
            ensure_placement_overrides();
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                const std::size_t pack_base = static_cast<std::size_t>(packed) * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    alignas(64) T ev[9][Width];
                    alignas(64) T rx[Width], ry[Width], rz[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        const SpatialTransform<T>& xt = xtrees[(base_robot + lane) * bodies + body];
                        for (int k = 0; k < 9; ++k) {
                            ev[k][lane] = xt.E.v[k];
                        }
                        rx[lane] = xt.r.x;
                        ry[lane] = xt.r.y;
                        rz[lane] = xt.r.z;
                    }
                    packed_transform_type& dst = robot_Xtree_transform_[pack_base + body];
                    for (int k = 0; k < 9; ++k) {
                        dst.E.v[k] = pack_type::load(ev[k]);
                    }
                    dst.r.x = pack_type::load(rx);
                    dst.r.y = pack_type::load(ry);
                    dst.r.z = pack_type::load(rz);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                const std::size_t packed = static_cast<std::size_t>(robot / Width);
                const int lane = robot % Width;
                const std::size_t base = packed * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    const SpatialTransform<T>& xt
                        = xtrees[static_cast<std::size_t>(robot) * bodies + body];
                    packed_transform_type& dst = robot_Xtree_transform_[base + body];
                    for (int k = 0; k < 9; ++k) {
                        set_lane(dst.E.v[k], lane, xt.E.v[k]);
                    }
                    set_lane(dst.r.x, lane, xt.r.x);
                    set_lane(dst.r.y, lane, xt.r.y);
                    set_lane(dst.r.z, lane, xt.r.z);
                }
            }
            if (tolerances != nullptr) {
                upload_tolerances_raw(tolerances);
            }
            invalidate_body_state();
        }

        /** @brief Zero-allocation pack of pre-computed per-robot ABA tolerances `(B, nb)`. */
        void upload_tolerances_raw(const T* tolerances)
        {
            ensure_tolerance_overrides();
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                const std::size_t pack_base = static_cast<std::size_t>(packed) * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    alignas(64) T tol[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        tol[lane] = tolerances[(base_robot + lane) * bodies + body];
                    }
                    robot_joint_inertia_tolerance_[pack_base + body] = pack_type::load(tol);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                const std::size_t packed = static_cast<std::size_t>(robot / Width);
                const int lane = robot % Width;
                const std::size_t base = packed * bodies;
                for (std::size_t body = 0; body < bodies; ++body) {
                    set_lane(robot_joint_inertia_tolerance_[base + body], lane,
                        tolerances[static_cast<std::size_t>(robot) * bodies + body]);
                }
            }
        }

        /** @brief Zero-allocation pack of per-robot gravity `(B, 3)`. */
        void upload_gravity_raw(const T* gravity)
        {
            ensure_gravity_overrides();
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                alignas(64) T gx[Width], gy[Width], gz[Width];
                for (int lane = 0; lane < Width; ++lane) {
                    const T* g = gravity + (base_robot + lane) * 3;
                    gx[lane] = g[0];
                    gy[lane] = g[1];
                    gz[lane] = g[2];
                }
                Vec3<pack_type>& dst = robot_gravity_[static_cast<std::size_t>(packed)];
                dst.x = pack_type::load(gx);
                dst.y = pack_type::load(gy);
                dst.z = pack_type::load(gz);
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                Vec3<pack_type>& dst = robot_gravity_[static_cast<std::size_t>(robot / Width)];
                const int lane = robot % Width;
                const T* g = gravity + static_cast<std::size_t>(robot) * 3;
                set_lane(dst.x, lane, g[0]);
                set_lane(dst.y, lane, g[1]);
                set_lane(dst.z, lane, g[2]);
            }
        }

        void upload_armature_raw(const T* values)
        {
            write_all_joint_values_raw(
                values, robot_armature_, armature_, T(0), armature_view_, armature_stride_);
        }

        void upload_damping_raw(const T* values)
        {
            write_all_joint_values_raw(
                values, robot_damping_, damping_, T(0), damping_view_, damping_stride_);
        }

        void upload_friction_raw(const T* friction, const T* velocity_scale)
        {
            write_all_joint_values_raw(
                friction, robot_friction_, friction_, T(0), friction_view_, friction_stride_);
            std::size_t velocity_stride = 0;
            write_all_joint_values_raw(velocity_scale, robot_friction_velocity_, friction_velocity_,
                T(1), friction_velocity_view_, velocity_stride);
        }

        /** @brief Back to the model's values for all robots; frees the uploads. */
        void clear_parameter_overrides()
        {
            std::vector<CompactInertia<pack_type>>().swap(robot_compact_inertia_);
            std::vector<packed_transform_type>().swap(robot_Xtree_transform_);
            std::vector<pack_type>().swap(robot_joint_inertia_tolerance_);
            std::vector<Vec3<pack_type>>().swap(robot_gravity_);
            std::vector<pack_type>().swap(robot_armature_);
            std::vector<pack_type>().swap(robot_damping_);
            std::vector<pack_type>().swap(robot_friction_);
            std::vector<pack_type>().swap(robot_friction_velocity_);
            use_shared_parameters();
            share_parameters_with_tree_workspace();
            invalidate_body_state();
        }

        /** @brief Bytes held by the per-robot uploads (zero until the first upload). */
        std::size_t parameter_override_bytes() const
        {
            return robot_compact_inertia_.size() * sizeof(CompactInertia<pack_type>)
                + robot_Xtree_transform_.size() * sizeof(packed_transform_type)
                + robot_joint_inertia_tolerance_.size() * sizeof(pack_type)
                + robot_gravity_.size() * sizeof(Vec3<pack_type>)
                + (robot_armature_.size() + robot_damping_.size() + robot_friction_.size()
                      + robot_friction_velocity_.size())
                * sizeof(pack_type);
        }

        const int* joint_nv_data() const { return joint_nv_.data(); }

        SpatialMotion<pack_type>* joint_subspace_data(int body)
        {
            return joint_subspace_.data() + static_cast<std::size_t>(body) * 6;
        }

        const SpatialMotion<pack_type>* joint_subspace_data(int body) const
        {
            return joint_subspace_.data() + static_cast<std::size_t>(body) * 6;
        }

        SE3<T> body_pose(int body, int robot) const
        {
            return scalar_pose(pose_, model_->num_bodies(), body, robot, "body");
        }

        SE3<T> frame_pose(int frame, int robot) const
        {
            return scalar_pose(frame_pose_, model_->num_frames(), frame, robot, "frame");
        }

        SpatialMotion<T> body_velocity(
            int body, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_body_motion(v_, body, robot, reference, "velocity");
        }

        SpatialMotion<T> body_acceleration(
            int body, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_body_motion(a_, body, robot, reference, "acceleration");
        }

        SpatialMotion<T> joint_jacobian(int body, int column, int robot) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (body < 0 || body >= model_->num_bodies() || column < 0 || column >= model_->nv()
                || robot < 0 || robot >= batch_size_) {
                throw std::out_of_range("Invalid SIMD joint Jacobian index");
            }
#endif
            return unpack_motion(
                joint_jacobian_[joint_jacobian_index(body, column, robot / Width)], robot % Width);
        }

        SpatialMotion<T> frame_velocity(
            int frame, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_frame_motion(frame_v_, frame, robot, reference, "velocity");
        }

        SpatialMotion<T> frame_acceleration(
            int frame, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_frame_motion(frame_a_, frame, robot, reference, "acceleration");
        }

        SpatialMotion<pack_type>* v_data() { return v_.data(); }
        const SpatialMotion<pack_type>* v_data() const { return v_.data(); }
        SpatialMotion<pack_type>* a_data() { return a_.data(); }
        const SpatialMotion<pack_type>* a_data() const { return a_.data(); }
        SpatialMotion<pack_type>* frame_v_data() { return frame_v_.data(); }
        const SpatialMotion<pack_type>* frame_v_data() const { return frame_v_.data(); }
        SpatialMotion<pack_type>* frame_a_data() { return frame_a_.data(); }
        const SpatialMotion<pack_type>* frame_a_data() const { return frame_a_.data(); }
        // Center-of-mass scratch, one entry per body and packed robot (body_index).
        pack_type* com_subtree_mass_data() { return com_subtree_mass_.data(); }
        Vec3<pack_type>* com_subtree_moment_data() { return com_subtree_moment_.data(); }

        Vec3<pack_type>* com_subtree_moment_rate_data() { return com_subtree_moment_rate_.data(); }

        // Time derivative of every cached joint column (same layout), see
        // compute_jacobians_time_derivative.
        SpatialMotion<pack_type>* joint_jacobian_rate_data() { return joint_jacobian_rate_.data(); }

        SpatialMotion<pack_type>* joint_jacobian_data() { return joint_jacobian_.data(); }

        const SpatialMotion<pack_type>* joint_jacobian_data() const
        {
            return joint_jacobian_.data();
        }

        SpatialMotion<pack_type>* c_data() { return c_.data(); }
        const SpatialMotion<pack_type>* c_data() const { return c_.data(); }
        SpatialForce<pack_type>* f_data() { return f_.data(); }
        const SpatialForce<pack_type>* f_data() const { return f_.data(); }

        SpatialMatrix6<pack_type>* articulated_inertia_data()
        {
            return articulated_inertia_.data();
        }

        const SpatialMatrix6<pack_type>* articulated_inertia_data() const
        {
            return articulated_inertia_.data();
        }

        SpatialInertia<pack_type>& crba_composite_inertia(int body, int packed_robot)
        {
            return crba_composite_inertia_[body_index(body, packed_robot)];
        }

        const SpatialInertia<pack_type>& crba_composite_inertia(int body, int packed_robot) const
        {
            return crba_composite_inertia_[body_index(body, packed_robot)];
        }

        packed_transform_type& world_transform(int body, int packed_robot)
        {
            return world_transform_[body_index(body, packed_robot)];
        }

        // Per-body contact scratch (core/contacts.hpp): the contacts' wrenches, their tangents,
        // and a twist or wrench cotangent per body.
        SpatialForce<pack_type>& contact_wrench(int body, int packed_robot)
        {
            return contact_wrench_[body_index(body, packed_robot)];
        }

        SpatialForce<pack_type>& contact_tangent(int body, int packed_robot)
        {
            return contact_tangent_[body_index(body, packed_robot)];
        }

        SpatialMotion<pack_type>& contact_motion(int body, int packed_robot)
        {
            return contact_motion_[body_index(body, packed_robot)];
        }

        // The constrained dynamics' scratch, sized on first use for `count` contacts of
        // `dimension` values: per worker slot a force and an offset per contact, three
        // batch-sized arrays of contact values, and each pack's iterations and residual. Not
        // thread-safe: call before parallel_for.
        void reserve_constraints(int count, int dimension)
        {
            if (count > constraint_stride_) {
                constraint_stride_ = count;
                const std::size_t size = static_cast<std::size_t>(count) * scratch_slots_;
                constraint_force_.assign(size, SpatialForce<pack_type> { });
                constraint_base_force_.assign(size, SpatialForce<pack_type> { });
                constraint_offset_.assign(size, SpatialMotion<pack_type> { });
            }
            const std::size_t values
                = static_cast<std::size_t>(dimension) * static_cast<std::size_t>(batch_size_) * 5;
            if (constraint_values_.size() < values) {
                constraint_values_.resize(values);
            }
            if (constraint_status_.size() < static_cast<std::size_t>(packed_batch_size_)) {
                constraint_status_.resize(static_cast<std::size_t>(packed_batch_size_));
            }
        }

        // Contact-value scratch `index` (0 to 4), the whole batch in the force arrays' layout.
        T* constraint_values(int index, int dimension)
        {
            return constraint_values_.data()
                + static_cast<std::size_t>(index) * dimension * batch_size_;
        }

        // `size` zeros of batch-sized scratch for the constrained JVPs' per-tangent temporaries
        // (nothing they call uses it), grown to the largest size needed. Not thread-safe.
        T* constraint_tangent_scratch(std::size_t size)
        {
            if (constraint_tangents_.size() < size) {
                constraint_tangents_.resize(size);
            }
            std::fill(constraint_tangents_.begin(), constraint_tangents_.begin() + size, T(0));
            return constraint_tangents_.data();
        }

        // Batch-sized dense scratch of the Delassus matrices and the dense derivatives, sized on
        // first use. Not thread-safe.
        std::vector<T>& constraint_dense(std::size_t size)
        {
            if (constraint_dense_.size() < size) {
                constraint_dense_.resize(size);
            }
            return constraint_dense_;
        }

        // Pack-sized dense scratch of the same solves run on whole packs, sized on first use.
        Pack<T, Width>* constraint_packs(std::size_t size)
        {
            if (constraint_packs_.size() < size) {
                constraint_packs_.resize(size);
            }
            return constraint_packs_.data();
        }

        int& constraint_iterations(int packed_robot)
        {
            return constraint_status_[static_cast<std::size_t>(packed_robot)].iterations;
        }

        T& constraint_residual(int packed_robot)
        {
            return constraint_status_[static_cast<std::size_t>(packed_robot)].residual;
        }

        // The squared residual of a pack's cotangent solve (the VJPs).
        T& constraint_cotangent_residual(int packed_robot)
        {
            return constraint_status_[static_cast<std::size_t>(packed_robot)].cotangent_residual;
        }

        SpatialForce<pack_type>& constraint_force(int contact, int slot)
        {
            return constraint_force_[static_cast<std::size_t>(slot) * constraint_stride_ + contact];
        }

        SpatialForce<pack_type>& constraint_base_force(int contact, int slot)
        {
            return constraint_base_force_[static_cast<std::size_t>(slot) * constraint_stride_
                + contact];
        }

        SpatialMotion<pack_type>& constraint_offset(int contact, int slot)
        {
            return constraint_offset_[static_cast<std::size_t>(slot) * constraint_stride_
                + contact];
        }

        SpatialMotion<pack_type>& world_subspace(int velocity_index, int packed_robot)
        {
            return world_subspace_[static_cast<std::size_t>(packed_robot) * model_->nv()
                + velocity_index];
        }

        SpatialForce<pack_type>* articulated_U_data() { return articulated_U_.data(); }
        const SpatialForce<pack_type>* articulated_U_data() const { return articulated_U_.data(); }
        SpatialForce<pack_type>* articulated_bias_data() { return articulated_bias_.data(); }

        const SpatialForce<pack_type>* articulated_bias_data() const
        {
            return articulated_bias_.data();
        }

        pack_type* articulated_D_factor_data() { return articulated_D_factor_.data(); }
        const pack_type* articulated_D_factor_data() const { return articulated_D_factor_.data(); }

        pack_type* articulated_D_inverse_scalar_data()
        {
            return articulated_D_inverse_scalar_.data();
        }

        const pack_type* articulated_D_inverse_scalar_data() const
        {
            return articulated_D_inverse_scalar_.data();
        }

        pack_type* articulated_u_data() { return articulated_u_.data(); }
        const pack_type* articulated_u_data() const { return articulated_u_.data(); }

        static SpatialMotion<T> unpack_motion(const SpatialMotion<pack_type>& packed, int lane)
        {
            return unpack_motion_impl(packed, lane);
        }

        template <class Store>
        static void unpack_motion_lanes(
            const SpatialMotion<pack_type>& packed, int lanes, Store&& store)
        {
            alignas(64) T wx[Width], wy[Width], wz[Width], vx[Width], vy[Width], vz[Width];
            packed.angular.x.store(wx);
            packed.angular.y.store(wy);
            packed.angular.z.store(wz);
            packed.linear.x.store(vx);
            packed.linear.y.store(vy);
            packed.linear.z.store(vz);
            for (int lane = 0; lane < lanes; ++lane) {
                store(lane,
                    SpatialMotion<T> {
                        { wx[lane], wy[lane], wz[lane] }, { vx[lane], vy[lane], vz[lane] } });
            }
        }

        template <class Store>
        static void unpack_pose_lanes(const packed_pose_type& packed, int lanes, Store&& store)
        {
            alignas(64) T r[9][Width];
            alignas(64) T tx[Width], ty[Width], tz[Width];
            const Mat3<pack_type>& rot = packed.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                rot.v[entry].store(r[entry]);
            }
            packed.translation.x.store(tx);
            packed.translation.y.store(ty);
            packed.translation.z.store(tz);
            for (int lane = 0; lane < lanes; ++lane) {
                Mat3<T> m;
                for (int entry = 0; entry < 9; ++entry) {
                    m.v[entry] = r[entry][lane];
                }
                store(lane, SE3<T> { SO3<T>(m), { tx[lane], ty[lane], tz[lane] } });
            }
        }

        // ----- Mimic joints -----
        // Models with mimic joints run RNEA, ABA and Minv on the cluster algorithms
        // (algorithm/detail/core/{aba,inverse_mass_matrix}_mimic.hpp) and CRBA / the derivatives on
        // an internal workspace for the model's tree layout (every mimic joint an ordinary
        // coordinate) whose result is projected onto the independent coordinates.

        using MimicStorage = detail::MimicStorage<T, Width>;
        using TreeState = detail::TreeState<T>;

        bool has_mimic() const { return mimic_view_.nmimic > 0; }
        const ModelView<T>& mimic_view() const { return mimic_view_; }
        Workspace& tree_workspace() { return *tree_workspace_; }
        const Model<T>& tree_model() const { return *tree_model_; }
        TreeState& tree_state() { return tree_state_; }

        // Not thread-safe: call before parallel_for.
        MimicStorage& mimic_storage()
        {
            if (!mimic_storage_.ready) {
                DerivativeStorage& derivative = minv_storage();
                const ModelView<T>& view = mimic_view_;
                MimicStorage& m = mimic_storage_;
                const std::size_t slots = static_cast<std::size_t>(thread_pool_->thread_count());
                const int bodies = view.njoints;
                m.K = static_cast<std::size_t>(view.alive_offset[bodies]);
                m.sq_offset.assign(static_cast<std::size_t>(bodies) + 1, 0);
                m.e_offset.assign(static_cast<std::size_t>(bodies) + 1, 0);
                m.start.assign(static_cast<std::size_t>(bodies), 0);
                std::vector<int> first_coordinate(static_cast<std::size_t>(bodies) + 1, 0);
                for (int body = 0; body < bodies; ++body) {
                    const std::size_t b = static_cast<std::size_t>(body);
                    const int k = view.alive_offset[body + 1] - view.alive_offset[body];
                    const int columns
                        = derivative.subtree.offset[b + 1] - derivative.subtree.offset[b];
                    m.sq_offset[b + 1] = m.sq_offset[b] + k * k;
                    m.e_offset[b + 1] = m.e_offset[b] + k * columns;
                    first_coordinate[b + 1] = first_coordinate[b] + view.joint_nv[body];
                }
                for (int body = 0; body < bodies; ++body) {
                    int start = first_coordinate[static_cast<std::size_t>(body)];
                    for (int t = view.alive_offset[body]; t < view.alive_offset[body + 1]; ++t) {
                        start = std::min(start,
                            first_coordinate[static_cast<std::size_t>(
                                view.cluster_lca[view.alive_vars[t]])]);
                    }
                    m.start[static_cast<std::size_t>(body)] = start;
                }
                m.K2 = static_cast<std::size_t>(m.sq_offset[static_cast<std::size_t>(bodies)]);
                m.C = static_cast<std::size_t>(view.ncluster);
                const std::size_t ma = static_cast<std::size_t>(view.max_alive);
                m.TMP = 8 * ma * ma + 32 * ma + 64;
                m.E = static_cast<std::size_t>(m.e_offset[static_cast<std::size_t>(bodies)]);
                m.Y = m.C * static_cast<std::size_t>(view.nv);
                m.ub.resize(slots * m.K);
                m.ustar.resize(slots * m.K);
                m.dacc.resize(slots * m.K2);
                m.dstar.resize(slots * m.K2);
                m.eacc.resize(slots * m.K);
                m.estar.resize(slots * m.K);
                m.value.resize(slots * m.C);
                m.tmp.resize(slots * m.TMP);
                m.minv_e.resize(slots * m.E);
                m.minv_y.resize(slots * m.Y);
                m.ready = true;
            }
            return mimic_storage_;
        }

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;

    private:
        static int checked_packed_batch_size(int batch_size)
        {
            if (batch_size < 0) {
                throw std::invalid_argument("SIMD batch size cannot be negative");
            }
            return (batch_size + Width - 1) / Width;
        }

        // Prefix sums of nv^power over bodies (power 1 or 2), one entry longer
        // than the body count so the last entry is the per-group total.
        static std::vector<int> joint_offsets(const Model<T>& model, int power)
        {
            const ModelView<T> model_view = model.view();
            std::vector<int> offsets(static_cast<std::size_t>(model.num_bodies()) + 1, 0);
            for (int body = 0; body < model.num_bodies(); ++body) {
                const int nv = model_view.joint_nv[body];
                offsets[static_cast<std::size_t>(body) + 1]
                    = offsets[static_cast<std::size_t>(body)] + (power == 1 ? nv : nv * nv);
            }
            return offsets;
        }

        static ExternalThreadTeam checked_team(ExternalThreadTeam team)
        {
            if (team.parallel == nullptr || team.threads < 1) {
                throw std::invalid_argument(
                    "SIMD external thread team needs a function and threads");
            }
            return team;
        }

        static int checked_thread_count(int requested, int packed_batch_size)
        {
            if (requested < 0) {
                throw std::invalid_argument("SIMD thread count cannot be negative");
            }
            const int selected = requested == 0 ? detail::physical_core_count() : requested;
            const int useful_threads = packed_batch_size > 0 ? packed_batch_size : 1;
            return selected < useful_threads ? selected : useful_threads;
        }

        static std::size_t output_tile_capacity(int packs, int workers)
        {
            return packs > 0 ? output_tile_bytes / sizeof(T) * static_cast<std::size_t>(workers)
                             : 0;
        }

        // Room for q and the most arrays an algorithm uses at once (mass_matvec_vjp's nine, and
        // one to spare), with two cache lines between the workers' blocks.
        // A block holds q and 14 arrays of nv, then a gap that keeps the workers' blocks on
        // separate cache lines.
        static constexpr std::size_t pack_block_separation = 128 / sizeof(T);

        static std::size_t pack_block_stride(const Model<T>& model)
        {
            constexpr std::size_t arrays = 14;
            return (static_cast<std::size_t>(model.nq()) + arrays * model.nv()) * Width
                + pack_block_separation;
        }

        static packed_pose_type pack_pose(const SE3<T>& pose)
        {
            Mat3<pack_type> rotation;
            const Mat3<T>& scalar_rotation = pose.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = pack_type(scalar_rotation.v[entry]);
            }
            return { SO3<pack_type>(rotation),
                { pack_type(pose.translation.x), pack_type(pose.translation.y),
                    pack_type(pose.translation.z) } };
        }

        static SpatialMotion<pack_type> pack_motion(const SpatialMotion<T>& motion)
        {
            return { { pack_type(motion.angular.x), pack_type(motion.angular.y),
                         pack_type(motion.angular.z) },
                { pack_type(motion.linear.x), pack_type(motion.linear.y),
                    pack_type(motion.linear.z) } };
        }

        static packed_transform_type pack_transform(const SpatialTransform<T>& transform)
        {
            Mat3<pack_type> rotation;
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = pack_type(transform.E.v[entry]);
            }
            return { rotation,
                { pack_type(transform.r.x), pack_type(transform.r.y), pack_type(transform.r.z) } };
        }

        static SpatialMotion<T> unpack_motion_impl(const SpatialMotion<pack_type>& packed, int lane)
        {
            return { { packed.angular.x.lane(lane), packed.angular.y.lane(lane),
                         packed.angular.z.lane(lane) },
                { packed.linear.x.lane(lane), packed.linear.y.lane(lane),
                    packed.linear.z.lane(lane) } };
        }

        SpatialMotion<T> express_body_motion(const std::vector<SpatialMotion<pack_type>>& motions,
            int body, int robot, ReferenceFrame reference, const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            if (body < 0 || body >= model_->num_bodies() || robot < 0 || robot >= batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD body ") + label + " index");
            }
#else
            (void)label;
#endif
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
            const SpatialMotion<T> motion
                = unpack_motion(motions[body_index(body, packed_robot)], lane);
            if (reference == ReferenceFrame::Local) {
                return motion;
            }
            return articulus::express_motion(motion, body_pose(body, robot), reference);
        }

        SpatialMotion<T> express_frame_motion(const std::vector<SpatialMotion<pack_type>>& motions,
            int frame, int robot, ReferenceFrame reference, const char* label) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            if (frame < 0 || frame >= model_->num_frames() || robot < 0 || robot >= batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD frame ") + label + " index");
            }
#else
            (void)label;
#endif
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
            const SpatialMotion<T> motion
                = unpack_motion(motions[frame_index(frame, packed_robot)], lane);
            if (reference == ReferenceFrame::Local) {
                return motion;
            }
            const int body = model_->frames()[frame].parent_body;
            const SE3<T> frame_pose
                = body_pose(body, robot) * model_->frames()[frame].Xframe.to_pose();
            return articulus::express_motion(motion, frame_pose, reference);
        }

        SE3<T> scalar_pose(const std::vector<packed_pose_type>& poses, int count, int index,
            int robot, const char* label) const
        {
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (index < 0 || index >= count || robot < 0) {
                throw std::out_of_range(std::string("Invalid SIMD ") + label + " pose index");
            }
            if (robot >= batch_size_ || packed_robot >= packed_batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD ") + label + " pose index");
            }
#else
            (void)label;
#endif
            const auto& packed = poses[static_cast<std::size_t>(packed_robot) * count + index];
            Mat3<T> rotation;
            const Mat3<pack_type>& packed_rotation = packed.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = packed_rotation.v[entry].lane(lane);
            }
            return { SO3<T>(rotation),
                { packed.translation.x.lane(lane), packed.translation.y.lane(lane),
                    packed.translation.z.lane(lane) } };
        }

        void use_shared_parameters()
        {
            compact_inertia_view_ = compact_inertia_.data();
            Xtree_transform_view_ = Xtree_transform_.data();
            joint_inertia_tolerance_view_ = joint_inertia_tolerance_.data();
            inertia_stride_ = 0;
            placement_stride_ = 0;
            tolerance_stride_ = 0;
            gravity_view_ = &gravity_;
            gravity_stride_ = 0;
            armature_view_ = armature_.empty() ? nullptr : armature_.data();
            armature_stride_ = 0;
            damping_view_ = damping_.empty() ? nullptr : damping_.data();
            damping_stride_ = 0;
            friction_view_ = friction_.empty() ? nullptr : friction_.data();
            friction_velocity_view_ = friction_.empty() ? nullptr : friction_velocity_.data();
            friction_stride_ = 0;
        }

        static void pack_shared_joint_values(
            const std::vector<T>& values, std::vector<pack_type>& packed)
        {
            packed.reserve(values.size());
            for (const T value : values) {
                packed.push_back(pack_type(value));
            }
        }

        void ensure_gravity_overrides()
        {
            if (robot_gravity_.empty() && packed_batch_size_ > 0) {
                robot_gravity_.assign(static_cast<std::size_t>(packed_batch_size_), gravity_);
                gravity_view_ = robot_gravity_.data();
                gravity_stride_ = 1;
                share_parameters_with_tree_workspace();
            }
        }

        void check_joint_values_array(std::size_t robot_count, const std::vector<T>& values,
            const char* name, bool positive) const
        {
            if (values.size() != static_cast<std::size_t>(model_->nv()) * robot_count) {
                throw std::invalid_argument(std::string("SIMD joint ") + name
                    + " needs one entry per velocity coordinate and robot");
            }
            for (const T value : values) {
                if (!std::isfinite(value) || value < T(0) || (positive && value == T(0))) {
                    throw std::invalid_argument(
                        std::string("SIMD joint ") + name + " has an invalid value");
                }
            }
        }

        void ensure_joint_value_overrides(std::vector<pack_type>& robot_values,
            const std::vector<pack_type>& shared, T unset, const pack_type*& view,
            std::size_t& stride)
        {
            const std::size_t nv = static_cast<std::size_t>(model_->nv());
            if (robot_values.empty() && packed_batch_size_ > 0 && nv > 0) {
                robot_values.assign(
                    static_cast<std::size_t>(packed_batch_size_) * nv, pack_type(unset));
                if (!shared.empty()) {
                    for (std::size_t packed = 0;
                        packed < static_cast<std::size_t>(packed_batch_size_); ++packed) {
                        std::copy(shared.begin(), shared.end(), robot_values.begin() + packed * nv);
                    }
                }
                view = robot_values.data();
                stride = nv;
            }
        }

        void write_all_joint_values(const std::vector<T>& values,
            std::vector<pack_type>& robot_values, const std::vector<pack_type>& shared, T unset,
            const pack_type*& view, std::size_t& stride)
        {
            ensure_joint_value_overrides(robot_values, shared, unset, view, stride);
            const std::size_t nv = static_cast<std::size_t>(model_->nv());
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                const std::size_t pack_base = static_cast<std::size_t>(packed) * nv;
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    alignas(64) T lanes[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        lanes[lane] = values[(base_robot + lane) * nv + coordinate];
                    }
                    robot_values[pack_base + coordinate] = pack_type::load(lanes);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                const std::size_t packed = static_cast<std::size_t>(robot / Width);
                const int lane = robot % Width;
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    set_lane(robot_values[packed * nv + coordinate], lane,
                        values[static_cast<std::size_t>(robot) * nv + coordinate]);
                }
            }
        }

        void write_all_joint_values_raw(const T* values, std::vector<pack_type>& robot_values,
            const std::vector<pack_type>& shared, T unset, const pack_type*& view,
            std::size_t& stride)
        {
            ensure_joint_value_overrides(robot_values, shared, unset, view, stride);
            const std::size_t nv = static_cast<std::size_t>(model_->nv());
            const int full_packs = batch_size_ / Width;
            for (int packed = 0; packed < full_packs; ++packed) {
                const std::size_t base_robot = static_cast<std::size_t>(packed) * Width;
                const std::size_t pack_base = static_cast<std::size_t>(packed) * nv;
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    alignas(64) T lanes[Width];
                    for (int lane = 0; lane < Width; ++lane) {
                        lanes[lane] = values[(base_robot + lane) * nv + coordinate];
                    }
                    robot_values[pack_base + coordinate] = pack_type::load(lanes);
                }
            }
            for (int robot = full_packs * Width; robot < batch_size_; ++robot) {
                const std::size_t packed = static_cast<std::size_t>(robot / Width);
                const int lane = robot % Width;
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    set_lane(robot_values[packed * nv + coordinate], lane,
                        values[static_cast<std::size_t>(robot) * nv + coordinate]);
                }
            }
        }

        void write_joint_values(const std::vector<int>& robots, const std::vector<T>& values,
            std::vector<pack_type>& robot_values, const std::vector<pack_type>& shared, T unset,
            const pack_type*& view, std::size_t& stride)
        {
            ensure_joint_value_overrides(robot_values, shared, unset, view, stride);
            const std::size_t nv = static_cast<std::size_t>(model_->nv());
            for (std::size_t i = 0; i < robots.size(); ++i) {
                const std::size_t packed = static_cast<std::size_t>(robots[i] / Width);
                const int lane = robots[i] % Width;
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    set_lane(
                        robot_values[packed * nv + coordinate], lane, values[i * nv + coordinate]);
                }
            }
        }

        // The first upload starts every robot from the model's values, or from `unset` when the
        // model has none.
        void upload_all_joint_values(const std::vector<T>& values, const char* name, bool positive,
            std::vector<pack_type>& robot_values, const std::vector<pack_type>& shared, T unset,
            const pack_type*& view, std::size_t& stride)
        {
            check_joint_values_array(static_cast<std::size_t>(batch_size_), values, name, positive);
            write_all_joint_values(values, robot_values, shared, unset, view, stride);
        }

        void upload_joint_values(const std::vector<int>& robots, const std::vector<T>& values,
            const char* name, bool positive, std::vector<pack_type>& robot_values,
            const std::vector<pack_type>& shared, T unset, const pack_type*& view,
            std::size_t& stride)
        {
            check_joint_values_array(robots.size(), values, name, positive);
            check_robots(robots);
            write_joint_values(robots, values, robot_values, shared, unset, view, stride);
        }

        // The tree-layout workspace of a mimic model has the same bodies, so it reads these
        // arrays instead of holding its own copies.
        void share_parameters_with_tree_workspace()
        {
            if (tree_workspace_ != nullptr) {
                tree_workspace_->compact_inertia_view_ = compact_inertia_view_;
                tree_workspace_->Xtree_transform_view_ = Xtree_transform_view_;
                tree_workspace_->joint_inertia_tolerance_view_ = joint_inertia_tolerance_view_;
                tree_workspace_->inertia_stride_ = inertia_stride_;
                tree_workspace_->placement_stride_ = placement_stride_;
                tree_workspace_->tolerance_stride_ = tolerance_stride_;
                tree_workspace_->gravity_view_ = gravity_view_;
                tree_workspace_->gravity_stride_ = gravity_stride_;
            }
        }

        void check_robots(const std::vector<int>& robots) const
        {
            if (robots.size() == 1) {
                if (robots[0] < 0 || robots[0] >= batch_size_) {
                    throw std::invalid_argument("SIMD robot index is out of range");
                }
                return;
            }
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(batch_size_), 0);
            for (const int robot : robots) {
                if (robot < 0 || robot >= batch_size_) {
                    throw std::invalid_argument("SIMD robot index is out of range");
                }
                if (seen[static_cast<std::size_t>(robot)] != 0) {
                    throw std::invalid_argument("SIMD robot index is repeated");
                }
                seen[static_cast<std::size_t>(robot)] = 1;
            }
        }

        // Tail lanes of the last pack keep the model's values, so they never look singular.
        void ensure_tolerance_overrides()
        {
            if (!robot_joint_inertia_tolerance_.empty() || packed_batch_size_ == 0) {
                return;
            }
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const std::size_t count = bodies * packed_batch_size_;
            robot_joint_inertia_tolerance_.resize(count);
            for (std::size_t packed = 0; packed < static_cast<std::size_t>(packed_batch_size_);
                ++packed) {
                std::copy(joint_inertia_tolerance_.begin(), joint_inertia_tolerance_.end(),
                    robot_joint_inertia_tolerance_.begin() + packed * bodies);
            }
            joint_inertia_tolerance_view_ = robot_joint_inertia_tolerance_.data();
            tolerance_stride_ = bodies;
            share_parameters_with_tree_workspace();
        }

        void ensure_inertia_overrides()
        {
            if (!robot_compact_inertia_.empty() || packed_batch_size_ == 0) {
                return;
            }
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const std::size_t count = bodies * packed_batch_size_;
            robot_compact_inertia_.resize(count);
            for (std::size_t packed = 0; packed < static_cast<std::size_t>(packed_batch_size_);
                ++packed) {
                std::copy(compact_inertia_.begin(), compact_inertia_.end(),
                    robot_compact_inertia_.begin() + packed * bodies);
            }
            compact_inertia_view_ = robot_compact_inertia_.data();
            inertia_stride_ = bodies;
            ensure_tolerance_overrides();
            share_parameters_with_tree_workspace();
        }

        void ensure_placement_overrides()
        {
            if (!robot_Xtree_transform_.empty() || packed_batch_size_ == 0) {
                return;
            }
            const std::size_t bodies = static_cast<std::size_t>(model_->num_bodies());
            const std::size_t count = bodies * packed_batch_size_;
            robot_Xtree_transform_.resize(count);
            for (std::size_t packed = 0; packed < static_cast<std::size_t>(packed_batch_size_);
                ++packed) {
                std::copy(Xtree_transform_.begin(), Xtree_transform_.end(),
                    robot_Xtree_transform_.begin() + packed * bodies);
            }
            Xtree_transform_view_ = robot_Xtree_transform_.data();
            placement_stride_ = bodies;
            ensure_tolerance_overrides();
            share_parameters_with_tree_workspace();
        }

        static void set_lane(pack_type& pack, int lane, T value)
        {
            std::array<T, Width> lanes;
            pack.store(lanes.data());
            lanes[static_cast<std::size_t>(lane)] = value;
            pack = pack_type::load(lanes.data());
        }

        void extract_robot_inertias(int robot, SpatialInertia<T>* out) const
        {
            const int bodies = model_->num_bodies();
            const std::size_t base = static_cast<std::size_t>(robot / Width) * bodies;
            const int lane = robot % Width;
            for (int body = 0; body < bodies; ++body) {
                const CompactInertia<pack_type>& packed = robot_compact_inertia_[base + body];
                const CompactInertia<T> scalar { packed.mass.lane(lane),
                    { packed.center.x.lane(lane), packed.center.y.lane(lane),
                        packed.center.z.lane(lane) },
                    packed.xx.lane(lane), packed.xy.lane(lane), packed.xz.lane(lane),
                    packed.yy.lane(lane), packed.yz.lane(lane), packed.zz.lane(lane) };
                out[body] = scalar.expand();
            }
        }

        void extract_robot_xtrees(int robot, SpatialTransform<T>* out) const
        {
            const int bodies = model_->num_bodies();
            const std::size_t base = static_cast<std::size_t>(robot / Width) * bodies;
            const int lane = robot % Width;
            for (int body = 0; body < bodies; ++body) {
                const packed_transform_type& packed = robot_Xtree_transform_[base + body];
                SpatialTransform<T> scalar;
                for (int entry = 0; entry < 9; ++entry) {
                    scalar.E.v[entry] = packed.E.v[entry].lane(lane);
                }
                scalar.r = { packed.r.x.lane(lane), packed.r.y.lane(lane), packed.r.z.lane(lane) };
                out[body] = scalar;
            }
        }

        // One robot's inertias, read as inertias[body * stride], and what is derived from them.
        // Caller supplies `tolerance` scratch of length `model_->num_bodies()`.
        void set_robot_inertias(
            int robot, const SpatialInertia<T>* inertias, std::size_t stride, T* tolerance)
        {
            const int bodies = model_->num_bodies();
            std::vector<SpatialTransform<T>> robot_xtree;
            const SpatialTransform<T>* xtree = nullptr;
            if (placement_stride_ != 0) {
                robot_xtree.resize(static_cast<std::size_t>(bodies));
                extract_robot_xtrees(robot, robot_xtree.data());
                xtree = robot_xtree.data();
            }
            model_->joint_inertia_tolerances(inertias, stride, xtree, 1, tolerance, 1);
            const std::size_t base = static_cast<std::size_t>(robot / Width) * bodies;
            const int lane = robot % Width;
            for (int body = 0; body < bodies; ++body) {
                const CompactInertia<T> inertia = CompactInertia<T>::from(inertias[body * stride]);
                CompactInertia<pack_type>& packed = robot_compact_inertia_[base + body];
                set_lane(packed.mass, lane, inertia.mass);
                set_lane(packed.center.x, lane, inertia.center.x);
                set_lane(packed.center.y, lane, inertia.center.y);
                set_lane(packed.center.z, lane, inertia.center.z);
                set_lane(packed.xx, lane, inertia.xx);
                set_lane(packed.xy, lane, inertia.xy);
                set_lane(packed.xz, lane, inertia.xz);
                set_lane(packed.yy, lane, inertia.yy);
                set_lane(packed.yz, lane, inertia.yz);
                set_lane(packed.zz, lane, inertia.zz);
                set_lane(robot_joint_inertia_tolerance_[base + body], lane,
                    tolerance[static_cast<std::size_t>(body)]);
            }
        }

        void set_robot_placements(int robot, const SpatialTransform<T>* xtrees, T* tolerance)
        {
            const int bodies = model_->num_bodies();
            std::vector<SpatialInertia<T>> robot_inertia;
            const SpatialInertia<T>* inertias = model_->inertia().data();
            if (inertia_stride_ != 0) {
                robot_inertia.resize(static_cast<std::size_t>(bodies));
                extract_robot_inertias(robot, robot_inertia.data());
                inertias = robot_inertia.data();
            }
            model_->joint_inertia_tolerances(inertias, 1, xtrees, 1, tolerance, 1);
            const std::size_t base = static_cast<std::size_t>(robot / Width) * bodies;
            const int lane = robot % Width;
            for (int body = 0; body < bodies; ++body) {
                const SpatialTransform<T>& xtree = xtrees[body];
                packed_transform_type& packed = robot_Xtree_transform_[base + body];
                for (int entry = 0; entry < 9; ++entry) {
                    set_lane(packed.E.v[entry], lane, xtree.E.v[entry]);
                }
                set_lane(packed.r.x, lane, xtree.r.x);
                set_lane(packed.r.y, lane, xtree.r.y);
                set_lane(packed.r.z, lane, xtree.r.z);
                set_lane(robot_joint_inertia_tolerance_[base + body], lane,
                    tolerance[static_cast<std::size_t>(body)]);
            }
        }

        void set_robot_translations(int robot, const Vec3<T>* translations, T* tolerance)
        {
            const int bodies = model_->num_bodies();
            const std::size_t base = static_cast<std::size_t>(robot / Width) * bodies;
            const int lane = robot % Width;
            std::vector<SpatialTransform<T>> xtrees(static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                packed_transform_type& packed = robot_Xtree_transform_[base + body];
                set_lane(packed.r.x, lane, translations[body].x);
                set_lane(packed.r.y, lane, translations[body].y);
                set_lane(packed.r.z, lane, translations[body].z);
                xtrees[static_cast<std::size_t>(body)].r = translations[body];
            }
            std::vector<SpatialInertia<T>> robot_inertia;
            const SpatialInertia<T>* inertias = model_->inertia().data();
            if (inertia_stride_ != 0) {
                robot_inertia.resize(static_cast<std::size_t>(bodies));
                extract_robot_inertias(robot, robot_inertia.data());
                inertias = robot_inertia.data();
            }
            model_->joint_inertia_tolerances(inertias, 1, xtrees.data(), 1, tolerance, 1);
            for (int body = 0; body < bodies; ++body) {
                set_lane(robot_joint_inertia_tolerance_[base + body], lane,
                    tolerance[static_cast<std::size_t>(body)]);
            }
        }

        static CompactInertia<pack_type> pack_compact_inertia(const CompactInertia<T>& inertia)
        {
            return { pack_type(inertia.mass),
                { pack_type(inertia.center.x), pack_type(inertia.center.y),
                    pack_type(inertia.center.z) },
                pack_type(inertia.xx), pack_type(inertia.xy), pack_type(inertia.xz),
                pack_type(inertia.yy), pack_type(inertia.yz), pack_type(inertia.zz) };
        }

        const Model<T>* model_ { };
        int batch_size_ { };
        int packed_batch_size_ { };
        // Prefix sums over bodies of nv and nv^2, with the total in the last
        // entry. ABA joint scratch is sized by these instead of the worst case
        // of six degrees of freedom per body.
        std::vector<int> joint_dof_offset_;
        std::vector<int> joint_matrix_offset_;
        // Worker threads, and so blocks of per-worker scratch. Declared before that scratch.
        int scratch_slots_ { };
        std::size_t pack_block_stride_ { };
        std::vector<T, detail::AlignedAllocator<T, 64>> pack_blocks_;
        std::vector<T, detail::AlignedAllocator<T, 64>> output_tiles_;
        std::vector<packed_transform_type> Xup_;
        std::vector<packed_pose_type> pose_;
        std::vector<packed_pose_type> frame_pose_;
        std::vector<packed_transform_type> Xtree_transform_;
        std::vector<packed_pose_type> frame_transform_;
        std::vector<CompactInertia<pack_type>> compact_inertia_;
        std::vector<pack_type> joint_inertia_tolerance_;
        Vec3<pack_type> gravity_ { };
        // The parameters the algorithms read: the arrays above with a stride of zero, the per-robot
        // uploads below, or, on a tree-layout workspace, the arrays of the workspace that owns it.
        std::vector<CompactInertia<pack_type>> robot_compact_inertia_;
        std::vector<packed_transform_type> robot_Xtree_transform_;
        std::vector<pack_type> robot_joint_inertia_tolerance_;
        std::vector<int> frame_support_ = std::vector<int>(
            static_cast<std::size_t>(model_ != nullptr ? model_->num_bodies() : 0));
        std::vector<int> frame_chains_;
        std::vector<Vec3<pack_type>> robot_gravity_;
        // Armature, damping and friction: the model's, one pack per coordinate and empty when the
        // model has none, and the per-robot uploads. See ModelView for the stride.
        std::vector<pack_type> armature_;
        std::vector<pack_type> damping_;
        std::vector<pack_type> friction_;
        std::vector<pack_type> friction_velocity_;
        std::vector<pack_type> robot_armature_;
        std::vector<pack_type> robot_damping_;
        std::vector<pack_type> robot_friction_;
        std::vector<pack_type> robot_friction_velocity_;
        const pack_type* armature_view_ { };
        const pack_type* damping_view_ { };
        const pack_type* friction_view_ { };
        const pack_type* friction_velocity_view_ { };
        std::size_t armature_stride_ { };
        std::size_t damping_stride_ { };
        std::size_t friction_stride_ { };
        const CompactInertia<pack_type>* compact_inertia_view_ { };
        const packed_transform_type* Xtree_transform_view_ { };
        const pack_type* joint_inertia_tolerance_view_ { };
        std::size_t inertia_stride_ { };
        std::size_t placement_stride_ { };
        std::size_t tolerance_stride_ { };
        const Vec3<pack_type>* gravity_view_ { };
        std::size_t gravity_stride_ { };
        std::vector<int> joint_nv_;
        std::vector<SpatialMotion<pack_type>> joint_subspace_;
        std::vector<SpatialMotion<pack_type>> v_;
        std::vector<SpatialMotion<pack_type>> a_;
        std::vector<SpatialMotion<pack_type>> frame_v_;
        std::vector<SpatialMotion<pack_type>> frame_a_;
        std::vector<SpatialMotion<pack_type>> joint_jacobian_;
        std::vector<SpatialMotion<pack_type>> joint_jacobian_rate_;
        std::vector<pack_type> com_subtree_mass_;
        std::vector<Vec3<pack_type>> com_subtree_moment_;
        std::vector<Vec3<pack_type>> com_subtree_moment_rate_;
        std::vector<SpatialMotion<pack_type>> c_;
        std::vector<SpatialForce<pack_type>> f_;
        std::vector<SpatialMatrix6<pack_type>> articulated_inertia_;
        std::vector<SpatialInertia<pack_type>> crba_composite_inertia_;
        std::vector<packed_transform_type> world_transform_;
        std::vector<SpatialForce<pack_type>> contact_wrench_;
        std::vector<SpatialForce<pack_type>> contact_tangent_;
        std::vector<SpatialMotion<pack_type>> contact_motion_;
        // The constrained dynamics: per worker slot, a frame force and an offset per contact.
        std::vector<SpatialForce<pack_type>> constraint_force_;
        std::vector<SpatialForce<pack_type>> constraint_base_force_;
        std::vector<SpatialMotion<pack_type>> constraint_offset_;
        int constraint_stride_ { };
        std::vector<T> constraint_values_;
        std::vector<T> constraint_dense_;
        std::vector<T> constraint_tangents_;
        std::vector<Pack<T, Width>> constraint_packs_;
        struct alignas(64) ConstraintPackStatus
        {
            int iterations { };
            T residual { };
            T cotangent_residual { };
        };
        std::vector<ConstraintPackStatus, detail::AlignedAllocator<ConstraintPackStatus, 64>>
            constraint_status_;
        DerivativeStorage derivative_storage_;
        JvpStorage jvp_storage_;
        VjpStorage vjp_storage_;
        StepStorage step_storage_;
        std::vector<SpatialMotion<pack_type>> world_subspace_;
        std::vector<SpatialForce<pack_type>> articulated_U_;
        std::vector<SpatialForce<pack_type>> articulated_bias_;
        std::vector<pack_type> articulated_D_factor_;
        std::vector<pack_type> articulated_D_inverse_scalar_;
        std::vector<pack_type> articulated_u_;
        bool body_poses_valid_ { false };
        bool frame_poses_valid_ { false };
        bool body_velocities_valid_ { false };
        bool frame_velocities_valid_ { false };
        bool body_accelerations_valid_ { false };
        bool jacobians_valid_ { false };
        bool jacobian_rates_valid_ { false };
        bool frame_accelerations_valid_ { false };
        std::unique_ptr<detail::ThreadPool> own_thread_pool_;
        detail::ThreadPool* thread_pool_ { };
        int requested_threads_ { 0 };
        ExternalThreadTeam external_team_ { };
        std::unique_ptr<detail::ThreadPool> tangent_group_pool_;

        // Mimic-joint support (all empty for models without mimic joints).
        ModelView<T> mimic_view_ { };
        MimicStorage mimic_storage_;
        std::unique_ptr<Model<T>> tree_model_;
        std::unique_ptr<Workspace> tree_workspace_;
        TreeState tree_state_;
    };

} // namespace articulus::simd
