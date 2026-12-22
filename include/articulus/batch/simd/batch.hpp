#pragma once

// clang-format off
/**
 * @file batch.hpp
 * @brief Owning and non-owning host-side CPU SIMD batch APIs.
 */
// clang-format on

#include <articulus/batch/batch.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Non-owning host batch view over caller-provided state arrays.
     *
     * The view borrows `q`, `v`, `a`, `tau`, and optional external-force
     * storage. It either owns a reusable SIMD workspace or borrows one supplied
     * by the caller. All scalar arrays, including external forces, are robot-major: each
     * environment's values are contiguous, in the scalar API's order.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>> class BatchView
    {
    public:
        BatchView(const Model<T>& model, int batch_size, T* q, T* v, T* a, T* tau,
            const T* external_forces = nullptr, int threads = 1) :
            model_(&model),
            batch_size_(checked_batch_size(batch_size)),
            q_(q),
            v_(v),
            a_(a),
            tau_(tau),
            external_forces_(external_forces),
            owned_workspace_(std::make_unique<Workspace<T, Width>>(model, batch_size_, threads)),
            workspace_(owned_workspace_.get())
        {
            validate_storage();
        }

        BatchView(const Model<T>& model, Workspace<T, Width>& workspace, int batch_size, T* q, T* v,
            T* a, T* tau, const T* external_forces = nullptr) :
            model_(&model),
            batch_size_(checked_batch_size(batch_size)),
            q_(q),
            v_(v),
            a_(a),
            tau_(tau),
            external_forces_(external_forces),
            workspace_(&workspace)
        {
            validate_workspace();
            validate_storage();
        }

        explicit BatchView(const Model<T>& model, BatchState<T>& state, int threads = 1) :
            BatchView(model, state.batch_size, state.q.data(), state.v.data(), state.a.data(),
                state.tau.data(), nullptr, threads)
        {
            validate_state(state);
        }

        BatchView(const Model<T>& model, Workspace<T, Width>& workspace, BatchState<T>& state) :
            BatchView(model, workspace, state.batch_size, state.q.data(), state.v.data(),
                state.a.data(), state.tau.data())
        {
            validate_state(state);
        }

        BatchView(const BatchView&) = delete;
        BatchView& operator=(const BatchView&) = delete;

        const Model<T>& model() const { return *model_; }
        int batch_size() const { return batch_size_; }
        int num_bodies() const { return model_->num_bodies(); }
        int num_frames() const { return model_->num_frames(); }
        int nq() const { return model_->nq(); }
        int nv() const { return model_->nv(); }
        Workspace<T, Width>& workspace() { return *workspace_; }
        const Workspace<T, Width>& workspace() const { return *workspace_; }

        T* q_data() { return q_; }
        const T* q_data() const { return q_; }
        T* v_data() { return v_; }
        const T* v_data() const { return v_; }
        T* a_data() { return a_; }
        const T* a_data() const { return a_; }
        T* tau_data() { return tau_; }
        const T* tau_data() const { return tau_; }

        void set_external_forces(const T* external_forces) { external_forces_ = external_forces; }

        void clear_external_forces() { external_forces_ = nullptr; }

        const T* external_forces_data() const { return external_forces_; }

    private:
        const Model<T>* model_ { };
        int batch_size_ { };
        T* q_ { };
        T* v_ { };
        T* a_ { };
        T* tau_ { };
        const T* external_forces_ { };
        std::unique_ptr<Workspace<T, Width>> owned_workspace_;
        Workspace<T, Width>* workspace_ { };

        static int checked_batch_size(int value)
        {
            if (value < 0) {
                throw std::invalid_argument("SIMD batch size cannot be negative");
            }
            return value;
        }

        // The checks below run once, when the view is constructed, and guard
        // its structure (state shape, workspace pairing, storage pointers).
        // They are always on; per-call checks live in the algorithms.
        void validate_state(const BatchState<T>& state) const
        {
            state.validate();
            if (state.batch_size != batch_size_ || state.nq != model_->nq()
                || state.nv != model_->nv()) {
                throw std::invalid_argument("SIMD batch state dimensions do not match model");
            }
        }

        void validate_workspace() const
        {
            if (&workspace_->model() != model_ || workspace_->batch_size() != batch_size_) {
                throw std::invalid_argument("SIMD batch workspace does not match model or size");
            }
        }

        void validate_storage() const
        {
            const std::size_t batch_size = static_cast<std::size_t>(batch_size_);
            articulus::detail::check_buffer(
                q_, static_cast<std::size_t>(model_->nq()) * batch_size, "q input");
            articulus::detail::check_buffer(
                v_, static_cast<std::size_t>(model_->nv()) * batch_size, "v input");
            articulus::detail::check_buffer(
                a_, static_cast<std::size_t>(model_->nv()) * batch_size, "a input");
            articulus::detail::check_buffer(
                tau_, static_cast<std::size_t>(model_->nv()) * batch_size, "tau output");
        }
    };

    // clang-format off
    /**
     * @brief Owning host-side SIMD batch and reusable state/workspace.
     *
     * It mirrors the state and upload/download vocabulary of `cuda::Batch`
     * while keeping data resident in host memory. All SIMD algorithms reuse
     * this object's packed workspace.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>> class Batch
    {
    public:
        Batch(const Model<T>& model, int batch_size, int threads = 1) :
            model_(&model),
            state_(model, batch_size),
            workspace_(model, batch_size, threads),
            jacobian_(static_cast<std::size_t>(6) * model.nv() * batch_size),
            external_forces_(static_cast<std::size_t>(6) * model.num_bodies() * batch_size)
        { }

        /** @brief A batch whose workspace runs on `team` (see `ExternalThreadTeam`). */
        Batch(const Model<T>& model, int batch_size, ExternalThreadTeam team) :
            model_(&model),
            state_(model, batch_size),
            workspace_(model, batch_size, team),
            jacobian_(static_cast<std::size_t>(6) * model.nv() * batch_size),
            external_forces_(static_cast<std::size_t>(6) * model.num_bodies() * batch_size)
        { }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        const Model<T>& model() const { return *model_; }
        int batch_size() const { return state_.batch_size; }
        int num_bodies() const { return model_->num_bodies(); }
        int num_frames() const { return model_->num_frames(); }
        int nq() const { return model_->nq(); }
        int nv() const { return model_->nv(); }
        BatchState<T>& state() { return state_; }
        const BatchState<T>& state() const { return state_; }
        Workspace<T, Width>& workspace() { return workspace_; }
        const Workspace<T, Width>& workspace() const { return workspace_; }

        T* q_data() { return state_.q.data(); }
        const T* q_data() const { return state_.q.data(); }
        T* v_data() { return state_.v.data(); }
        const T* v_data() const { return state_.v.data(); }
        T* a_data() { return state_.a.data(); }
        const T* a_data() const { return state_.a.data(); }
        T* tau_data() { return state_.tau.data(); }
        const T* tau_data() const { return state_.tau.data(); }

        // These operations are host-to-host copies on SIMD. They intentionally
        // use the same names as the CUDA path so backend-neutral application
        // code can select a batch implementation without changing its state
        // lifecycle.
        void upload_state(const BatchState<T>& source)
        {
            validate_state(source);
            state_.q = source.q;
            state_.v = source.v;
            state_.a = source.a;
            workspace_.invalidate_body_state();
            jacobian_valid_ = false;
            generalized_accelerations_valid_ = false;
        }

        /**
         * @brief Forget every computed result (body state, the Jacobian, the accelerations), after
         * the state was written in place, e.g. through `q_data()`.
         */
        void invalidate_state()
        {
            workspace_.invalidate_body_state();
            jacobian_valid_ = false;
            generalized_accelerations_valid_ = false;
        }

        void download_state(BatchState<T>& destination) const
        {
            validate_state(destination);
            destination.q = state_.q;
            destination.v = state_.v;
            destination.a = state_.a;
            destination.tau = state_.tau;
        }

        void upload_tau(const BatchState<T>& source)
        {
            validate_state(source);
            state_.tau = source.tau;
            generalized_accelerations_valid_ = false;
        }

        void download_tau(BatchState<T>& destination) const
        {
            validate_state(destination);
            destination.tau = state_.tau;
        }

        void download_accelerations(BatchState<T>& destination) const
        {
            validate_state(destination);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!state_.a.empty() && !generalized_accelerations_valid_) {
                throw std::logic_error("No batched generalized accelerations have been computed");
            }
#endif
            destination.a = state_.a;
        }

        // Host output is robot-major, each robot's Jacobian column-major:
        // output[(environment * nv + column) * 6 + row].
        void download_jacobian(std::vector<T>& output) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t expected = static_cast<std::size_t>(6) * model_->nv() * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD Jacobian output has an incorrect size");
            }
            if (expected != 0 && !jacobian_valid_) {
                throw std::logic_error("No batched Jacobian has been computed");
            }
#endif
            output = jacobian_;
        }

        /** @copydoc Workspace::upload_inertias(const std::vector<SpatialInertia<T>>&) */
        void upload_inertias(
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true)
        {
            workspace_.upload_inertias(inertias, validate_physical);
            generalized_accelerations_valid_ = false;
        }

        // clang-format off
        /** @copydoc Workspace::upload_inertias(const std::vector<int>&, const std::vector<SpatialInertia<T>>&) */
        // clang-format on
        void upload_inertias(const std::vector<int>& robots,
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true)
        {
            workspace_.upload_inertias(robots, inertias, validate_physical);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_placements(const std::vector<SE3<T>>&) */
        void upload_placements(const std::vector<SE3<T>>& placements)
        {
            workspace_.upload_placements(placements);
            generalized_accelerations_valid_ = false;
        }

        // clang-format off
        /** @copydoc Workspace::upload_placements(const std::vector<int>&, const std::vector<SE3<T>>&) */
        // clang-format on
        void upload_placements(
            const std::vector<int>& robots, const std::vector<SE3<T>>& placements)
        {
            workspace_.upload_placements(robots, placements);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_translations(const std::vector<Vec3<T>>&) */
        void upload_translations(const std::vector<Vec3<T>>& translations)
        {
            workspace_.upload_translations(translations);
            generalized_accelerations_valid_ = false;
        }

        // clang-format off
        /** @copydoc Workspace::upload_translations(const std::vector<int>&, const std::vector<Vec3<T>>&) */
        // clang-format on
        void upload_translations(
            const std::vector<int>& robots, const std::vector<Vec3<T>>& translations)
        {
            workspace_.upload_translations(robots, translations);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_gravity(const std::vector<Vec3<T>>&) */
        void upload_gravity(const std::vector<Vec3<T>>& gravity)
        {
            workspace_.upload_gravity(gravity);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_gravity(const std::vector<int>&, const std::vector<Vec3<T>>&)
         */
        void upload_gravity(const std::vector<int>& robots, const std::vector<Vec3<T>>& gravity)
        {
            workspace_.upload_gravity(robots, gravity);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_armature(const std::vector<T>&) */
        void upload_armature(const std::vector<T>& armature)
        {
            workspace_.upload_armature(armature);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_armature(const std::vector<int>&, const std::vector<T>&) */
        void upload_armature(const std::vector<int>& robots, const std::vector<T>& armature)
        {
            workspace_.upload_armature(robots, armature);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_damping(const std::vector<T>&) */
        void upload_damping(const std::vector<T>& damping)
        {
            workspace_.upload_damping(damping);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_damping(const std::vector<int>&, const std::vector<T>&) */
        void upload_damping(const std::vector<int>& robots, const std::vector<T>& damping)
        {
            workspace_.upload_damping(robots, damping);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::upload_friction(const std::vector<T>&, const std::vector<T>&) */
        void upload_friction(const std::vector<T>& friction, const std::vector<T>& velocity_scale)
        {
            workspace_.upload_friction(friction, velocity_scale);
            generalized_accelerations_valid_ = false;
        }

        // clang-format off
        /** @copydoc Workspace::upload_friction(const std::vector<int>&, const std::vector<T>&, const std::vector<T>&) */
        // clang-format on
        void upload_friction(const std::vector<int>& robots, const std::vector<T>& friction,
            const std::vector<T>& velocity_scale)
        {
            workspace_.upload_friction(robots, friction, velocity_scale);
            generalized_accelerations_valid_ = false;
        }

        /** @copydoc Workspace::clear_parameter_overrides */
        void clear_parameter_overrides()
        {
            workspace_.clear_parameter_overrides();
            generalized_accelerations_valid_ = false;
        }

        void upload_external_forces(const std::vector<T>& forces)
        {
            const std::size_t expected
                = static_cast<std::size_t>(6) * model_->num_bodies() * batch_size();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (forces.size() != expected) {
                throw std::invalid_argument("SIMD external-force input has an incorrect size");
            }
#endif
            // forces[(robot * num_bodies + body) * 6 + component]. The buffer was sized at
            // construction, so this copy does not allocate.
            external_forces_ = forces;
            has_external_forces_ = expected != 0;
            generalized_accelerations_valid_ = false;
        }

        void clear_external_forces()
        {
            has_external_forces_ = false;
            generalized_accelerations_valid_ = false;
        }

        const T* external_forces_data() const
        {
            return has_external_forces_ ? external_forces_.data() : nullptr;
        }

        void download_body_poses(std::vector<SE3<T>>& output) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_bodies()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD body-pose output has an incorrect size");
            }
            if (!workspace_.has_body_poses() && expected != 0) {
                throw std::logic_error("No batched body poses have been computed");
            }
#endif
            const int count = model_->num_bodies();
            const int total = batch_size();
            workspace_.parallel_for(workspace_.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, total - base);
                for (int body = 0; body < count; ++body) {
                    const auto& packed
                        = workspace_.pose_data()[workspace_.body_index(body, packed_robot)];
                    Workspace<T, Width>::unpack_pose_lanes(
                        packed, lanes, [&](int lane, const SE3<T>& pose) {
                            output[static_cast<std::size_t>(base + lane) * count + body] = pose;
                        });
                }
            });
        }

        void download_frame_poses(std::vector<SE3<T>>& output) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_frames()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD frame-pose output has an incorrect size");
            }
            if (!workspace_.has_frame_poses() && expected != 0) {
                throw std::logic_error("No batched frame poses have been computed");
            }
#endif
            const int count = model_->num_frames();
            const int total = batch_size();
            workspace_.parallel_for(workspace_.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, total - base);
                for (int frame = 0; frame < count; ++frame) {
                    const auto& packed
                        = workspace_.frame_pose_data()[workspace_.frame_index(frame, packed_robot)];
                    Workspace<T, Width>::unpack_pose_lanes(
                        packed, lanes, [&](int lane, const SE3<T>& pose) {
                            output[static_cast<std::size_t>(base + lane) * count + frame] = pose;
                        });
                }
            });
        }

        // Host output is robot-major: values[environment * num_bodies + body].
        void download_body_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(output, reference, false);
        }

        void download_body_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_body_motions(output, reference, true);
        }

        // Host output is robot-major: values[environment * num_frames + frame].
        void download_frame_velocities(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(output, reference, false);
        }

        void download_frame_accelerations(std::vector<SpatialMotion<T>>& output,
            ReferenceFrame reference = ReferenceFrame::Local) const
        {
            download_frame_motions(output, reference, true);
        }

    private:
        const Model<T>* model_ { };
        BatchState<T> state_;
        Workspace<T, Width> workspace_;
        std::vector<T> jacobian_;
        std::vector<T> external_forces_;
        bool jacobian_valid_ { false };
        bool has_external_forces_ { false };
        bool generalized_accelerations_valid_ { false };

        template <class U, int W> friend void aba(const Model<U>&, Batch<U, W>&);
        template <class U, int W>
        friend void aba_derivatives(const Model<U>&, Batch<U, W>&, U*, U*, U*);
        template <class U, int W>
        friend void body_jacobian(const Model<U>&, Batch<U, W>&, int, ReferenceFrame);
        template <class U, int W>
        friend void frame_jacobian(const Model<U>&, Batch<U, W>&, int, ReferenceFrame);

        void mark_generalized_accelerations() { generalized_accelerations_valid_ = true; }
        void mark_jacobian() { jacobian_valid_ = true; }

        void validate_state(const BatchState<T>& state) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            state.validate();
            if (state.batch_size != batch_size() || state.nq != model_->nq()
                || state.nv != model_->nv()) {
                throw std::invalid_argument("SIMD batch state dimensions do not match model");
            }
#else
            (void)state;
#endif
        }

        void download_body_motions(std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            bool acceleration) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
#endif
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_bodies()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD body-motion output has an incorrect size");
            }
            if (expected != 0
                && (acceleration ? !workspace_.has_body_accelerations()
                                 : !workspace_.has_body_velocities())) {
                throw std::logic_error(acceleration
                        ? "No batched body accelerations have been computed"
                        : "No batched body velocities have been computed");
            }
            if (expected != 0 && reference != ReferenceFrame::Local
                && !workspace_.has_body_poses()) {
                throw std::logic_error("Body poses must be computed before world-frame output");
            }
#endif
            const int count = model_->num_bodies();
            const int total = batch_size();
            const auto* motions = acceleration ? workspace_.a_data() : workspace_.v_data();
            workspace_.parallel_for(workspace_.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, total - base);
                for (int body = 0; body < count; ++body) {
                    SpatialMotion<Pack<T, Width>> value
                        = motions[workspace_.body_index(body, packed_robot)];
                    if (reference != ReferenceFrame::Local) {
                        value = articulus::express_motion(value,
                            workspace_.pose_data()[workspace_.body_index(body, packed_robot)],
                            reference);
                    }
                    Workspace<T, Width>::unpack_motion_lanes(
                        value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                            output[static_cast<std::size_t>(base + lane) * count + body] = motion;
                        });
                }
            });
        }

        void download_frame_motions(std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            bool acceleration) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
#endif
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_frames()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD frame-motion output has an incorrect size");
            }
            if (expected != 0
                && (acceleration ? !workspace_.has_frame_accelerations()
                                 : !workspace_.has_frame_velocities())) {
                throw std::logic_error(acceleration
                        ? "No batched frame accelerations have been computed"
                        : "No batched frame velocities have been computed");
            }
            if (expected != 0 && reference != ReferenceFrame::Local
                && !workspace_.has_body_poses()) {
                throw std::logic_error("Body poses must be computed before world-frame output");
            }
#endif
            const int count = model_->num_frames();
            const int total = batch_size();
            const auto* motions
                = acceleration ? workspace_.frame_a_data() : workspace_.frame_v_data();
            workspace_.parallel_for(workspace_.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, total - base);
                for (int frame = 0; frame < count; ++frame) {
                    SpatialMotion<Pack<T, Width>> value
                        = motions[workspace_.frame_index(frame, packed_robot)];
                    if (reference != ReferenceFrame::Local) {
                        const int body = model_->frames()[frame].parent_body;
                        const auto& body_pose
                            = workspace_.pose_data()[workspace_.body_index(body, packed_robot)];
                        value = articulus::express_motion(
                            value, body_pose * workspace_.frame_transform_data()[frame], reference);
                    }
                    Workspace<T, Width>::unpack_motion_lanes(
                        value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                            output[static_cast<std::size_t>(base + lane) * count + frame] = motion;
                        });
                }
            });
        }
    };

} // namespace articulus::simd
