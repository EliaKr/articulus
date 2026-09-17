#pragma once

#include <articulus/batch/batch.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace articulus::simd
{

    // Host-side batched execution object. It mirrors the ownership and data
    // movement vocabulary of cuda::Batch while keeping all data resident in
    // host memory. The state is degree-of-freedom-major and the workspace is
    // reused by all SIMD algorithms.
    template <class T, int Width = native_width_v<T>> class Batch
    {
    public:
        Batch(const Model<T>& model, int batch_size) :
            model_(&model), state_(model, batch_size), workspace_(model, batch_size)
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
        }

        void download_tau(BatchState<T>& destination) const
        {
            validate_state(destination);
            destination.tau = state_.tau;
        }

        void download_accelerations(BatchState<T>& destination) const
        {
            validate_state(destination);
            destination.a = state_.a;
        }

        void upload_external_forces(const std::vector<SpatialForce<T>>& forces)
        {
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_bodies()) * batch_size();
            if (forces.size() != expected) {
                throw std::invalid_argument("SIMD external-force input has an incorrect size");
            }
            external_forces_ = forces;
            has_external_forces_ = expected != 0;
        }

        void clear_external_forces() { has_external_forces_ = false; }

        const SpatialForce<T>* external_forces_data() const
        {
            return has_external_forces_ ? external_forces_.data() : nullptr;
        }

        void download_body_poses(std::vector<SE3<T>>& output) const
        {
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_bodies()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD body-pose output has an incorrect size");
            }
            for (int body = 0; body < model_->num_bodies(); ++body) {
                for (int robot = 0; robot < batch_size(); ++robot) {
                    output[static_cast<std::size_t>(body) * batch_size() + robot]
                        = workspace_.body_pose(body, robot);
                }
            }
        }

        void download_frame_poses(std::vector<SE3<T>>& output) const
        {
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_frames()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD frame-pose output has an incorrect size");
            }
            for (int frame = 0; frame < model_->num_frames(); ++frame) {
                for (int robot = 0; robot < batch_size(); ++robot) {
                    output[static_cast<std::size_t>(frame) * batch_size() + robot]
                        = workspace_.frame_pose(frame, robot);
                }
            }
        }

        // Host output is body-major: values[body * batch_size + environment].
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

        // Host output is frame-major: values[frame * batch_size + environment].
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
        std::vector<SpatialForce<T>> external_forces_;
        bool has_external_forces_ { false };

        void validate_state(const BatchState<T>& state) const
        {
            if (state.batch_size != batch_size() || state.nq != model_->nq()
                || state.nv != model_->nv()) {
                throw std::invalid_argument("SIMD batch state dimensions do not match model");
            }
        }

        void download_body_motions(std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            bool acceleration) const
        {
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_bodies()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD body-motion output has an incorrect size");
            }
            for (int body = 0; body < model_->num_bodies(); ++body) {
                for (int robot = 0; robot < batch_size(); ++robot) {
                    output[static_cast<std::size_t>(body) * batch_size() + robot] = acceleration
                        ? workspace_.body_acceleration(body, robot, reference)
                        : workspace_.body_velocity(body, robot, reference);
                }
            }
        }

        void download_frame_motions(std::vector<SpatialMotion<T>>& output, ReferenceFrame reference,
            bool acceleration) const
        {
            const std::size_t expected
                = static_cast<std::size_t>(model_->num_frames()) * batch_size();
            if (output.size() != expected) {
                throw std::invalid_argument("SIMD frame-motion output has an incorrect size");
            }
            for (int frame = 0; frame < model_->num_frames(); ++frame) {
                for (int robot = 0; robot < batch_size(); ++robot) {
                    output[static_cast<std::size_t>(frame) * batch_size() + robot] = acceleration
                        ? workspace_.frame_acceleration(frame, robot, reference)
                        : workspace_.frame_velocity(frame, robot, reference);
                }
            }
        }
    };

} // namespace articulus::simd
