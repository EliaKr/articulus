#pragma once

/**
 * @file frame_kinematics.hpp
 * @brief Packed CPU SIMD frame poses, velocities and accelerations; their JVPs and VJPs, and those
 * of frame and body Jacobians, are in `frame_kinematics_jvp.hpp` and `frame_kinematics_vjp.hpp`.
 *
 * @details
 * The same quantities and conventions as the scalar `algorithm/frame_kinematics.hpp`, for every
 * robot of a batch. Frame arrays are robot-major,
 * `array[(robot * frame_count + index) * entries + entry]`, with 12 entries per pose (rotation
 * row-major, then translation) and 6 per motion (angular first).
 */

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <stdexcept>

namespace articulus::simd
{
    namespace detail
    {

        template <class T, int Width>
        void validate_frame_kinematics(const Model<T>& model, const Workspace<T, Width>& workspace,
            const int* frames, int frame_count)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (frame_count < 0) {
                throw std::invalid_argument("SIMD frame count must be non-negative");
            }
            for (int index = 0; index < frame_count; ++index) {
                if (frames == nullptr || frames[index] < 0 || frames[index] >= model.num_frames()) {
                    throw std::out_of_range("SIMD frame index is out of range");
                }
            }
#else
            (void)model;
            (void)workspace;
            (void)frames;
            (void)frame_count;
#endif
        }

        template <class T, int Width>
        int compute_support(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* frames, int frame_count)
        {
            const ModelView<T> view = model.view();
            return articulus::detail::algorithm_core::frame_support(
                frames, frame_count, model.num_bodies(),
                [&](int body) { return view.parent[body]; },
                [&](int frame) { return view.frames[frame].parent_body; },
                workspace.frame_support());
        }

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count, T* pose,
            T* velocity, T* acceleration, ReferenceFrame reference)
        {
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count;
                    articulus::detail::algorithm_core::frame_kinematics(context, frames,
                        frame_count, support, support_count, pose, velocity, acceleration,
                        reference);
                });
        }

        template <class T, int Width, class Target>
        int compute_target_support(
            const Model<T>& model, Workspace<T, Width>& workspace, const Target& target)
        {
            const ModelView<T> view = model.view();
            const int first = target.parent_body(view);
            return articulus::detail::algorithm_core::frame_support(
                &first, 1, model.num_bodies(), [&](int body) { return view.parent[body]; },
                [](int body) { return body; }, workspace.frame_support());
        }

        template <class T, int Width>
        void validate_body_target(
            const Model<T>& model, const Workspace<T, Width>& workspace, int body)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (body < 0 || body >= model.num_bodies()) {
                throw std::out_of_range("SIMD body index is out of range");
            }
#else
            (void)model;
            (void)workspace;
            (void)body;
#endif
        }

        template <class T, int Width>
        void validate_body_list(const Model<T>& model, const Workspace<T, Width>& workspace,
            const int* bodies, int body_count)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (body_count < 0) {
                throw std::invalid_argument("SIMD body count must be non-negative");
            }
            for (int index = 0; index < body_count; ++index) {
                if (bodies == nullptr || bodies[index] < 0 || bodies[index] >= model.num_bodies()) {
                    throw std::out_of_range("SIMD body index is out of range");
                }
            }
#else
            (void)model;
            (void)workspace;
            (void)bodies;
            (void)body_count;
#endif
        }

        template <class T, int Width>
        int compute_body_support(const Model<T>& model, Workspace<T, Width>& workspace,
            const int* bodies, int body_count)
        {
            const ModelView<T> view = model.view();
            return articulus::detail::algorithm_core::build_body_support(
                bodies, body_count, model.num_bodies(), [&](int body) { return view.parent[body]; },
                workspace.frame_support());
        }

        template <class T, int Width>
        void frame_kinematics_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count, T* pose,
            T* velocity, T* acceleration, ReferenceFrame reference = ReferenceFrame::Local)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_pass<true>(model, workspace, q, v, a, frames, frame_count, pose,
                    velocity, acceleration, reference);
            } else {
                frame_kinematics_pass<false>(model, workspace, q, v, a, frames, frame_count, pose,
                    velocity, acceleration, reference);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics`; every array is per robot, as in the file notes. */
    template <class T, int Width = native_width_v<T>>
    void frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
        T* acceleration, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_impl(model, workspace, q, v, a, frames, frame_count, pose,
            velocity, acceleration, reference);
    }

} // namespace articulus::simd
