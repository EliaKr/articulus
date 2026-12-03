#pragma once

// clang-format off
/**
 * @file frame_kinematics_jvp.hpp
 * @brief Packed CPU SIMD tangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_da = block.input(da, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count;
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::frame_kinematics_jvp(context, frames,
                        frame_count, support, support_count, pose_tangent, velocity_tangent,
                        acceleration_tangent, pose, velocity, acceleration, reference);
                });
        }

        template <bool HasMimic, class T, int Width, class Target>
        void target_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            const int nv = model.nv();
            const int support_count = compute_target_support(model, workspace, target);
            const int* support = workspace.frame_support();
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::target_jacobian_columns(context, target,
                        support, support_count, jacobian, jacobian_tangent, reference);
                });
        }

        template <class T, int Width, class Target>
        void target_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(model.nv()) * 6 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(jacobian_tangent, entries, T(0));
            }
            if (model.num_mimic_joints() > 0) {
                target_jacobian_jvp_pass<true>(
                    model, workspace, q, dq, target, jacobian, jacobian_tangent, reference);
            } else {
                target_jacobian_jvp_pass<false>(
                    model, workspace, q, dq, target, jacobian, jacobian_tangent, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void frames_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* frames, int frame_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference)
        {
            const int nv = model.nv();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            const int* support = workspace.frame_support();
            std::vector<int> chain_offsets(static_cast<std::size_t>(frame_count) + 1);
            std::vector<int> chain_bodies(static_cast<std::size_t>(frame_count)
                * static_cast<std::size_t>(model.num_bodies()));
            const ModelView<T> view = model.view();
            articulus::detail::algorithm_core::build_frame_chains(
                frames, frame_count, [&](int body) { return view.parent[body]; },
                [&](int frame) { return view.frames[frame].parent_body; }, chain_offsets.data(),
                chain_bodies.data());
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count * nv;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::frames_jacobian_columns(context, frames,
                        frame_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                        jacobian_tangent, reference);
                });
        }

        template <class T, int Width>
        void frames_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* frames, int frame_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
            workspace.invalidate_body_state();
            const std::size_t entries = static_cast<std::size_t>(frame_count) * model.nv() * 6
                * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(jacobian_tangent, entries, T(0));
            }
            if (frame_count == 0) {
                return;
            }
            if (model.num_mimic_joints() > 0) {
                frames_jacobian_jvp_pass<true>(model, workspace, q, dq, frames, frame_count,
                    jacobian, jacobian_tangent, reference);
            } else {
                frames_jacobian_jvp_pass<false>(model, workspace, q, dq, frames, frame_count,
                    jacobian, jacobian_tangent, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void bodies_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* bodies, int body_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference)
        {
            const int nv = model.nv();
            const int support_count = compute_body_support(model, workspace, bodies, body_count);
            const int* support = workspace.frame_support();
            std::vector<int> chain_offsets(static_cast<std::size_t>(body_count) + 1);
            std::vector<int> chain_bodies(static_cast<std::size_t>(body_count)
                * static_cast<std::size_t>(model.num_bodies()));
            const ModelView<T> view = model.view();
            articulus::detail::algorithm_core::build_body_chains(
                bodies, body_count, [&](int body) { return view.parent[body]; },
                chain_offsets.data(), chain_bodies.data());
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = body_count * nv;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies,
                        body_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                        jacobian_tangent, reference);
                });
        }

        template <class T, int Width>
        void bodies_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* bodies, int body_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference)
        {
            validate_body_list(model, workspace, bodies, body_count);
            workspace.invalidate_body_state();
            const std::size_t entries = static_cast<std::size_t>(body_count) * model.nv() * 6
                * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(jacobian_tangent, entries, T(0));
            }
            if (body_count == 0) {
                return;
            }
            if (model.num_mimic_joints() > 0) {
                bodies_jacobian_jvp_pass<true>(model, workspace, q, dq, bodies, body_count,
                    jacobian, jacobian_tangent, reference);
            } else {
                bodies_jacobian_jvp_pass<false>(model, workspace, q, dq, bodies, body_count,
                    jacobian, jacobian_tangent, reference);
            }
        }

        template <class T, int Width>
        void frame_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int frame, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, &frame, 1);
            target_jacobian_jvp_impl(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianFrameTarget { frame }, jacobian,
                jacobian_tangent, reference);
        }

        template <class T, int Width>
        void body_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int body, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
            validate_body_target(model, workspace, body);
            target_jacobian_jvp_impl(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianBodyTarget { body }, jacobian,
                jacobian_tangent, reference);
        }

        template <class T, int Width>
        void frame_kinematics_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_jvp_pass<true>(model, workspace, q, v, a, dq, dv, da, frames,
                    frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                    velocity, acceleration, reference);
            } else {
                frame_kinematics_jvp_pass<false>(model, workspace, q, v, a, dq, dv, da, frames,
                    frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                    velocity, acceleration, reference);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics_jvp`; every array is per robot. */
    template <class T, int Width>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const int* frames,
        int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent,
        T* pose = nullptr, T* velocity = nullptr, T* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_jvp_impl(model, workspace, q, v, a, dq, dv, da, frames,
            frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose, velocity,
            acceleration, reference);
    }

    // clang-format off
    /** @brief See `articulus::frame_jacobian_jvp`: `array[(column * 6 + component) * batch +
     * robot]`. */
    template <class T, int Width>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int frame, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_jacobian_jvp_impl(
            model, workspace, q, dq, frame, jacobian, jacobian_tangent, reference);
    }

    /** @brief Multi-frame `frame_jacobian_jvp`: layout
     * `array[((robot * frame_count + f) * nv + column) * 6 + component]`. */
    template <class T, int Width>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, const int* frames, int frame_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frames_jacobian_jvp_impl(
            model, workspace, q, dq, frames, frame_count, jacobian, jacobian_tangent, reference);
    }

    /** @brief See `articulus::body_jacobian_jvp`: `array[(column * 6 + component) * batch +
     * robot]`. */
    template <class T, int Width>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int body, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::body_jacobian_jvp_impl(
            model, workspace, q, dq, body, jacobian, jacobian_tangent, reference);
    }

    /** @brief Multi-body `body_jacobian_jvp`: layout
     * `array[((robot * body_count + b) * nv + column) * 6 + component]`. */
    template <class T, int Width>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, const int* bodies, int body_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::bodies_jacobian_jvp_impl(
            model, workspace, q, dq, bodies, body_count, jacobian, jacobian_tangent, reference);
    }


} // namespace articulus::simd
