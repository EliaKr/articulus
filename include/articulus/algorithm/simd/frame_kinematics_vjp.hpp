#pragma once

// clang-format off
/**
 * @file frame_kinematics_vjp.hpp
 * @brief Packed CPU SIMD cotangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const T* pose_bar, const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar,
            T* a_bar, ReferenceFrame reference)
        {
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                    T* pack_a_bar = a_bar != nullptr ? block.output(nv) : nullptr;
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count;
                    context.vjp_storage = &vjp_storage;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_a_bar;
                    articulus::detail::algorithm_core::frame_kinematics_vjp(context, frames,
                        frame_count, support, support_count, pose_bar, velocity_bar,
                        acceleration_bar, reference);
                    block.store(pack_q_bar, q_bar, nv);
                    if (v_bar != nullptr) {
                        block.store(pack_v_bar, v_bar, nv);
                    }
                    if (a_bar != nullptr) {
                        block.store(pack_a_bar, a_bar, nv);
                    }
                });
        }

        template <bool HasMimic, class T, int Width, class Target>
        void target_jacobian_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const Target& target, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
            const int nv = model.nv();
            const int support_count = compute_target_support(model, workspace, target);
            const int* support = workspace.frame_support();
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::target_jacobian_vjp(
                        context, target, support, support_count, jacobian_bar, reference);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <class T, int Width, class Target>
        void target_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const Target& target, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            articulus::detail::require_buffer(
                jacobian_bar, batch * model.nv() * 6, "jacobian_bar input");
            articulus::detail::require_buffer(q_bar, batch * model.nv(), "q_bar output");
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                target_jacobian_vjp_pass<true>(
                    model, workspace, q, target, jacobian_bar, q_bar, reference);
            } else {
                target_jacobian_vjp_pass<false>(
                    model, workspace, q, target, jacobian_bar, q_bar, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void frames_jacobian_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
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
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count * nv;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::frames_jacobian_vjp(context, frames,
                        frame_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian_bar,
                        reference);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <class T, int Width>
        void frames_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            articulus::detail::require_buffer(jacobian_bar,
                batch * static_cast<std::size_t>(frame_count) * model.nv() * 6,
                "jacobian_bar input");
            articulus::detail::require_buffer(q_bar, batch * model.nv(), "q_bar output");
#endif
            workspace.invalidate_body_state();
            if (frame_count == 0) {
                std::fill_n(
                    q_bar, static_cast<std::size_t>(model.nv()) * workspace.batch_size(), T(0));
                return;
            }
            if (model.num_mimic_joints() > 0) {
                frames_jacobian_vjp_pass<true>(
                    model, workspace, q, frames, frame_count, jacobian_bar, q_bar, reference);
            } else {
                frames_jacobian_vjp_pass<false>(
                    model, workspace, q, frames, frame_count, jacobian_bar, q_bar, reference);
            }
        }

        template <bool HasMimic, class T, int Width>
        void bodies_jacobian_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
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
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = body_count * nv;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::bodies_jacobian_vjp(context, bodies,
                        body_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian_bar,
                        reference);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <class T, int Width>
        void bodies_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
            validate_body_list(model, workspace, bodies, body_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            articulus::detail::require_buffer(jacobian_bar,
                batch * static_cast<std::size_t>(body_count) * model.nv() * 6,
                "jacobian_bar input");
            articulus::detail::require_buffer(q_bar, batch * model.nv(), "q_bar output");
#endif
            workspace.invalidate_body_state();
            if (body_count == 0) {
                std::fill_n(
                    q_bar, static_cast<std::size_t>(model.nv()) * workspace.batch_size(), T(0));
                return;
            }
            if (model.num_mimic_joints() > 0) {
                bodies_jacobian_vjp_pass<true>(
                    model, workspace, q, bodies, body_count, jacobian_bar, q_bar, reference);
            } else {
                bodies_jacobian_vjp_pass<false>(
                    model, workspace, q, bodies, body_count, jacobian_bar, q_bar, reference);
            }
        }

        template <class T, int Width>
        void frame_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int frame, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, &frame, 1);
            target_jacobian_vjp_impl(model, workspace, q,
                articulus::detail::algorithm_core::JacobianFrameTarget { frame }, jacobian_bar,
                q_bar, reference);
        }

        template <class T, int Width>
        void body_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int body, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
            validate_body_target(model, workspace, body);
            target_jacobian_vjp_impl(model, workspace, q,
                articulus::detail::algorithm_core::JacobianBodyTarget { body }, jacobian_bar, q_bar,
                reference);
        }

        template <class T, int Width>
        void frame_kinematics_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const T* pose_bar, const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar,
            T* a_bar, ReferenceFrame reference)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            articulus::detail::require_buffer(q_bar, batch * model.nv(), "q_bar output");
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_vjp_pass<true>(model, workspace, q, v, a, frames, frame_count,
                    pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar, reference);
            } else {
                frame_kinematics_vjp_pass<false>(model, workspace, q, v, a, frames, frame_count,
                    pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar, reference);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics_vjp`; every array is per robot. */
    template <class T, int Width = native_width_v<T>>
    void frame_kinematics_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_kinematics_vjp_impl(model, workspace, q, v, a, frames, frame_count, pose_bar,
            velocity_bar, acceleration_bar, q_bar, v_bar, a_bar, reference);
    }

    /** @brief See `articulus::frame_jacobian_vjp`, with the same layout. */
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int frame, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frame_jacobian_vjp_impl(model, workspace, q, frame, jacobian_bar, q_bar, reference);
    }

    /** @brief Multi-frame `frame_jacobian_vjp`: layout
     * `jacobian_bar[((robot * frame_count + f) * nv + column) * 6 + component]`. */
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::frames_jacobian_vjp_impl(
            model, workspace, q, frames, frame_count, jacobian_bar, q_bar, reference);
    }

    /** @brief See `articulus::body_jacobian_vjp`, with the same layout. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int body, const T* jacobian_bar, T* q_bar, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::body_jacobian_vjp_impl(model, workspace, q, body, jacobian_bar, q_bar, reference);
    }

    /** @brief Multi-body `body_jacobian_vjp`: layout
     * `jacobian_bar[((robot * body_count + b) * nv + column) * 6 + component]`. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::bodies_jacobian_vjp_impl(
            model, workspace, q, bodies, body_count, jacobian_bar, q_bar, reference);
    }

} // namespace articulus::simd
