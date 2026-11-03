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

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void frame_kinematics_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const T* pose_bar, const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar,
            T* a_bar)
        {
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic, Layout>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                    T* pack_a_bar = a_bar != nullptr ? block.output(nv) : nullptr;
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count
                        = Layout == ArrayLayout::robot_major ? frame_count : 0;
                    context.vjp_storage = &vjp_storage;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_a_bar;
                    articulus::detail::algorithm_core::frame_kinematics_vjp(context, frames,
                        frame_count, support, support_count, pose_bar, velocity_bar,
                        acceleration_bar);
                    block.store(pack_q_bar, q_bar, nv);
                    if (v_bar != nullptr) {
                        block.store(pack_v_bar, v_bar, nv);
                    }
                    if (a_bar != nullptr) {
                        block.store(pack_a_bar, a_bar, nv);
                    }
                });
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width, class Target>
        void target_jacobian_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const Target& target, const T* jacobian_bar, T* q_bar)
        {
            const int nv = model.nv();
            const int support_count = compute_target_support(model, workspace, target);
            const int* support = workspace.frame_support();
            for_each_support_pack<HasMimic, Layout>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? nv : 0;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::target_jacobian_vjp(
                        context, target, support, support_count, jacobian_bar);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <ArrayLayout Layout, class T, int Width, class Target>
        void target_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const Target& target, const T* jacobian_bar, T* q_bar)
        {
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                target_jacobian_vjp_pass<true, Layout>(
                    model, workspace, q, target, jacobian_bar, q_bar);
            } else {
                target_jacobian_vjp_pass<false, Layout>(
                    model, workspace, q, target, jacobian_bar, q_bar);
            }
        }

        template <ArrayLayout Layout, class T, int Width>
        void frame_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int frame, const T* jacobian_bar, T* q_bar)
        {
            validate_frame_kinematics(model, workspace, &frame, 1);
            target_jacobian_vjp_impl<Layout>(model, workspace, q,
                articulus::detail::algorithm_core::JacobianFrameTarget { frame }, jacobian_bar,
                q_bar);
        }

        template <ArrayLayout Layout, class T, int Width>
        void body_jacobian_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int body, const T* jacobian_bar, T* q_bar)
        {
            validate_body_target(model, workspace, body);
            target_jacobian_vjp_impl<Layout>(model, workspace, q,
                articulus::detail::algorithm_core::JacobianBodyTarget { body }, jacobian_bar,
                q_bar);
        }

        template <ArrayLayout Layout, class T, int Width>
        void frame_kinematics_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const T* pose_bar, const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar,
            T* a_bar)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_vjp_pass<true, Layout>(model, workspace, q, v, a, frames,
                    frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
            } else {
                frame_kinematics_vjp_pass<false, Layout>(model, workspace, q, v, a, frames,
                    frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics_vjp`; every array is per robot. */
    template <class T, int Width>
    void frame_kinematics_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
    {
        detail::frame_kinematics_vjp_impl<ArrayLayout::coordinate_major>(model, workspace, q, v, a,
            frames, frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
    }

    /** @brief See `articulus::frame_jacobian_vjp`, with the same layout. */
    template <class T, int Width>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int frame, const T* jacobian_bar, T* q_bar)
    {
        detail::frame_jacobian_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, frame, jacobian_bar, q_bar);
    }

    /** @brief See `articulus::body_jacobian_vjp`, with the same layout. */
    template <class T, int Width>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int body, const T* jacobian_bar, T* q_bar)
    {
        detail::body_jacobian_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, body, jacobian_bar, q_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void body_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            int body, const T* jacobian_bar, T* q_bar)
        {
            detail::body_jacobian_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q, body, jacobian_bar, q_bar);
        }

        template <class T, int Width>
        void frame_jacobian_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            int frame, const T* jacobian_bar, T* q_bar)
        {
            detail::frame_jacobian_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q, frame, jacobian_bar, q_bar);
        }

        template <class T, int Width>
        void frame_kinematics_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
            const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
        {
            detail::frame_kinematics_vjp_impl<ArrayLayout::robot_major>(model, workspace, q, v, a,
                frames, frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
