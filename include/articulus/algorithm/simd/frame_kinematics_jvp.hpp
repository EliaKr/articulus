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

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void frame_kinematics_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic, Layout>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_da = block.input(da, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count
                        = Layout == ArrayLayout::robot_major ? frame_count : 0;
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::frame_kinematics_jvp(context, frames,
                        frame_count, support, support_count, pose_tangent, velocity_tangent,
                        acceleration_tangent);
                });
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width, class Target>
        void target_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent)
        {
            const int nv = model.nv();
            const int support_count = compute_target_support(model, workspace, target);
            const int* support = workspace.frame_support();
            for_each_support_pack<HasMimic, Layout>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? nv : 0;
                    context.dq_input = pack_dq;
                    articulus::detail::algorithm_core::target_jacobian_columns(
                        context, target, support, support_count, jacobian, jacobian_tangent);
                });
        }

        template <ArrayLayout Layout, class T, int Width, class Target>
        void target_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent)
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
                target_jacobian_jvp_pass<true, Layout>(
                    model, workspace, q, dq, target, jacobian, jacobian_tangent);
            } else {
                target_jacobian_jvp_pass<false, Layout>(
                    model, workspace, q, dq, target, jacobian, jacobian_tangent);
            }
        }

        template <ArrayLayout Layout, class T, int Width>
        void frame_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int frame, T* jacobian, T* jacobian_tangent)
        {
            validate_frame_kinematics(model, workspace, &frame, 1);
            target_jacobian_jvp_impl<Layout>(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianFrameTarget { frame }, jacobian,
                jacobian_tangent);
        }

        template <ArrayLayout Layout, class T, int Width>
        void body_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int body, T* jacobian, T* jacobian_tangent)
        {
            validate_body_target(model, workspace, body);
            target_jacobian_jvp_impl<Layout>(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianBodyTarget { body }, jacobian,
                jacobian_tangent);
        }

        template <ArrayLayout Layout, class T, int Width>
        void frame_kinematics_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_jvp_pass<true, Layout>(model, workspace, q, v, a, dq, dv, da,
                    frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
            } else {
                frame_kinematics_jvp_pass<false, Layout>(model, workspace, q, v, a, dq, dv, da,
                    frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics_jvp`; every array is per robot. */
    template <class T, int Width>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const int* frames,
        int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent)
    {
        detail::frame_kinematics_jvp_impl<ArrayLayout::coordinate_major>(model, workspace, q, v, a,
            dq, dv, da, frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
    }

    // clang-format off
    /** @brief See `articulus::frame_jacobian_jvp`: `array[(column * 6 + component) * batch +
     * robot]`. */
    template <class T, int Width>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int frame, T* jacobian, T* jacobian_tangent)
    {
        detail::frame_jacobian_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, dq, frame, jacobian, jacobian_tangent);
    }

    /** @brief See `articulus::body_jacobian_jvp`: `array[(column * 6 + component) * batch +
     * robot]`. */
    template <class T, int Width>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int body, T* jacobian, T* jacobian_tangent)
    {
        detail::body_jacobian_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, dq, body, jacobian, jacobian_tangent);
    }

    namespace robot_major
    {

        /** @brief `array[robot * nv * 6 + column * 6 + component]`. */
        template <class T, int Width>
        void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* dq, int body, T* jacobian, T* jacobian_tangent)
        {
            detail::body_jacobian_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q, dq, body, jacobian, jacobian_tangent);
        }

        /** @brief `array[robot * nv * 6 + column * 6 + component]`. */
        template <class T, int Width>
        void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* dq, int frame, T* jacobian, T* jacobian_tangent)
        {
            detail::frame_jacobian_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q, dq, frame, jacobian, jacobian_tangent);
        }

        template <class T, int Width>
        void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* dq, const T* dv, const T* da, const int* frames,
            int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent)
        {
            detail::frame_kinematics_jvp_impl<ArrayLayout::robot_major>(model, workspace, q, v, a,
                dq, dv, da, frames, frame_count, pose_tangent, velocity_tangent,
                acceleration_tangent);
        }

    } // namespace robot_major

} // namespace articulus::simd
