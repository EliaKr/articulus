#pragma once

/**
 * @file frame_kinematics.hpp
 * @brief Packed CPU SIMD frame poses, velocities and accelerations, and their JVPs and VJPs.
 *
 * @details
 * The same quantities and conventions as the scalar `algorithm/frame_kinematics.hpp`, for every
 * robot of a batch. Frame arrays are `array[(index * entries + entry) * batch_size + robot]`, with
 * 12 entries per pose (rotation row-major, then translation) and 6 per motion (angular first).
 * `simd::robot_major` takes `array[robot * frame_count * entries + index * entries + entry]`.
 */

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/batch/simd/workspace.hpp>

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

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void frame_kinematics_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count, T* pose,
            T* velocity, T* acceleration)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count
                        = Layout == ArrayLayout::robot_major ? frame_count : 0;
                    articulus::detail::algorithm_core::frame_kinematics(
                        context, frames, frame_count, pose, velocity, acceleration);
                });
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void frame_kinematics_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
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
                        frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
                });
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void frame_kinematics_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count,
            const T* pose_bar, const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar,
            T* a_bar)
        {
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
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
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_a_bar;
                    articulus::detail::algorithm_core::frame_kinematics_vjp(
                        context, frames, frame_count, pose_bar, velocity_bar, acceleration_bar);
                    block.store(pack_q_bar, q_bar, nv);
                    if (v_bar != nullptr) {
                        block.store(pack_v_bar, v_bar, nv);
                    }
                    if (a_bar != nullptr) {
                        block.store(pack_a_bar, a_bar, nv);
                    }
                });
        }

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void center_of_mass_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* com_bar, T* q_bar)
        {
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    T* pack_q_bar = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_major_count = Layout == ArrayLayout::robot_major ? 1 : 0;
                    context.q_bar_output = pack_q_bar;
                    articulus::detail::algorithm_core::center_of_mass_vjp(context, com_bar);
                    block.store(pack_q_bar, q_bar, nv);
                });
        }

        template <ArrayLayout Layout, class T, int Width>
        void center_of_mass_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* com_bar, T* q_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                center_of_mass_vjp_pass<true, Layout>(model, workspace, q, com_bar, q_bar);
            } else {
                center_of_mass_vjp_pass<false, Layout>(model, workspace, q, com_bar, q_bar);
            }
        }

        template <ArrayLayout Layout, class T, int Width>
        void frame_kinematics_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const int* frames, int frame_count, T* pose,
            T* velocity, T* acceleration)
        {
            validate_frame_kinematics(model, workspace, frames, frame_count);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_pass<true, Layout>(
                    model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
            } else {
                frame_kinematics_pass<false, Layout>(
                    model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
            }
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

    /** @brief See `articulus::frame_kinematics`; every array is per robot, as in the file notes. */
    template <class T, int Width>
    void frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
        T* acceleration)
    {
        detail::frame_kinematics_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
    }

    /** @brief See `articulus::frame_kinematics_jvp`; every array is per robot. */
    template <class T, int Width>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const int* frames,
        int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent)
    {
        detail::frame_kinematics_jvp_impl<ArrayLayout::coordinate_major>(model, workspace, q, v, a,
            dq, dv, da, frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
    }

    /** @brief See `articulus::frame_kinematics_vjp`; every array is per robot. */
    template <class T, int Width>
    void frame_kinematics_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
    {
        detail::frame_kinematics_vjp_impl<ArrayLayout::coordinate_major>(model, workspace, q, v, a,
            frames, frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @brief See `articulus::center_of_mass_vjp`: `com_bar[entry * batch_size + robot]`, and `q_bar`
     * in the layout of `v`.
     */
    // clang-format on
    template <class T, int Width>
    void center_of_mass_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* com_bar, T* q_bar)
    {
        detail::center_of_mass_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, com_bar, q_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void center_of_mass_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* com_bar, T* q_bar)
        {
            detail::center_of_mass_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q, com_bar, q_bar);
        }

        template <class T, int Width>
        void frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
            T* acceleration)
        {
            detail::frame_kinematics_impl<ArrayLayout::robot_major>(
                model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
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
