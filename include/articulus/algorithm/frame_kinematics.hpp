#pragma once

/**
 * @file frame_kinematics.hpp
 * @brief The poses, velocities and accelerations of some frames, and their JVPs and VJPs.
 *
 * @details
 * A pose's tangent and cotangent live on the frame's local twist, angular first, so the JVP of a
 * pose is @f$J(q)\,dq@f$ and its VJP is @f$J(q)^T\bar w@f$, with @f$J@f$ the frame's local
 * Jacobian, without assembling @f$J@f$. Velocities and accelerations are in the local frame and
 * exclude gravity. Several frames share one pass over the tree, so it is cheaper to ask for them
 * together.
 */

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>
#include <articulus/algorithm/workspace.hpp>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void check_frame_list(const ModelView<T>& model, const int* frames, int frame_count)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            for (int index = 0; index < frame_count; ++index) {
                if (frames == nullptr || frames[index] < 0 || frames[index] >= model.nframes) {
                    throw std::out_of_range("Articulus frame index is out of range");
                }
            }
#else
            (void)model;
            (void)frames;
            (void)frame_count;
#endif
        }

        // The transforms of the frames' support, whose size this returns; the list is in
        // workspace.frame_support.
        template <bool HasMimic, class T>
        int compute_frame_support(const ModelView<T>& model, const T* q, Workspace<T>& workspace,
            const int* frames, int frame_count)
        {
            workspace.invalidate_body_state();
            const int count = algorithm_core::frame_support(
                frames, frame_count, model.njoints, [&](int body) { return model.parent[body]; },
                [&](int frame) { return model.frames[frame].parent_body; },
                workspace.frame_support.data());
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::compute_support_transforms(
                context, workspace.frame_support.data(), count);
            return count;
        }

        template <bool HasMimic, class T>
        DynamicsContext<T, HasMimic> frame_kinematics_context(
            const ModelView<T>& model, Workspace<T>& workspace, const T* v, const T* a)
        {
            return DynamicsContext<T, HasMimic> { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data() };
        }

        template <bool HasMimic, class T>
        void frame_kinematics_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
            T* acceleration)
        {
            const int support
                = compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = frame_kinematics_context<HasMimic>(model, workspace, v, a);
            algorithm_core::frame_kinematics(context, frames, frame_count,
                workspace.frame_support.data(), support, pose, velocity, acceleration);
        }

        template <bool HasMimic, class T>
        void frame_kinematics_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent)
        {
            const int support
                = compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = frame_kinematics_context<HasMimic>(model, workspace, v, a);
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            algorithm_core::frame_kinematics_jvp(context, frames, frame_count,
                workspace.frame_support.data(), support, pose_tangent, velocity_tangent,
                acceleration_tangent);
        }

        template <bool HasMimic, class T>
        void frame_kinematics_vjp_impl(const ModelView<T>& model, Workspace<T>& workspace,
            VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const T* pose_bar, const T* velocity_bar, const T* acceleration_bar,
            T* q_bar, T* v_bar, T* a_bar)
        {
            const int support
                = compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = frame_kinematics_context<HasMimic>(model, workspace, v, a);
            std::fill(q_bar, q_bar + model.nv, T(0));
            if (v_bar != nullptr) {
                std::fill(v_bar, v_bar + model.nv, T(0));
            }
            if (a_bar != nullptr) {
                std::fill(a_bar, a_bar + model.nv, T(0));
            }
            context.velocity_cotangent_data = vjp.velocity_cotangent_data();
            context.acceleration_cotangent_data = vjp.acceleration_cotangent_data();
            context.force_cotangent_data = vjp.force_cotangent_data();
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            context.a_bar_output = a_bar;
            algorithm_core::frame_kinematics_vjp(context, frames, frame_count,
                workspace.frame_support.data(), support, pose_bar, velocity_bar, acceleration_bar);
        }

        template <class T> void check_body_target(const ModelView<T>& model, int body)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (body < 0 || body >= model.njoints) {
                throw std::out_of_range("Articulus body index is out of range");
            }
#else
            (void)model;
            (void)body;
#endif
        }

        // The transforms of a Jacobian target's support, whose size this returns.
        template <bool HasMimic, class T, class Target>
        int compute_target_support(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, const Target& target)
        {
            workspace.invalidate_body_state();
            const int first = target.parent_body(model);
            const int count = algorithm_core::frame_support(
                &first, 1, model.njoints, [&](int body) { return model.parent[body]; },
                [](int body) { return body; }, workspace.frame_support.data());
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::compute_support_transforms(
                context, workspace.frame_support.data(), count);
            return count;
        }

        template <class T, class Target>
        void target_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* dq, const Target& target, T* jacobian, T* jacobian_tangent)
        {
            const std::size_t entries = static_cast<std::size_t>(model.nv) * 6;
            if (jacobian != nullptr) {
                std::fill(jacobian, jacobian + entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill(jacobian_tangent, jacobian_tangent + entries, T(0));
            }
            const auto run = [&](auto mimic) {
                constexpr bool HasMimic = decltype(mimic)::value;
                const int support = compute_target_support<HasMimic>(model, q, workspace, target);
                auto context = frame_kinematics_context<HasMimic>(model, workspace,
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
                context.dq_input = dq;
                algorithm_core::target_jacobian_columns(context, target,
                    workspace.frame_support.data(), support, jacobian, jacobian_tangent);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T, class Target>
        void target_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const Target& target, const T* jacobian_bar, T* q_bar)
        {
            std::fill(q_bar, q_bar + model.nv, T(0));
            const auto run = [&](auto mimic) {
                constexpr bool HasMimic = decltype(mimic)::value;
                const int support = compute_target_support<HasMimic>(model, q, workspace, target);
                auto context = frame_kinematics_context<HasMimic>(model, workspace,
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.q_bar_output = q_bar;
                algorithm_core::target_jacobian_vjp(
                    context, target, workspace.frame_support.data(), support, jacobian_bar);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief A frame's local Jacobian and, optionally, its analytical tangent along `dq`.
     *
     * Both are `array[column * 6 + component]`, angular first, a layout chosen so that the columns
     * are contiguous; pass `nullptr` for what is not needed.
     *
     * @param dq Tangent of `q`, `nv` values; needed for `jacobian_tangent`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, int frame, T* jacobian, T* jacobian_tangent)
    {
        detail::check_frame_list(model, &frame, 1);
        detail::target_jacobian_jvp(model, workspace, q, dq,
            detail::algorithm_core::JacobianFrameTarget { frame }, jacobian, jacobian_tangent);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        int frame, T* jacobian, T* jacobian_tangent)
    {
        frame_jacobian_jvp(model.view(), workspace, q, dq, frame, jacobian, jacobian_tangent);
    }

    // clang-format off
    /**
     * @brief The `q` cotangent of a frame's local Jacobian, without any second-order tensor.
     *
     * @param jacobian_bar `jacobian_bar[column * 6 + component]`.
     * @param q_bar Output, `nv` values.
     */
    // clang-format on
    template <class T>
    void frame_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        int frame, const T* jacobian_bar, T* q_bar)
    {
        detail::check_frame_list(model, &frame, 1);
        detail::target_jacobian_vjp(model, workspace, q,
            detail::algorithm_core::JacobianFrameTarget { frame }, jacobian_bar, q_bar);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q, int frame,
        const T* jacobian_bar, T* q_bar)
    {
        frame_jacobian_vjp(model.view(), workspace, q, frame, jacobian_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief A body's local Jacobian and, optionally, its analytical tangent along `dq`, with the
     * layout of `frame_jacobian_jvp`. Only the body's ancestors are visited.
     */
    // clang-format on
    template <class T>
    void body_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, int body, T* jacobian, T* jacobian_tangent)
    {
        detail::check_body_target(model, body);
        detail::target_jacobian_jvp(model, workspace, q, dq,
            detail::algorithm_core::JacobianBodyTarget { body }, jacobian, jacobian_tangent);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        int body, T* jacobian, T* jacobian_tangent)
    {
        body_jacobian_jvp(model.view(), workspace, q, dq, body, jacobian, jacobian_tangent);
    }

    /** @brief The `q` cotangent of a body's local Jacobian; see `frame_jacobian_vjp`. */
    template <class T>
    void body_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int body,
        const T* jacobian_bar, T* q_bar)
    {
        detail::check_body_target(model, body);
        detail::target_jacobian_vjp(model, workspace, q,
            detail::algorithm_core::JacobianBodyTarget { body }, jacobian_bar, q_bar);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q, int body,
        const T* jacobian_bar, T* q_bar)
    {
        body_jacobian_vjp(model.view(), workspace, q, body, jacobian_bar, q_bar);
    }

    // clang-format off
    /**
     * @brief Compute the world poses, local velocities and local accelerations of some frames.
     *
     * @param model Articulated model.
     * @param workspace Reusable workspace.
     * @param q Configuration, `nq` values.
     * @param v Velocity, `nv` values; needed for `velocity` and `acceleration`, otherwise `nullptr`.
     * @param a Acceleration, `nv` values; needed for `acceleration`, otherwise `nullptr`.
     * @param frames The frames, `frame_count` indices.
     * @param frame_count Number of frames.
     * @param pose Output or `nullptr`: `pose[index * 12 + entry]`, the rotation row-major and then the translation.
     * @param velocity Output or `nullptr`: `velocity[index * 6 + component]`, angular first.
     * @param acceleration Output or `nullptr`: same layout, without gravity.
     * @throws std::out_of_range When validation is on and a frame is not in the model.
     */
    // clang-format on
    template <class T>
    void frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
        T* acceleration)
    {
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_impl<true>(
                model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
        } else {
            detail::frame_kinematics_impl<false>(
                model, workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, const int* frames, int frame_count, T* pose, T* velocity, T* acceleration)
    {
        frame_kinematics(
            model.view(), workspace, q, v, a, frames, frame_count, pose, velocity, acceleration);
    }

    // clang-format off
    /**
     * @brief Directional derivatives of `frame_kinematics` along `(dq, dv, da)`.
     *
     * @param dq Tangent of `q`, `nv` values. A pose's tangent is the frame's local twist `J(q) dq`.
     * @param dv Tangent of `v`, `nv` values; needed for the velocity and acceleration tangents.
     * @param da Tangent of `a`, `nv` values, or `nullptr` for zero.
     * @param pose_tangent Output or `nullptr`: `pose_tangent[index * 6 + component]`, angular first.
     * @param velocity_tangent Output or `nullptr`: same layout.
     * @param acceleration_tangent Output or `nullptr`: same layout.
     */
    // clang-format on
    template <class T>
    void frame_kinematics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent)
    {
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_jvp_impl<true>(model, workspace, jvp, q, v, a, dq, dv, da,
                frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
        } else {
            detail::frame_kinematics_jvp_impl<false>(model, workspace, jvp, q, v, a, dq, dv, da,
                frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent)
    {
        frame_kinematics_jvp(model.view(), workspace, jvp, q, v, a, dq, dv, da, frames, frame_count,
            pose_tangent, velocity_tangent, acceleration_tangent);
    }

    // clang-format off
    /**
     * @brief Cotangents of `frame_kinematics`, without assembling any Jacobian.
     *
     * Given cotangents on the frames' outputs, computes `q_bar`, `v_bar`, `a_bar` such that the
     * inner product of the cotangents with the output tangents equals
     * `q_bar . dq + v_bar . dv + a_bar . da`.
     *
     * @param pose_bar Cotangent or `nullptr`: `pose_bar[index * 6 + component]`, on the local twist.
     * @param velocity_bar Cotangent or `nullptr`: same layout.
     * @param acceleration_bar Cotangent or `nullptr`: same layout.
     * @param q_bar Output, `nv` values.
     * @param v_bar Output, `nv` values; needed with `velocity_bar` or `acceleration_bar`.
     * @param a_bar Output, `nv` values; needed with `acceleration_bar`.
     */
    // clang-format on
    template <class T>
    void frame_kinematics_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const int* frames,
        int frame_count, const T* pose_bar, const T* velocity_bar, const T* acceleration_bar,
        T* q_bar, T* v_bar, T* a_bar)
    {
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_vjp_impl<true>(model, workspace, vjp, q, v, a, frames,
                frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
        } else {
            detail::frame_kinematics_vjp_impl<false>(model, workspace, vjp, q, v, a, frames,
                frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar)
    {
        frame_kinematics_vjp(model.view(), workspace, vjp, q, v, a, frames, frame_count, pose_bar,
            velocity_bar, acceleration_bar, q_bar, v_bar, a_bar);
    }

} // namespace articulus
