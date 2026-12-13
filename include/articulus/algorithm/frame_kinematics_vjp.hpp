#pragma once

// clang-format off
/**
 * @file frame_kinematics_vjp.hpp
 * @brief Cotangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void frame_kinematics_vjp_impl(const ModelView<T>& model, Workspace<T>& workspace,
            VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const int* frames,
            int frame_count, const T* pose_bar, const T* velocity_bar, const T* acceleration_bar,
            T* q_bar, T* v_bar, T* a_bar, ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_vjp_workspace(model, vjp);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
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
                workspace.frame_support.data(), support, pose_bar, velocity_bar, acceleration_bar,
                reference);
        }

        template <class T, class Target>
        void target_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const Target& target, const T* jacobian_bar, T* q_bar, ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(
                jacobian_bar, static_cast<std::size_t>(model.nv) * 6, "jacobian_bar input");
            require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
            std::fill(q_bar, q_bar + model.nv, T(0));
            const auto run = [&](auto mimic) {
                constexpr bool HasMimic = decltype(mimic)::value;
                const int support = compute_target_support<HasMimic>(model, q, workspace, target);
                auto context = frame_kinematics_context<HasMimic>(model, workspace,
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.q_bar_output = q_bar;
                algorithm_core::target_jacobian_vjp(context, target, workspace.frame_support.data(),
                    support, jacobian_bar, reference);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T>
        void frames_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(jacobian_bar, static_cast<std::size_t>(frame_count) * model.nv * 6,
                "jacobian_bar input");
            require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
            std::fill(q_bar, q_bar + model.nv, T(0));
            if (frame_count == 0) {
                return;
            }
            std::vector<int> chain_offsets(static_cast<std::size_t>(frame_count) + 1);
            std::vector<int> chain_bodies(
                static_cast<std::size_t>(frame_count) * static_cast<std::size_t>(model.njoints));
            algorithm_core::build_frame_chains(
                frames, frame_count, [&](int body) { return model.parent[body]; },
                [&](int frame) { return model.frames[frame].parent_body; }, chain_offsets.data(),
                chain_bodies.data());
            const auto run = [&](auto mimic) {
                constexpr bool HasMimic = decltype(mimic)::value;
                (void)compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
                auto context = frame_kinematics_context<HasMimic>(model, workspace,
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.q_bar_output = q_bar;
                algorithm_core::frames_jacobian_vjp(context, frames, frame_count,
                    chain_offsets.data(), chain_bodies.data(), model.nv, jacobian_bar, reference);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T>
        void bodies_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_buffer(jacobian_bar, static_cast<std::size_t>(body_count) * model.nv * 6,
                "jacobian_bar input");
            require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
#endif
            std::fill(q_bar, q_bar + model.nv, T(0));
            if (body_count == 0) {
                return;
            }
            std::vector<int> chain_offsets(static_cast<std::size_t>(body_count) + 1);
            std::vector<int> chain_bodies(
                static_cast<std::size_t>(body_count) * static_cast<std::size_t>(model.njoints));
            algorithm_core::build_body_chains(
                bodies, body_count, [&](int body) { return model.parent[body]; },
                chain_offsets.data(), chain_bodies.data());
            const auto run = [&](auto mimic) {
                constexpr bool HasMimic = decltype(mimic)::value;
                (void)compute_body_support<HasMimic>(model, q, workspace, bodies, body_count);
                auto context = frame_kinematics_context<HasMimic>(model, workspace,
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
                context.minv_world_transform_data = workspace.minv_world_transform_data();
                context.q_bar_output = q_bar;
                algorithm_core::bodies_jacobian_vjp(context, bodies, body_count,
                    chain_offsets.data(), chain_bodies.data(), model.nv, jacobian_bar, reference);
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
     * @brief The `q` cotangent of a frame's Jacobian in `reference`, without any second-order tensor.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param frame Frame index.
     * @param jacobian_bar `jacobian_bar[column * 6 + component]`.
     * @param q_bar Output, `nv` values.
     * @param reference Reference frame of the Jacobian (local by default).
     */
    // clang-format on
    template <class T>
    void frame_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        int frame, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, &frame, 1);
        detail::target_jacobian_vjp(model, workspace, q,
            detail::algorithm_core::JacobianFrameTarget { frame }, jacobian_bar, q_bar, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q, int frame,
        const T* jacobian_bar, T* q_bar, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_vjp(model.view(), workspace, q, frame, jacobian_bar, q_bar, reference);
    }

    /** @brief The `q` cotangent of several frames' Jacobians in `reference` in one support pass;
     * layout `jacobian_bar[(frame_index * nv + column) * 6 + component]`. */
    template <class T>
    void frame_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, frames, frame_count);
        detail::frames_jacobian_vjp(
            model, workspace, q, frames, frame_count, jacobian_bar, q_bar, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const int* frames, int frame_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_vjp(
            model.view(), workspace, q, frames, frame_count, jacobian_bar, q_bar, reference);
    }

    /** @brief The `q` cotangent of a body's Jacobian in `reference`; see `frame_jacobian_vjp`. */
    template <class T>
    void body_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int body,
        const T* jacobian_bar, T* q_bar, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_body_target(model, body);
        detail::target_jacobian_vjp(model, workspace, q,
            detail::algorithm_core::JacobianBodyTarget { body }, jacobian_bar, q_bar, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q, int body,
        const T* jacobian_bar, T* q_bar, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_vjp(model.view(), workspace, q, body, jacobian_bar, q_bar, reference);
    }

    /** @brief The `q` cotangent of several bodies' Jacobians in `reference` in one support pass;
     * layout `jacobian_bar[(body_index * nv + column) * 6 + component]`. */
    template <class T>
    void body_jacobian_vjp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_body_list(model, bodies, body_count);
        detail::bodies_jacobian_vjp(
            model, workspace, q, bodies, body_count, jacobian_bar, q_bar, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_vjp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const int* bodies, int body_count, const T* jacobian_bar, T* q_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_vjp(
            model.view(), workspace, q, bodies, body_count, jacobian_bar, q_bar, reference);
    }

    // clang-format off
    /**
     * @brief Cotangents of `frame_kinematics`, without assembling any Jacobian.
     *
     * Given cotangents on the frames' outputs, computes `q_bar`, `v_bar`, `a_bar` such that the
     * inner product of the cotangents with the output tangents equals
     * `q_bar . dq + v_bar . dv + a_bar . da`.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param vjp VJP scratch paired with `model` (see `VjpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param frames The frames, `frame_count` indices.
     * @param frame_count Number of frames.
     * @param pose_bar Cotangent or `nullptr`: `pose_bar[index * 6 + component]`, on the local twist.
     * @param velocity_bar Cotangent or `nullptr`: same layout, expressed in `reference`.
     * @param acceleration_bar Cotangent or `nullptr`: same layout, expressed in `reference`.
     * @param q_bar Output, `nv` values.
     * @param v_bar Output, `nv` values; needed with `velocity_bar` or `acceleration_bar`.
     * @param a_bar Output, `nv` values; needed with `acceleration_bar`.
     * @param reference Reference frame of `velocity_bar` and `acceleration_bar` (local by default).
     */
    // clang-format on
    template <class T>
    void frame_kinematics_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* a, const int* frames,
        int frame_count, const T* pose_bar, const T* velocity_bar, const T* acceleration_bar,
        T* q_bar, T* v_bar, T* a_bar, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_vjp_impl<true>(model, workspace, vjp, q, v, a, frames,
                frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar,
                reference);
        } else {
            detail::frame_kinematics_vjp_impl<false>(model, workspace, vjp, q, v, a, frames,
                frame_count, pose_bar, velocity_bar, acceleration_bar, q_bar, v_bar, a_bar,
                reference);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* a, const int* frames, int frame_count, const T* pose_bar,
        const T* velocity_bar, const T* acceleration_bar, T* q_bar, T* v_bar, T* a_bar,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        frame_kinematics_vjp(model.view(), workspace, vjp, q, v, a, frames, frame_count, pose_bar,
            velocity_bar, acceleration_bar, q_bar, v_bar, a_bar, reference);
    }

} // namespace articulus
