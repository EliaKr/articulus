#pragma once

// clang-format off
/**
 * @file frame_kinematics_jvp.hpp
 * @brief Tangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void frame_kinematics_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_jvp_workspace(model, jvp);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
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
                acceleration_tangent, pose, velocity, acceleration, reference);
        }

        template <class T, class Target>
        void target_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* dq, const Target& target, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            if (jacobian_tangent != nullptr) {
                require_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
            }
#endif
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
                    workspace.frame_support.data(), support, jacobian, jacobian_tangent, reference);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T>
        void frames_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* dq, const int* frames, int frame_count, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            if (jacobian_tangent != nullptr) {
                require_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
            }
#endif
            const std::size_t entries = static_cast<std::size_t>(frame_count) * model.nv * 6;
            if (jacobian != nullptr) {
                std::fill(jacobian, jacobian + entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill(jacobian_tangent, jacobian_tangent + entries, T(0));
            }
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
                context.dq_input = dq;
                algorithm_core::frames_jacobian_columns(context, frames, frame_count,
                    chain_offsets.data(), chain_bodies.data(), model.nv, jacobian, jacobian_tangent,
                    reference);
            };
            if (model.nmimic > 0) {
                run(std::true_type { });
            } else {
                run(std::false_type { });
            }
        }

        template <class T>
        void bodies_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            const T* dq, const int* bodies, int body_count, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            require_valid_reference_frame(reference);
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            if (jacobian_tangent != nullptr) {
                require_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
            }
#endif
            const std::size_t entries = static_cast<std::size_t>(body_count) * model.nv * 6;
            if (jacobian != nullptr) {
                std::fill(jacobian, jacobian + entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill(jacobian_tangent, jacobian_tangent + entries, T(0));
            }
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
                context.dq_input = dq;
                algorithm_core::bodies_jacobian_columns(context, bodies, body_count,
                    chain_offsets.data(), chain_bodies.data(), model.nv, jacobian, jacobian_tangent,
                    reference);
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
     * @brief A frame's Jacobian in `reference` and, optionally, its analytical tangent along `dq`.
     *
     * Both are `array[column * 6 + component]`, angular first, a layout chosen so that the columns
     * are contiguous; pass `nullptr` for what is not needed.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param dq Tangent of `q`, `nv` values; needed for `jacobian_tangent`.
     * @param frame Frame index.
     * @param jacobian Output @f$6\times n_v@f$ Jacobian, or `nullptr`.
     * @param jacobian_tangent Output tangent of `jacobian`, same layout, or `nullptr`.
     * @param reference Reference frame of the Jacobian (local by default).
     */
    // clang-format on
    template <class T>
    void frame_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, int frame, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, &frame, 1);
        detail::target_jacobian_jvp(model, workspace, q, dq,
            detail::algorithm_core::JacobianFrameTarget { frame }, jacobian, jacobian_tangent,
            reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        int frame, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_jvp(
            model.view(), workspace, q, dq, frame, jacobian, jacobian_tangent, reference);
    }

    /** @brief Jacobians in `reference` and optional tangents of several frames in one support pass;
     * layout `array[(frame_index * nv + column) * 6 + component]`. */
    template <class T>
    void frame_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, const int* frames, int frame_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, frames, frame_count);
        detail::frames_jacobian_jvp(
            model, workspace, q, dq, frames, frame_count, jacobian, jacobian_tangent, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        const int* frames, int frame_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian_jvp(model.view(), workspace, q, dq, frames, frame_count, jacobian,
            jacobian_tangent, reference);
    }

    // clang-format off
    /**
     * @brief A body's Jacobian in `reference` and, optionally, its analytical tangent along `dq`,
     * with the layout of `frame_jacobian_jvp`. Only the body's ancestors are visited.
     */
    // clang-format on
    template <class T>
    void body_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, int body, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_body_target(model, body);
        detail::target_jacobian_jvp(model, workspace, q, dq,
            detail::algorithm_core::JacobianBodyTarget { body }, jacobian, jacobian_tangent,
            reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        int body, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_jvp(
            model.view(), workspace, q, dq, body, jacobian, jacobian_tangent, reference);
    }

    /** @brief Jacobians in `reference` and optional tangents of several bodies in one support pass;
     * layout `array[(body_index * nv + column) * 6 + component]`. */
    template <class T>
    void body_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, const int* bodies, int body_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_body_list(model, bodies, body_count);
        detail::bodies_jacobian_jvp(
            model, workspace, q, dq, bodies, body_count, jacobian, jacobian_tangent, reference);
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* dq,
        const int* bodies, int body_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian_jvp(model.view(), workspace, q, dq, bodies, body_count, jacobian,
            jacobian_tangent, reference);
    }

    // clang-format off
    /**
     * @brief Directional derivatives of `frame_kinematics` along `(dq, dv, da)`, with optional
     * primal outputs computed in the same support pass.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param dq Tangent of `q`, `nv` values. A pose's tangent is the frame's local twist `J(q) dq`.
     * @param dv Tangent of `v`, `nv` values; needed for the velocity and acceleration tangents.
     * @param da Tangent of `a`, `nv` values, or `nullptr` for zero.
     * @param frames The frames, `frame_count` indices.
     * @param frame_count Number of frames.
     * @param pose_tangent Output or `nullptr`: `pose_tangent[index * 6 + component]`, angular first.
     * @param velocity_tangent Output or `nullptr`: same layout, expressed in `reference`.
     * @param acceleration_tangent Output or `nullptr`: same layout, expressed in `reference`.
     * @param pose Optional primal output, layout of `frame_kinematics`.
     * @param velocity Optional primal output in `reference`, layout of `frame_kinematics`.
     * @param acceleration Optional primal output in `reference`, layout of `frame_kinematics`.
     * @param reference Axes of the velocities and accelerations (local by default).
     */
    // clang-format on
    template <class T>
    void frame_kinematics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, T* pose = nullptr, T* velocity = nullptr,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_jvp_impl<true>(model, workspace, jvp, q, v, a, dq, dv, da,
                frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                velocity, acceleration, reference);
        } else {
            detail::frame_kinematics_jvp_impl<false>(model, workspace, jvp, q, v, a, dq, dv, da,
                frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                velocity, acceleration, reference);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
        const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, T* pose = nullptr, T* velocity = nullptr,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        frame_kinematics_jvp(model.view(), workspace, jvp, q, v, a, dq, dv, da, frames, frame_count,
            pose_tangent, velocity_tangent, acceleration_tangent, pose, velocity, acceleration,
            reference);
    }

    /** @brief Multi-tangent JVP of `frame_kinematics` along `tangents.count` directions. */
    template <class T>
    void frame_kinematics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const TangentGroup<T>& tangents,
        const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
        T* acceleration_tangent, T* pose = nullptr, T* velocity = nullptr,
        T* acceleration = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        detail::require_tangent_count(tangents.count, "frame_kinematics_jvp");
        detail::check_frame_list(model, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_valid_reference_frame(reference);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        const int nv = model.nv;
        const std::size_t frame_stride = static_cast<std::size_t>(frame_count) * 6;
        const bool need_velocity = velocity != nullptr || acceleration != nullptr
            || velocity_tangent != nullptr || acceleration_tangent != nullptr;
        const bool need_acceleration = acceleration != nullptr || acceleration_tangent != nullptr;
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            const int support
                = detail::compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = detail::frame_kinematics_context<HasMimic>(model, workspace, v, a);
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            detail::algorithm_core::frame_kinematics_jvp_primal(context, frames, frame_count,
                workspace.frame_support.data(), support, need_velocity, need_acceleration, pose,
                velocity, acceleration, reference);
            for (int j = 0; j < tangents.count; ++j) {
                context.dq_input = tangents.dq_at(j, nv);
                context.dv_input = tangents.dv_at(j, nv);
                context.da_input = tangents.da_at(j, nv);
                detail::algorithm_core::frame_kinematics_jvp_tangent(context, frames, frame_count,
                    workspace.frame_support.data(), support,
                    pose_tangent ? pose_tangent + static_cast<std::size_t>(j) * frame_stride
                                 : nullptr,
                    velocity_tangent ? velocity_tangent + static_cast<std::size_t>(j) * frame_stride
                                     : nullptr,
                    acceleration_tangent
                        ? acceleration_tangent + static_cast<std::size_t>(j) * frame_stride
                        : nullptr,
                    reference);
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const TangentGroup<T>& tangents, const int* frames,
        int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent,
        T* pose = nullptr, T* velocity = nullptr, T* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        frame_kinematics_jvp(model.view(), workspace, jvp, q, v, a, tangents, frames, frame_count,
            pose_tangent, velocity_tangent, acceleration_tangent, pose, velocity, acceleration,
            reference);
    }

} // namespace articulus
