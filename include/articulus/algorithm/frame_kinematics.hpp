#pragma once

/**
 * @file frame_kinematics.hpp
 * @brief The poses, velocities and accelerations of some frames; their JVPs and VJPs, and those of
 * frame and body Jacobians, are in `frame_kinematics_jvp.hpp` and `frame_kinematics_vjp.hpp`.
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
            if (frame_count < 0) {
                throw std::invalid_argument("Articulus frame count must be non-negative");
            }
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
            T* acceleration, ReferenceFrame reference)
        {
            const int support
                = compute_frame_support<HasMimic>(model, q, workspace, frames, frame_count);
            auto context = frame_kinematics_context<HasMimic>(model, workspace, v, a);
            algorithm_core::frame_kinematics(context, frames, frame_count,
                workspace.frame_support.data(), support, pose, velocity, acceleration, reference);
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

        template <class T>
        void check_body_list(const ModelView<T>& model, const int* bodies, int body_count)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (body_count < 0) {
                throw std::invalid_argument("Articulus body count must be non-negative");
            }
            for (int index = 0; index < body_count; ++index) {
                if (bodies == nullptr || bodies[index] < 0 || bodies[index] >= model.njoints) {
                    throw std::out_of_range("Articulus body index is out of range");
                }
            }
#else
            (void)model;
            (void)bodies;
            (void)body_count;
#endif
        }

        template <bool HasMimic, class T>
        int compute_body_support(const ModelView<T>& model, const T* q, Workspace<T>& workspace,
            const int* bodies, int body_count)
        {
            workspace.invalidate_body_state();
            const int count = algorithm_core::build_body_support(
                bodies, body_count, model.njoints, [&](int body) { return model.parent[body]; },
                workspace.frame_support.data());
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::compute_support_transforms(
                context, workspace.frame_support.data(), count);
            return count;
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

    } // namespace detail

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
     * @param acceleration Output or `nullptr`: same layout, without gravity. Note that for
     * `LocalWorldAligned` and `World` this is the **spatial** acceleration expressed in the
     * requested frame (not the time derivative of the returned velocity, whose linear part
     * differs by @f$\omega\times v@f$; for the classical acceleration use
     * @f$J a + \dot J v@f$ via `frame_jacobian_time_derivative` or `center_of_mass`).
     * @param reference The motions' frame: `Local` (the frame's axes), `LocalWorldAligned` or
     * `World` (see `express_motion`).
     * @throws std::out_of_range When validation is on and a frame is not in the model.
     */
    // clang-format on
    template <class T>
    void frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, const int* frames, int frame_count, T* pose, T* velocity,
        T* acceleration, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_valid_reference_frame(reference);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        if (velocity != nullptr || acceleration != nullptr) {
            detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        }
        if (acceleration != nullptr) {
            detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        }
#endif
        detail::check_frame_list(model, frames, frame_count);
        if (model.nmimic > 0) {
            detail::frame_kinematics_impl<true>(model, workspace, q, v, a, frames, frame_count,
                pose, velocity, acceleration, reference);
        } else {
            detail::frame_kinematics_impl<false>(model, workspace, q, v, a, frames, frame_count,
                pose, velocity, acceleration, reference);
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void frame_kinematics(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, const int* frames, int frame_count, T* pose, T* velocity, T* acceleration,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_kinematics(model.view(), workspace, q, v, a, frames, frame_count, pose, velocity,
            acceleration, reference);
    }

} // namespace articulus
