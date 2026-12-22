#pragma once

// clang-format off
/**
 * @file kinematics.hpp
 * @brief Scalar forward kinematics, body/frame motion, and pose APIs.
 *
 * Body and frame values are cached in the supplied `Workspace`. The cache
 * stores local quantities; `ReferenceFrame::LocalWorldAligned` changes only the returned
 * axes and preserves the target origin, while `ReferenceFrame::World` returns world axes at the
 * world origin.
 *
 * @details
 * The functions here split kinematics into separately callable passes so a
 * caller pays only for the scope it needs:
 *
 * | pass | computes | cost |
 * | --- | --- | --- |
 * | `forward_kinematics` | every body pose | @f$O(N_b)@f$ |
 * | `update_frames` | every registered frame pose (needs body poses) | @f$O(N_f)@f$ |
 * | `forward_velocities` / `forward_accelerations` | body spatial velocity / acceleration | @f$O(N_b)@f$ |
 * | `update_frame_velocities` / `update_frame_accelerations` | all frames' motion | @f$O(N_f)@f$ |
 * | `frame_velocity` / `frame_acceleration` | one frame (one fixed transform) | @f$O(1)@f$ |
 *
 * @frames
 * A pose @f${}^{P}T_C=({}^{P}R_C,{}^{P}t_C)@f$ maps child coordinates into parent
 * coordinates, @f${}^{P}x={}^{P}R_C\,{}^{C}x+{}^{P}t_C@f$; @f${}^{P}t_C@f$ is the child
 * origin expressed in the parent. Spatial vectors are angular-first,
 * @f$V=(\omega,v)@f$, with @f$v@f$ the velocity of the body-fixed point at the
 * frame origin. Motion transforms map the other way,
 * @f${}^{C}V={}^{C}X_P\,{}^{P}V@f$.
 *
 * @guide{math,Sections "Forward kinematics" and "Spatial vector algebra"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/detail/kinematics_context.hpp>
#include <articulus/spatial/reference.hpp>

namespace articulus
{
    namespace detail
    {

        template <bool HasMimic, class T>
        void compute_kinematics_impl(const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::forward_kinematics(context);
        }

        template <class T>
        void compute_kinematics(const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            if (model.nmimic > 0) {
                compute_kinematics_impl<true>(model, q, workspace);
            } else {
                compute_kinematics_impl<false>(model, q, workspace);
            }
        }

        // Compute only the transforms on the support path ending at body.
        // Target-specific algorithms use this when poses for unrelated
        // branches of the model tree are not needed.
        template <bool HasMimic, class T>
        void compute_kinematics_path_impl(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int body)
        {
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::forward_kinematics_path(context, body);
        }

        template <class T>
        void compute_kinematics_path(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace, int body)
        {
            if (model.nmimic > 0) {
                compute_kinematics_path_impl<true>(model, q, workspace, body);
            } else {
                compute_kinematics_path_impl<false>(model, q, workspace, body);
            }
        }

        // Dynamics only needs the local Xup transforms.  In particular, the
        // world poses are not consumed by RNEA or ABA, so do not populate that
        // separate FK cache on their hot path.
        template <bool HasMimic, class T>
        void compute_dynamics_kinematics_impl(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            KinematicsContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::compute_transforms(context);
        }

        template <class T>
        void compute_dynamics_kinematics(
            const ModelView<T>& model, const T* q, Workspace<T>& workspace)
        {
            if (model.nmimic > 0) {
                compute_dynamics_kinematics_impl<true>(model, q, workspace);
            } else {
                compute_dynamics_kinematics_impl<false>(model, q, workspace);
            }
        }

        template <class T>
        void compute_frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace)
        {
            KinematicsContext<T> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.frame_pose.data() };
            algorithm_core::update_frames(context);
        }

        template <bool HasMimic, class T>
        void compute_velocities_impl(const ModelView<T>& model, Workspace<T>& workspace, const T* v)
        {
            DynamicsContext<T, HasMimic> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::forward_velocities(context);
        }

        template <class T>
        void compute_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* v)
        {
            if (model.nmimic > 0) {
                compute_velocities_impl<true>(model, workspace, v);
            } else {
                compute_velocities_impl<false>(model, workspace, v);
            }
        }

        template <bool HasMimic, class T>
        void compute_accelerations_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const T* a, const SpatialMotion<T>& root_acceleration)
        {
            DynamicsContext<T, HasMimic> context { model, nullptr, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::forward_accelerations(context, root_acceleration);
        }

        template <class T>
        void compute_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* a,
            const SpatialMotion<T>& root_acceleration = SpatialMotion<T> { })
        {
            if (model.nmimic > 0) {
                compute_accelerations_impl<true>(model, workspace, a, root_acceleration);
            } else {
                compute_accelerations_impl<false>(model, workspace, a, root_acceleration);
            }
        }

        template <class T>
        SE3<T> frame_pose_in_world(
            const ModelView<T>& model, const Workspace<T>& workspace, int frame)
        {
            const FrameModelView<T>& descriptor = model.frames[frame];
            return workspace.pose[descriptor.parent_body] * descriptor.Xframe.to_pose();
        }

        // Compute one frame motion directly from the cached parent-body motion
        // (`body_motion` is workspace.v or workspace.a), expressed in `reference`.
        // This target-specific helper intentionally does not populate the
        // all-frame workspace arrays; callers that need every frame should use
        // compute_frame_velocities/compute_frame_accelerations instead. It takes
        // the frame descriptor rather than a model, so the owning-Model overloads
        // of this O(1) query do not pay for building a ModelView.
        template <class T>
        SpatialMotion<T> compute_frame_motion(const FrameModelView<T>& frame,
            const Workspace<T>& workspace, const std::vector<SpatialMotion<T>>& body_motion,
            ReferenceFrame reference)
        {
            const SpatialMotion<T> local
                = frame.Xframe.apply_motion(body_motion[frame.parent_body]);
            if (reference == ReferenceFrame::Local) {
                return local;
            }
            return articulus::express_motion(
                local, workspace.pose[frame.parent_body] * frame.Xframe.to_pose(), reference);
        }

        template <class T>
        void compute_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace)
        {
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::update_frame_velocities(context);
        }

        template <class T>
        void compute_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace)
        {
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data() };
            algorithm_core::update_frame_accelerations(context);
        }

        template <class T>
        void copy_body_velocities(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = articulus::express_motion(workspace.v[i], workspace.pose[i], reference);
            }
        }

        template <class T>
        void copy_frame_velocities(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = articulus::express_motion(
                    workspace.frame_v[i], frame_pose_in_world(model, workspace, i), reference);
            }
        }

        template <class T>
        void copy_body_accelerations(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = articulus::express_motion(workspace.a[i], workspace.pose[i], reference);
            }
        }

        template <class T>
        void copy_frame_accelerations(const ModelView<T>& model, const Workspace<T>& workspace,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = articulus::express_motion(
                    workspace.frame_a[i], frame_pose_in_world(model, workspace, i), reference);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute every body pose from a flat configuration.
     *
     * @param model Articulated model and coordinate layout.
     * @param workspace Reusable scratch paired with `model`.
     * @param q Configuration array of length `model.nq()`.
     * @param output Optional body-aligned pose output of length `num_bodies()`.
     *
     * @math
     * With the joint pose @f$g_i(q_i)@f$ (identity for a fixed joint) and the fixed
     * placement @f${}^{p(i)}T_i^{\mathrm{tree}}@f$ of the body frame at zero
     * configuration,
     * @f[
     *   {}^{p(i)}T_i(q_i)={}^{p(i)}T_i^{\mathrm{tree}}\,g_i(q_i),
     *   \qquad
     *   {}^{W}T_i={}^{W}T_{p(i)}\;{}^{p(i)}T_i(q_i),
     *   \qquad {}^{W}T_0=\mathbf 1 .
     * @f]
     * Examples: @f$g_{\mathrm{rev}}(q)=(\mathrm{Exp}(q\hat a),0)@f$,
     * @f$g_{\mathrm{pris}}(q)=(I,q\hat a)@f$, and for a group-valued joint (SO(3),
     * SE(2), SE(3)) the group element stored in `q`. The translation of
     * @f${}^{W}T_i@f$ is the origin of body @f$i@f$ in world coordinates.
     *
     * The same pass also fills the workspace's local motion transforms
     * @f${}^{i}X_{p(i)}=X^{J}(q_i)\,{}^{i'}X^{\mathrm{tree}}_{p(i)}@f$ (joint factor on
     * the left), which velocity, acceleration, Jacobian, and dynamics routines reuse.
     *
     * @impl
     * One increasing loop over bodies (the model guarantees parent index @f$<@f$ child
     * index), so no recursion or queue is needed. Common joint types compose the
     * fixed placement and joint rotation directly in spatial-transform form (an
     * axis-aligned revolute joint costs 12 products instead of a general
     * matrix product). The result is cached in `workspace.pose` and marks the
     * body-pose cache valid.
     *
     * @complexity @f$O(N_b)@f$.
     *
     * @hint
     * Pass `output = nullptr` to only fill the cache. If you need one target, the
     * `q`-overloads of the Jacobian and frame-velocity queries compute just the
     * support path (@f$O(L)@f$ for depth @f$L@f$) and are cheaper than a full pass.
     * `rnea`/`aba`/`crba` do **not** need this call: they build only the local
     * transforms they use.
     *
     * @see update_frames, forward_frame_kinematics
     */
    // clang-format on
    template <class T>
    void forward_kinematics(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        if (output != nullptr) {
            for (int i = 0; i < model.njoints; ++i) {
                output[i] = workspace.pose[i];
            }
        }
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_kinematics(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_kinematics(
        const Model<T>& model, Workspace<T>& workspace, const T* q, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_kinematics(model.view(), workspace, q, output);
    }

    // clang-format off
    /**
     * @brief Update registered frame poses from cached body poses.
     *
     * @param model Articulated model (owns the frame descriptors).
     * @param workspace Workspace whose body-pose cache is current.
     * @param output Optional frame-aligned pose output of length `num_frames()`.
     *
     * @math
     * For a frame @f$F@f$ rigidly attached to body @f$B@f$ with fixed placement
     * @f${}^{B}T_F@f$,
     * @f[ {}^{W}T_F={}^{W}T_B\;{}^{B}T_F . @f]
     *
     * @pre `forward_kinematics` was called for the current `q` (checked when
     *      per-call validation is enabled; throws `std::logic_error` otherwise).
     *
     * @impl One fixed pose composition per frame; no joint recursion and no body
     * pose recomputation.
     * @complexity @f$O(N_f)@f$.
     * @hint Registered frames are cheap: a frame adds no degree of freedom. Use them
     * for tool tips, sensors, and contact points instead of extra fixed bodies.
     */
    // clang-format on
    template <class T>
    void update_frames(const ModelView<T>& model, Workspace<T>& workspace, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, model.nframes);
#endif
        detail::compute_frame_kinematics(model, workspace);
        if (output != nullptr) {
            for (int i = 0; i < model.nframes; ++i) {
                output[i] = workspace.frame_pose[i];
            }
        }
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `update_frames(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void update_frames(const Model<T>& model, Workspace<T>& workspace, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frames(model.view(), workspace, output);
    }

    // clang-format off
    /**
     * @brief Compute body poses and then all registered frame poses.
     *
     * Convenience composition of `forward_kinematics` and `update_frames`; it is not
     * a different operation. Prefer the split form when frames are not needed or when
     * body poses are already cached.
     */
    // clang-format on
    template <class T>
    void forward_frame_kinematics(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_kinematics(model, workspace, q, body_output);
        update_frames(model, workspace, frame_output);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_frame_kinematics(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_frame_kinematics(const Model<T>& model, Workspace<T>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_kinematics(model.view(), workspace, q, body_output, frame_output);
    }

    // clang-format off
    /**
     * @brief Compute all body spatial velocities for `(q, v)`.
     *
     * @param model Articulated model.
     * @param workspace Scratch; local transforms and body velocities are cached in it.
     * @param q Configuration, length `nq`.
     * @param v Tangent (generalized velocity), length `nv`.
     * @param output Optional body-aligned output of length `num_bodies()`.
     * @param reference `Local` (body axes), `LocalWorldAligned` or `World` (see below).
     *
     * @math
     * With the joint motion subspace @f$S_i@f$ (@f$6\times d_i@f$, constant in the body
     * frame) and the local motion transform @f${}^{i}X_{p(i)}@f$,
     * @f[
     *   {}^{i}V_i={}^{i}X_{p(i)}\,{}^{p(i)}V_{p(i)}+S_iv_i,
     *   \qquad {}^{0}V_0=0 ,
     * @f]
     * and the velocity-product acceleration term (used by acceleration, RNEA, ABA)
     * @f[ {}^{i}c_i={}^{i}V_i\times(S_iv_i) . @f]
     * The linear part of @f$V_i@f$ is the velocity of the body-fixed point at the
     * body origin, expressed in the body axes.
     *
     * @frames
     * `ReferenceFrame::LocalWorldAligned` rotates both blocks to world axes,
     * @f$(\,{}^{W}R_i\omega,\;{}^{W}R_iv\,)@f$, but keeps the **body origin** as the
     * reference point. `ReferenceFrame::World` additionally moves the reference point to the
     * world origin, adding the lever-arm term @f${}^{W}t_i\times{}^{W}R_i\omega@f$ to the linear
     * block (@f${}^{W}t_i@f$ is the body origin in world coordinates).
     *
     * @impl One increasing loop; the cache always stores body-local values and
     * `reference` only affects the copy written to `output`.
     * @complexity @f$O(N_b)@f$.
     * @hint `c_i` must be computed from the *complete* body velocity, not the parent's;
     * this is why velocities and accelerations are separate passes.
     */
    // clang-format on
    template <class T>
    void forward_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::copy_body_velocities(model, workspace, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_velocities(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_velocities(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_velocities(model.view(), workspace, q, v, output, reference);
    }

    // clang-format off
    /**
     * @brief Propagate cached body velocities to all registered frames.
     *
     * @math @f[ {}^{F}V_F={}^{F}X_B\,{}^{B}V_B , @f]
     * where @f${}^{F}X_B@f$ is the fixed motion transform from the parent body to the
     * frame; it includes the origin shift, so this is **not** just a rotation of the
     * six-vector.
     *
     * @pre Body poses and velocities correspond to the current state.
     * @complexity @f$O(N_f)@f$.
     */
    // clang-format on
    template <class T>
    void update_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_body_velocities(workspace, model.nframes);
#endif
        detail::compute_frame_velocities(model, workspace);
        detail::copy_frame_velocities(model, workspace, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `update_frame_velocities(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void update_frame_velocities(const Model<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frame_velocities(model.view(), workspace, output, reference);
    }

    // clang-format off
    /**
     * @brief Read one frame velocity without populating the all-frame cache.
     *
     * @math @f${}^{F}V_F={}^{F}X_B\,{}^{B}V_B@f$ for the requested frame @f$F@f$ only.
     * @impl Uses the cached parent-body velocity and one fixed-frame transform.
     * @complexity @f$O(1)@f$ once body velocities are cached.
     * @hint For a controller that tracks a single end effector this is the right
     * call; `update_frame_velocities` visits every frame.
     */
    // clang-format on
    template <class T>
    SpatialMotion<T> frame_velocity(const ModelView<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame velocity index is out of range");
        }
        detail::require_body_velocities(workspace, 1);
#endif
        return detail::compute_frame_motion(model.frames[frame], workspace, workspace.v, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_velocity(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    SpatialMotion<T> frame_velocity(const Model<T>& model, const Workspace<T>& workspace, int frame,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        return frame_velocity(model.view(), workspace, frame, reference);
#else
        return detail::compute_frame_motion(
            model.frames()[frame], workspace, workspace.v, reference);
#endif
    }

    // clang-format off
    /**
     * @brief Compute body velocities and then all registered frame velocities.
     *
     * Convenience composition of `forward_velocities` and
     * `update_frame_velocities` (@f${}^{F}V_F={}^{F}X_B\,{}^{B}V_B@f$); use the
     * split form when only some of the results are needed.
     * @complexity @f$O(N_b+N_f)@f$.
     */
    // clang-format on
    template <class T>
    void forward_frame_velocities(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_velocities(model, workspace, q, v, body_output, reference);
        update_frame_velocities(model, workspace, frame_output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_frame_velocities(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_frame_velocities(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_velocities(
            model.view(), workspace, q, v, body_output, frame_output, reference);
    }

    // clang-format off
    /**
     * @brief Compute all body spatial accelerations for prescribed `(q, v, a)`.
     *
     * @math
     * @f[
     *   {}^{i}A_i={}^{i}X_{p(i)}\,{}^{p(i)}A_{p(i)}+S_ia_i+{}^{i}c_i,
     *   \qquad {}^{0}A_0=0 \ \text{(kinematics)} .
     * @f]
     * This is a kinematics operation, so the fixed root has zero acceleration.
     * RNEA and ABA instead use the gravity-offset root acceleration
     * @f${}^{0}A_0=(0,-g)@f$ so that gravity needs no separate force term.
     *
     * @par Spatial versus classical acceleration
     * @f$A_i@f$ is the time derivative of the spatial velocity in the moving body
     * frame. Its linear part is **not** the classical acceleration of the body-fixed
     * point: the classical acceleration is @f$a_{\mathrm{lin}}+\omega\times v_{\mathrm{lin}}@f$.
     *
     * @complexity @f$O(N_b)@f$.
     */
    // clang-format on
    template <class T>
    void forward_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        detail::compute_accelerations(model, workspace, a);
        workspace.mark_body_accelerations();
        detail::copy_body_accelerations(model, workspace, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_accelerations(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_accelerations(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_accelerations(model.view(), workspace, q, v, a, output, reference);
    }

    // clang-format off
    /**
     * @brief Propagate cached body accelerations to all registered frames.
     *
     * @math @f${}^{F}A_F={}^{F}X_B\,{}^{B}A_B@f$. The fixed frame transform includes
     * the shift from body origin to frame origin, so a frame acceleration cannot be
     * obtained by rotating the body acceleration alone.
     * @complexity @f$O(N_f)@f$.
     */
    // clang-format on
    template <class T>
    void update_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_body_accelerations(workspace, model.nframes);
#endif
        detail::compute_frame_accelerations(model, workspace);
        detail::copy_frame_accelerations(model, workspace, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `update_frame_accelerations(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void update_frame_accelerations(const Model<T>& model, Workspace<T>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        update_frame_accelerations(model.view(), workspace, output, reference);
    }

    // clang-format off
    /**
     * @brief Read one frame acceleration without populating the all-frame cache.
     *
     * @math @f${}^{F}A_F={}^{F}X_B\,{}^{B}A_B@f$ for one frame (spatial acceleration).
     * @complexity @f$O(1)@f$ once body accelerations are cached.
     */
    // clang-format on
    template <class T>
    SpatialMotion<T> frame_acceleration(const ModelView<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame acceleration index is out of range");
        }
        detail::require_body_accelerations(workspace, 1);
#endif
        return detail::compute_frame_motion(model.frames[frame], workspace, workspace.a, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_acceleration(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    SpatialMotion<T> frame_acceleration(const Model<T>& model, const Workspace<T>& workspace,
        int frame, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        return frame_acceleration(model.view(), workspace, frame, reference);
#else
        return detail::compute_frame_motion(
            model.frames()[frame], workspace, workspace.a, reference);
#endif
    }

    // clang-format off
    /**
     * @brief Compute body accelerations and then all registered frame accelerations.
     *
     * Convenience composition of `forward_accelerations` and
     * `update_frame_accelerations` (@f${}^{F}A_F={}^{F}X_B\,{}^{B}A_B@f$).
     * @complexity @f$O(N_b+N_f)@f$.
     */
    // clang-format on
    template <class T>
    void forward_frame_accelerations(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_accelerations(model, workspace, q, v, a, body_output, reference);
        update_frame_accelerations(model, workspace, frame_output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `forward_frame_accelerations(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void forward_frame_accelerations(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        forward_frame_accelerations(
            model.view(), workspace, q, v, a, body_output, frame_output, reference);
    }

} // namespace articulus
