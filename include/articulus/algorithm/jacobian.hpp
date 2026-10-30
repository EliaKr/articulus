#pragma once

// clang-format off
/**
 * @file jacobian.hpp
 * @brief Body, frame, and joint-local geometric Jacobians.
 *
 * Jacobians are @f$6\times n_v@f$, column-major, with angular rows first and linear
 * rows second: entry @f$(r,k)@f$ is `output[6 * k + r]`. Local/world selects axes;
 * the linear component remains at the target origin.
 *
 * @details
 * @math
 * For a target body or frame @f$T@f$ the geometric Jacobian maps generalized
 * velocity to the target's spatial velocity,
 * @f[ {}^{T}V_T=J_T(q)\,v . @f]
 * Only joints on the target's *support path* (root to target) contribute; the
 * columns of every other coordinate are exactly zero, and the output is dense
 * (unrelated columns are written as zeros so buffers can be reused). For a
 * coordinate @f$k@f$ of the joint body @f$j@f$ on the path,
 * @f[ {}^{T}J_{T,k}={}^{T}X_j\;{}^{j}S_k . @f]
 *
 * @frames
 * `ReferenceFrame::Local`: target axes and target origin. `ReferenceFrame::LocalWorldAligned`:
 * world axes, **target origin** (no world-origin shift),
 * @f[
 *   {}^{W}J_{T,k}=\begin{bmatrix}{}^{W}\omega_k\\[2pt]
 *     {}^{W}v_k+({}^{W}o_j-{}^{W}o_T)\times{}^{W}\omega_k\end{bmatrix},
 * @f]
 * where @f$({}^{W}\omega_k,{}^{W}v_k)@f$ is the joint column rotated to world axes and
 * @f$o_j,o_T@f$ are the joint-body and target origins. `ReferenceFrame::World`: world axes,
 * **world origin**; the column is the joint column rotated to world axes with the linear part
 * taken at the origin,
 * @f[ {}^{W}J_{k}=\begin{bmatrix}{}^{W}\omega_k\\[2pt]
 *   {}^{W}v_k+{}^{W}o_j\times{}^{W}\omega_k\end{bmatrix}, @f]
 * which does not depend on the target. Then
 * @f${}^{T}V_T=J_Tv@f$ holds in every mode provided the same origin and axes are
 * used for the velocity.
 *
 * @impl
 * The workspace-only overloads read cached body poses; the `q` overloads walk
 * the support path only (an iterative loop from target to root carrying a
 * running transform) and never touch unrelated branches.
 * `compute_jacobians` caches one world-expressed column block per joint so later
 * target queries only apply the target-origin shift.
 *
 * @complexity @f$O(L)@f$ per target for support-path depth @f$L@f$ (plus the
 * support-path kinematics for the `q` overloads); @f$O(N_b)@f$ for the cache.
 *
 * @hint
 * Validate a Jacobian against finite differences on the manifold, never by
 * subtracting quaternion coefficients:
 * @f$J_{:,k}\approx \mathrm{difference}(q,\mathrm{integrate}(q,e_k,h))/h@f$.
 *
 * @guide{math,Section "Geometric Jacobians"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/jacobian_context.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        ARTICULUS_FORCEINLINE void compute_joint_jacobians_impl(
            const ModelView<T>& model, Workspace<T>& workspace)
        {
            JacobianContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians() };
            algorithm_core::compute_joint_jacobians(context);
        }

        template <class T>
        ARTICULUS_FORCEINLINE void compute_joint_jacobians(
            const ModelView<T>& model, Workspace<T>& workspace)
        {
            if (model.nmimic > 0) {
                compute_joint_jacobians_impl<true>(model, workspace);
            } else {
                compute_joint_jacobians_impl<false>(model, workspace);
            }
        }

        // One target Jacobian. `q` may be null (poses already cached); `path_body >= 0`
        // first recomputes the transforms on that body's support path from `q`.
        template <bool HasMimic, class T>
        void compute_target_jacobian_impl(const ModelView<T>& model, Workspace<T>& workspace,
            const T* q, int path_body, int target_body, int target_frame, T* output,
            ReferenceFrame reference)
        {
            JacobianContext<T, HasMimic> context { model, q, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians() };
            if (path_body >= 0) {
                algorithm_core::forward_kinematics_path(context, path_body);
            }
            algorithm_core::compute_target_jacobian(
                context, target_body, target_frame, output, reference);
        }

        template <class T>
        void compute_target_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
            int path_body, int target_body, int target_frame, T* output, ReferenceFrame reference)
        {
            if (model.nmimic > 0) {
                compute_target_jacobian_impl<true>(
                    model, workspace, q, path_body, target_body, target_frame, output, reference);
            } else {
                compute_target_jacobian_impl<false>(
                    model, workspace, q, path_body, target_body, target_frame, output, reference);
            }
        }

    } // namespace detail

    // Compute and cache the world-expressed motion subspace of every joint.
    // Subsequent body/frame Jacobian queries transform only the requested
    // support path.
    // clang-format off
    /**
     * @brief Compute and cache one world-expressed subspace block per joint.
     *
     * Later body/frame queries assemble only the requested support path. The
     * workspace-only overload consumes body poses already computed by a
     * kinematics operation.
     *
     * @math Cached column of coordinate @f$k@f$ (joint body @f$j@f$):
     * @f${}^{W}s_k={}^{W}X_j\,{}^{j}S_k@f$ (world axes; linear part referenced to the
     * world origin, i.e. the Plücker column).
     * @complexity @f$O(N_b)@f$; repeated calls with a valid cache return immediately.
     * @hint Worth it when many targets are queried for the same `q` (e.g. every
     * foot of a legged robot); for a single target use `body_jacobian` directly.
     */
    // clang-format on
    template <class T> void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, 1);
#endif
        if (workspace.has_jacobians()) {
            return;
        }
        detail::compute_joint_jacobians(model, workspace);
        workspace.mark_jacobians();
    }

    template <class T> void compute_jacobians(const Model<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace);
    }

    // clang-format off
    /**
     * @brief Compute body poses for `q` and then the Jacobian cache.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     */
    // clang-format on
    template <class T>
    void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace, const T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        compute_jacobians(model, workspace);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `compute_jacobians(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void compute_jacobians(const Model<T>& model, Workspace<T>& workspace, const T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace, q);
    }

    // clang-format off
    /**
     * @brief Compute a body's geometric Jacobian from a cached or supplied configuration.
     *
     * @param model Articulated model.
     * @param workspace Scratch; must hold valid body poses for the overload without `q`.
     * @param body Target body index (`0` is the fixed universe; its Jacobian is zero).
     * @param output Dense @f$6\times n_v@f$ column-major output.
     * @param reference `Local` or `LocalWorldAligned` axes (target origin), or `World` (world axes
     * and world origin).
     *
     * The workspace-only overload requires valid body poses. The overload
     * receiving `q` computes the target support path and does not promise a
     * complete pose cache for unrelated branches.
     *
     * @math @f${}^{B}V_B=J_B(q)\,v@f$; see the file documentation for the column
     * formulas. A fixed joint on the path contributes no column.
     * @complexity @f$O(L)@f$ for support-path depth @f$L@f$.
     */
    // clang-format on
    template <class T>
    void body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_body_poses(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_target_jacobian(
            model, workspace, static_cast<const T*>(nullptr), -1, body, -1, output, reference);
    }

    // clang-format off
    /**
     * @overload
     * @brief Body Jacobian from a configuration: computes only the support path.
     *
     * Comparable to Pinocchio's `computeJointJacobian(q)`: the cost includes the
     * support-path forward kinematics, so it is the right call when no poses are cached.
     */
    // clang-format on
    template <class T>
    void body_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        if (body < 0 || body >= model.njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        workspace.invalidate_body_state();
        detail::compute_target_jacobian(model, workspace, q, body, body, -1, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `body_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, body, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `body_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, q, body, output, reference);
    }

    // clang-format off
    /**
     * @brief Compute a registered frame's geometric Jacobian.
     *
     * @math For a frame @f$F@f$ on body @f$B@f$ with fixed placement,
     * @f[ {}^{F}J_F={}^{F}X_B\,{}^{B}J_B , @f]
     * i.e. the body Jacobian carried to the frame origin by the fixed transform
     * (which includes the lever-arm shift). In `Local` and `LocalWorldAligned` mode the
     * reference point is the *frame* origin @f$o_F@f$, not the body origin.
     * @complexity @f$O(L)@f$ for support-path depth @f$L@f$ of the parent body.
     */
    // clang-format on
    template <class T>
    void frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_body_poses(workspace, 1);
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        detail::compute_target_jacobian(
            model, workspace, static_cast<const T*>(nullptr), -1, -1, frame, output, reference);
    }

    // clang-format off
    /**
     * @overload
     * @brief Frame Jacobian from a configuration: computes only the support path.
     */
    // clang-format on
    template <class T>
    void frame_jacobian(const ModelView<T>& model, Workspace<T>& workspace, const T* q, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        if (frame < 0 || frame >= model.nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        detail::require_buffer(output, static_cast<std::size_t>(6) * model.nv, "Jacobian output");
#endif
        workspace.invalidate_body_state();
        const int body = model.frames[frame].parent_body;
        detail::compute_target_jacobian(model, workspace, q, body, -1, frame, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian(const Model<T>& model, Workspace<T>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian(model.view(), workspace, frame, output, reference);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `frame_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void frame_jacobian(const Model<T>& model, Workspace<T>& workspace, const T* q, int frame,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian(model.view(), workspace, q, frame, output, reference);
    }

} // namespace articulus
