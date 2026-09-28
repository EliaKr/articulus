#pragma once

// clang-format off
/**
 * @file jacobian.hpp
 * @brief Packed CPU SIMD body/frame geometric Jacobians.
 *
 * @details
 * @math
 * Same equations as the scalar Jacobians (`articulus::body_jacobian`), evaluated on `Width`
 * independent robots per pack. For a target body or frame @f$T@f$,
 * @f[ {}^{T}V_T=J_T(q)\,v, \qquad {}^{T}J_{T,k}={}^{T}X_j\;{}^{j}S_k @f]
 * for a coordinate @f$k@f$ of the joint body @f$j@f$ on the target's support path; columns off
 * the support path are zero.
 *
 * @frames
 * `ReferenceFrame::Local`, `LocalWorldAligned`, and `World` have the same meaning as the
 * scalar Jacobians (see `articulus::body_jacobian`'s `@frames`).
 *
 * @impl
 * The `Workspace`-only overloads read cached body poses; the `q` overloads walk each robot's
 * support path only and never touch unrelated branches. `compute_jacobians` caches one
 * world-expressed column block per joint per robot so later target queries only apply the
 * target-origin shift. `Batch`/`BatchView` overloads reuse cached body poses when available and
 * otherwise compute the support-path kinematics from the batch's resident `q`.
 *
 * @complexity @f$O(L)@f$ per target for support-path depth @f$L@f$ (plus the support-path
 * kinematics for the `q` overloads); @f$O(N_b)@f$ for the cache. Each robot's work runs
 * independently across packed lanes.
 *
 * @layout Column-major, environment-fastest: `output[(6 * column + row) * batch_size + robot]`.
 *
 * @failure An unknown `ReferenceFrame` or out-of-range body/frame index throws
 * `std::invalid_argument`/`std::out_of_range` when `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on;
 * with it off, an invalid index is a violated precondition (undefined behavior).
 *
 * @see articulus::body_jacobian
 */
// clang-format on

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/simd/detail/jacobian_context.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus::simd
{
    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void compute_target_jacobian_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int target_body, int target_frame, T* output, ReferenceFrame reference,
            bool prepare_path)
        {
            const int body
                = target_frame >= 0 ? model.frames()[target_frame].parent_body : target_body;
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                JacobianContext<T, Width, HasMimic> context { model, workspace, q, packed_robot };
                if (prepare_path) {
                    articulus::detail::algorithm_core::forward_kinematics_path(context, body);
                }
                articulus::detail::algorithm_core::compute_target_jacobian(
                    context, target_body, target_frame, output, reference);
            });
        }

        template <class T, int Width>
        void compute_target_jacobian(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, int target_body, int target_frame, T* output, ReferenceFrame reference,
            bool prepare_path)
        {
            if (model.num_mimic_joints() > 0) {
                compute_target_jacobian_impl<true>(model, workspace, q, target_body, target_frame,
                    output, reference, prepare_path);
            } else {
                compute_target_jacobian_impl<false>(model, workspace, q, target_body, target_frame,
                    output, reference, prepare_path);
            }
        }

        template <bool HasMimic, class T, int Width>
        void compute_joint_jacobians_impl(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                JacobianContext<T, Width, HasMimic> context { model, workspace, nullptr,
                    packed_robot };
                articulus::detail::algorithm_core::compute_joint_jacobians(context);
            });
        }

        template <class T, int Width>
        void compute_joint_jacobians(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            if (model.num_mimic_joints() > 0) {
                compute_joint_jacobians_impl<true>(model, workspace);
            } else {
                compute_joint_jacobians_impl<false>(model, workspace);
            }
        }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        template <class T, int Width>
        void validate_jacobian_buffers(
            const Model<T>& model, const Workspace<T, Width>& workspace, const T* output)
        {
            validate_workspace(model, workspace);
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(),
                "Jacobian output");
        }

        template <class T, int Width>
        void validate_target_jacobian(const Model<T>& model, const Workspace<T, Width>& workspace,
            int target_body, int target_frame, const T* output, ReferenceFrame reference)
        {
            articulus::detail::require_valid_reference_frame(reference);
            validate_jacobian_buffers(model, workspace, output);
            if (target_frame >= 0) {
                if (target_frame >= model.num_frames()) {
                    throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
                }
            } else if (target_body < 0 || target_body >= model.num_bodies()) {
                throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
            }
        }
#endif

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute and cache one world-expressed motion-subspace block per joint, for every
     * robot, from body poses already in the workspace.
     * @impl A subsequent target-only `body_jacobian`/`frame_jacobian` query transforms only the
     * requested support path. A no-op if the cache is already valid.
     * @complexity @f$O(N_b)@f$ per robot.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Workspace<T, Width>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before Jacobians");
        }
#endif
        if (workspace.has_jacobians()) {
            return;
        }
        detail::compute_joint_jacobians(model, workspace);
        workspace.mark_jacobians();
    }

    // clang-format off
    /** @brief `compute_jacobians`, computing body poses from `q` first. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Workspace<T, Width>& workspace, const T* q)
    {
        forward_kinematics(model, workspace, q);
        compute_jacobians(model, workspace);
    }

    // clang-format off
    /** @brief `compute_jacobians` over a `Batch`'s resident `q` and workspace. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, Batch<T, Width>& batch)
    {
        if (!batch.workspace().has_body_poses()) {
            forward_kinematics(model, batch.workspace(), batch.q_data());
        }
        compute_jacobians(model, batch.workspace());
    }

    // clang-format off
    /** @brief `compute_jacobians` over a `BatchView`'s referenced `q` and workspace. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void compute_jacobians(const Model<T>& model, BatchView<T, Width>& batch)
    {
        if (!batch.workspace().has_body_poses()) {
            forward_kinematics(model, batch.workspace(), batch.q_data());
        }
        compute_jacobians(model, batch.workspace());
    }

    // clang-format off
    /**
     * @brief Body Jacobian of `body`, from body poses already in the workspace.
     * @layout See the file-level `@layout`.
     * @failure See the file-level `@failure`; additionally throws `std::logic_error` when body
     * poses have not been computed.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_jacobian_buffers(model, workspace, output);
        if (body < 0 || body >= model.num_bodies()) {
            throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before a Jacobian");
        }
#endif
        detail::compute_target_jacobian(
            model, workspace, static_cast<const T*>(nullptr), body, -1, output, reference, false);
    }

    // clang-format off
    /**
     * @brief Body Jacobian of `body`, computing the support-path kinematics from `q` first.
     * @impl Walks only `body`'s support path; does not populate a complete body-pose cache.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_fk_buffers(model, workspace, q);
        if (body < 0 || body >= model.num_bodies()) {
            throw std::out_of_range("Articulus SIMD body Jacobian index is out of range");
        }
        articulus::detail::require_buffer(output,
            static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(), "Jacobian output");
#endif
        workspace.invalidate_body_state();
        detail::compute_target_jacobian(model, workspace, q, body, -1, output, reference, true);
    }

    // clang-format off
    /**
     * @brief Frame Jacobian of `frame`, from body poses already in the workspace.
     * @layout See the file-level `@layout`.
     * @failure See the file-level `@failure`; additionally throws `std::logic_error` when body
     * poses have not been computed.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_jacobian_buffers(model, workspace, output);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before a Jacobian");
        }
#endif
        detail::compute_target_jacobian(
            model, workspace, static_cast<const T*>(nullptr), -1, frame, output, reference, false);
    }

    // clang-format off
    /**
     * @brief Frame Jacobian of `frame`, computing the support-path kinematics from `q` first.
     * @impl Walks only `frame`'s parent body's support path.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        int frame, T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_fk_buffers(model, workspace, q);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame Jacobian index is out of range");
        }
        articulus::detail::require_buffer(output,
            static_cast<std::size_t>(6) * model.nv() * workspace.batch_size(), "Jacobian output");
#endif
        workspace.invalidate_body_state();
        detail::compute_target_jacobian(model, workspace, q, -1, frame, output, reference, true);
    }

    // clang-format off
    /**
     * @brief Body Jacobian of `body` for every robot in `batch`, into a caller-owned buffer.
     * @impl Reuses `batch`'s cached body poses when available, otherwise computes the
     * support-path kinematics from the batch's resident `q`.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Batch<T, Width>& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(model, batch.workspace(), body, -1, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), body, -1, output, reference, true);
            return;
        }
        body_jacobian(model, batch.workspace(), body, output, reference);
    }

    // clang-format off
    /** @brief Frame Jacobian of `frame` for every robot in `batch`, into a caller-owned buffer;
     * see the `body_jacobian` `Batch` overload above for caching/layout behavior. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Batch<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), -1, frame, output, reference, true);
            return;
        }
        frame_jacobian(model, batch.workspace(), frame, output, reference);
    }

    // clang-format off
    /**
     * @brief Body Jacobian of `body` for every robot in `batch`, written into and cached on the
     * batch itself instead of a caller-owned buffer; retrieve it with `Batch::download_jacobian`.
     * @layout See the file-level `@layout`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(
        const Model<T>& model, Batch<T, Width>& batch, int body, ReferenceFrame reference)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), body, -1, batch.jacobian_.data(), reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(model, batch.workspace(), batch.q_data(), body, -1,
                batch.jacobian_.data(), reference, true);
        } else {
            body_jacobian(model, batch.workspace(), body, batch.jacobian_.data(), reference);
        }
        batch.mark_jacobian();
    }

    // clang-format off
    /** @brief `body_jacobian(model, batch, body, ReferenceFrame::Local)`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, Batch<T, Width>& batch, int body)
    {
        body_jacobian(model, batch, body, ReferenceFrame::Local);
    }

    // clang-format off
    /** @brief Frame Jacobian of `frame` for every robot in `batch`, cached on the batch; see the
     * `body_jacobian` overload above for the caching behavior. Retrieve with
     * `Batch::download_jacobian`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(
        const Model<T>& model, Batch<T, Width>& batch, int frame, ReferenceFrame reference)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, batch.jacobian_.data(), reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(model, batch.workspace(), batch.q_data(), -1, frame,
                batch.jacobian_.data(), reference, true);
        } else {
            frame_jacobian(model, batch.workspace(), frame, batch.jacobian_.data(), reference);
        }
        batch.mark_jacobian();
    }

    // clang-format off
    /** @brief `frame_jacobian(model, batch, frame, ReferenceFrame::Local)`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, Batch<T, Width>& batch, int frame)
    {
        frame_jacobian(model, batch, frame, ReferenceFrame::Local);
    }

    // clang-format off
    /**
     * @brief Body Jacobian of `body` for every robot referenced by `batch`, into a caller-owned
     * buffer; same caching/layout behavior as the `Batch` overload above.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void body_jacobian(const Model<T>& model, BatchView<T, Width>& batch, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(model, batch.workspace(), body, -1, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), body, -1, output, reference, true);
            return;
        }
        body_jacobian(model, batch.workspace(), body, output, reference);
    }

    // clang-format off
    /**
     * @brief Frame Jacobian of `frame` for every robot referenced by `batch`, into a
     * caller-owned buffer; same caching/layout behavior as the `Batch` overload above.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian(const Model<T>& model, BatchView<T, Width>& batch, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (!batch.workspace().has_body_poses()) {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_target_jacobian(
                model, batch.workspace(), -1, frame, output, reference);
            articulus::detail::require_buffer(batch.q_data(),
                static_cast<std::size_t>(model.nq()) * batch.workspace().batch_size(), "q input");
#endif
            detail::compute_target_jacobian(
                model, batch.workspace(), batch.q_data(), -1, frame, output, reference, true);
            return;
        }
        frame_jacobian(model, batch.workspace(), frame, output, reference);
    }

} // namespace articulus::simd
