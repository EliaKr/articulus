#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/jacobian_context.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus
{

    // Compute and cache the world-expressed motion subspace of every joint.
    // Subsequent body/frame Jacobian queries transform only the requested
    // support path.
    template <class T> void compute_jacobians(const ModelView<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, 1);
#endif
        if (workspace.has_jacobians()) {
            return;
        }
        detail::JacobianContext<T> context { model, nullptr, workspace.Xup.data(),
            workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians() };
        detail::algorithm_core::compute_joint_jacobians(context);
        workspace.mark_jacobians();
    }

    template <class T> void compute_jacobians(const Model<T>& model, Workspace<T>& workspace)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace);
    }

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

    template <class T>
    void compute_jacobians(const Model<T>& model, Workspace<T>& workspace, const T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        compute_jacobians(model.view(), workspace, q);
    }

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
        detail::JacobianContext<T> context { model, nullptr, workspace.Xup.data(),
            workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians() };
        detail::algorithm_core::compute_target_jacobian(context, body, -1, output, reference);
    }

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
        detail::JacobianContext<T> context { model, q, workspace.Xup.data(), workspace.pose.data(),
            workspace.joint_jacobian.data(), workspace.has_jacobians() };
        detail::algorithm_core::forward_kinematics_path(context, body);
        detail::algorithm_core::compute_target_jacobian(context, body, -1, output, reference);
    }

    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, int body, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, body, output, reference);
    }

    template <class T>
    void body_jacobian(const Model<T>& model, Workspace<T>& workspace, const T* q, int body,
        T* output, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        body_jacobian(model.view(), workspace, q, body, output, reference);
    }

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
        detail::JacobianContext<T> context { model, nullptr, workspace.Xup.data(),
            workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians() };
        detail::algorithm_core::compute_target_jacobian(context, -1, frame, output, reference);
    }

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
        detail::JacobianContext<T> context { model, q, workspace.Xup.data(), workspace.pose.data(),
            workspace.joint_jacobian.data(), workspace.has_jacobians() };
        detail::algorithm_core::forward_kinematics_path(context, body);
        detail::algorithm_core::compute_target_jacobian(context, -1, frame, output, reference);
    }

    template <class T>
    void frame_jacobian(const Model<T>& model, Workspace<T>& workspace, int frame, T* output,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        frame_jacobian(model.view(), workspace, frame, output, reference);
    }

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
