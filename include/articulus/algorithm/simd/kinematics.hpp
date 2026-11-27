#pragma once

// clang-format off
/** @file kinematics.hpp @brief Packed CPU SIMD kinematics and frame motion. */
// clang-format on

#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/spatial/reference.hpp>

namespace articulus::simd
{
    namespace detail
    {

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        template <class T, int Width>
        void validate_velocity_buffers(
            const Model<T>& model, const Workspace<T, Width>& workspace, const T* q, const T* v)
        {
            validate_fk_buffers(model, workspace, q);
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(model.nv()) * workspace.batch_size(), "v input");
        }

        template <class T, int Width>
        void validate_acceleration_buffers(const Model<T>& model,
            const Workspace<T, Width>& workspace, const T* q, const T* v, const T* a)
        {
            validate_velocity_buffers(model, workspace, q, v);
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(model.nv()) * workspace.batch_size(), "a input");
        }
#endif

        template <bool HasMimic, class T, int Width>
        void forward_kinematics_pass(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, SE3<T>* output)
        {
            const int batch_size = workspace.batch_size();
            const int bodies = model.num_bodies();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    const int base = packed_robot * Width;
                    PackBlock<T, Width> block { workspace.pack_block(worker), base, batch_size,
                        workspace.pack_block_end(worker) };
                    KinematicsContext<T, Width, HasMimic> context { model, workspace,
                        block.input(q, model.nq()), packed_robot };
                    block.attach(context);
                    articulus::detail::algorithm_core::forward_kinematics(context);
                    if (output == nullptr) {
                        return;
                    }
                    const int lanes = std::min(Width, batch_size - base);
                    for (int body = 0; body < bodies; ++body) {
                        const auto& packed
                            = workspace.pose_data()[workspace.body_index(body, packed_robot)];
                        Workspace<T, Width>::unpack_pose_lanes(
                            packed, lanes, [&](int lane, const SE3<T>& pose) {
                                output[static_cast<std::size_t>(base + lane) * bodies + body]
                                    = pose;
                            });
                    }
                });
        }

        template <bool HasMimic, class T, int Width>
        void compute_velocities_impl(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* v)
        {
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        workspace.batch_size(), workspace.pack_block_end(worker) };
                    detail::DynamicsContext<T, Width, HasMimic> context { model, workspace,
                        block.input(v, model.nv()), nullptr, packed_robot };
                    block.attach(context);
                    articulus::detail::algorithm_core::forward_velocities(context);
                });
        }

        template <class T, int Width>
        void compute_velocities(const Model<T>& model, Workspace<T, Width>& workspace, const T* v)
        {
            if (model.num_mimic_joints() > 0) {
                compute_velocities_impl<true>(model, workspace, v);
            } else {
                compute_velocities_impl<false>(model, workspace, v);
            }
        }

        template <bool HasMimic, class T, int Width>
        void compute_accelerations_impl(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* a)
        {
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        workspace.batch_size(), workspace.pack_block_end(worker) };
                    detail::DynamicsContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        block.input(a, model.nv()), packed_robot };
                    block.attach(context);
                    articulus::detail::algorithm_core::forward_accelerations(context);
                });
        }

        template <class T, int Width>
        void compute_accelerations(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* a)
        {
            if (model.num_mimic_joints() > 0) {
                compute_accelerations_impl<true>(model, workspace, a);
            } else {
                compute_accelerations_impl<false>(model, workspace, a);
            }
        }

        template <class T, int Width>
        void compute_frame_velocities(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot };
                articulus::detail::algorithm_core::update_frame_velocities(context);
            });
        }

        template <class T, int Width>
        void compute_frame_velocity(
            const Model<T>& model, Workspace<T, Width>& workspace, int frame)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot };
                articulus::detail::algorithm_core::update_frame_velocity(context, frame);
            });
        }

        template <class T, int Width>
        void compute_frame_accelerations(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot };
                articulus::detail::algorithm_core::update_frame_accelerations(context);
            });
        }

        template <class T, int Width>
        void compute_frame_acceleration(
            const Model<T>& model, Workspace<T, Width>& workspace, int frame)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot };
                articulus::detail::algorithm_core::update_frame_acceleration(context, frame);
            });
        }

        template <class T, int Width>
        void copy_body_motions(const Model<T>& model, const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, SpatialMotion<T>* output,
            ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            const int bodies = model.num_bodies();
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, batch_size - base);
                for (int body = 0; body < bodies; ++body) {
                    SpatialMotion<Pack<T, Width>> value
                        = motions[workspace.body_index(body, packed_robot)];
                    if (reference != ReferenceFrame::Local) {
                        value = articulus::express_motion(value,
                            workspace.pose_data()[workspace.body_index(body, packed_robot)],
                            reference);
                    }
                    Workspace<T, Width>::unpack_motion_lanes(
                        value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                            output[static_cast<std::size_t>(base + lane) * bodies + body] = motion;
                        });
                }
            });
        }

        template <class T, int Width>
        void copy_frame_motions(const Model<T>& model, const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, SpatialMotion<T>* output,
            ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            const int frames = model.num_frames();
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, batch_size - base);
                for (int frame = 0; frame < frames; ++frame) {
                    SpatialMotion<Pack<T, Width>> value
                        = motions[workspace.frame_index(frame, packed_robot)];
                    if (reference != ReferenceFrame::Local) {
                        const int body = model.frames()[frame].parent_body;
                        const auto& body_pose
                            = workspace.pose_data()[workspace.body_index(body, packed_robot)];
                        value = articulus::express_motion(
                            value, body_pose * workspace.frame_transform_data()[frame], reference);
                    }
                    Workspace<T, Width>::unpack_motion_lanes(
                        value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                            output[static_cast<std::size_t>(base + lane) * frames + frame] = motion;
                        });
                }
            });
        }

        template <class T, int Width>
        void copy_target_frame_motion(const Model<T>& model, const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, int frame, SpatialMotion<T>* output,
            ReferenceFrame reference)
        {
            if (output == nullptr) {
                return;
            }
            const int batch_size = workspace.batch_size();
            const int body
                = reference != ReferenceFrame::Local ? model.frames()[frame].parent_body : 0;
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, batch_size - base);
                SpatialMotion<Pack<T, Width>> value
                    = motions[workspace.frame_index(frame, packed_robot)];
                if (reference != ReferenceFrame::Local) {
                    const auto& body_pose
                        = workspace.pose_data()[workspace.body_index(body, packed_robot)];
                    value = articulus::express_motion(
                        value, body_pose * workspace.frame_transform_data()[frame], reference);
                }
                Workspace<T, Width>::unpack_motion_lanes(
                    value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                        output[base + lane] = motion;
                    });
            });
        }

    } // namespace detail

    // Compute body poses for every robot in the batch. Outputs are robot-major:
    // output[robot * num_bodies + body].
    template <class T, int Width = native_width_v<T>>
    void forward_kinematics(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_fk_buffers(model, workspace, q);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body pose output");
        }
#endif
        if (model.num_mimic_joints() > 0) {
            detail::forward_kinematics_pass<true>(model, workspace, q, output);
        } else {
            detail::forward_kinematics_pass<false>(model, workspace, q, output);
        }
        workspace.mark_body_poses();
    }

    // Update only registered frame poses from body poses already computed in
    // the same workspace. Outputs are robot-major: output[robot * num_frames + frame].
    template <class T, int Width = native_width_v<T>>
    void update_frames(
        const Model<T>& model, Workspace<T, Width>& workspace, SE3<T>* output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame pose output");
        }
        if (workspace.batch_size() > 0 && model.num_frames() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before updating frames");
        }
#endif
        const int batch_size = workspace.batch_size();
        const int packed_batch_size = workspace.packed_batch_size();
        workspace.parallel_for(packed_batch_size, [&](int packed_robot) {
            const int base = packed_robot * Width;
            detail::KinematicsContext<T, Width> context { model, workspace, nullptr, packed_robot };
            articulus::detail::algorithm_core::update_frames(context);
            if (output == nullptr) {
                return;
            }
            const int frames = model.num_frames();
            const int lanes = std::min(Width, batch_size - base);
            for (int frame = 0; frame < frames; ++frame) {
                const auto& packed
                    = workspace.frame_pose_data()[workspace.frame_index(frame, packed_robot)];
                Workspace<T, Width>::unpack_pose_lanes(
                    packed, lanes, [&](int lane, const SE3<T>& pose) {
                        output[static_cast<std::size_t>(base + lane) * frames + frame] = pose;
                    });
            }
        });
        workspace.mark_frame_poses();
    }

    // Compute body and frame poses using the same SIMD workspace.
    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_kinematics(model, workspace, q, body_output);
        update_frames(model, workspace, frame_output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_kinematics(const Model<T>& model, Batch<T, Width>& batch, SE3<T>* output = nullptr)
    {
        forward_kinematics(model, batch.workspace(), batch.q_data(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frames(const Model<T>& model, Batch<T, Width>& batch, SE3<T>* output = nullptr)
    {
        update_frames(model, batch.workspace(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, Batch<T, Width>& batch,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_frame_kinematics(
            model, batch.workspace(), batch.q_data(), body_output, frame_output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_kinematics(
        const Model<T>& model, BatchView<T, Width>& batch, SE3<T>* output = nullptr)
    {
        forward_kinematics(model, batch.workspace(), batch.q_data(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frames(const Model<T>& model, BatchView<T, Width>& batch, SE3<T>* output = nullptr)
    {
        update_frames(model, batch.workspace(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, BatchView<T, Width>& batch,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_frame_kinematics(
            model, batch.workspace(), batch.q_data(), body_output, frame_output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_velocities(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_velocity_buffers(model, workspace, q, v);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body velocity output");
        }
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::copy_body_motions(model, workspace, workspace.v_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_velocities(const Model<T>& model, Workspace<T, Width>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame velocity output");
        }
        if (workspace.batch_size() > 0 && model.num_frames() > 0
            && !workspace.has_body_velocities()) {
            throw std::logic_error(
                "Body velocities must be computed before updating frame velocities");
        }
#endif
        detail::compute_frame_velocities(model, workspace);
        workspace.mark_frame_velocities();
        detail::copy_frame_motions(model, workspace, workspace.frame_v_data(), output, reference);
    }

    // Compute one selected frame from the cached body velocities. This does
    // not touch unrelated frame entries.
    template <class T, int Width = native_width_v<T>>
    void frame_velocity(const Model<T>& model, Workspace<T, Width>& workspace, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame velocity index is out of range");
        }
        if (output != nullptr) {
            articulus::detail::require_buffer(
                output, static_cast<std::size_t>(workspace.batch_size()), "frame velocity output");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error(
                "Body velocities must be computed before a target frame velocity");
        }
#endif
        detail::compute_frame_velocity(model, workspace, frame);
        detail::copy_target_frame_motion(
            model, workspace, workspace.frame_v_data(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_velocities(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_velocities(model, workspace, q, v, body_output, reference);
        update_frame_velocities(model, workspace, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_accelerations(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, SpatialMotion<T>* output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_acceleration_buffers(model, workspace, q, v, a);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body acceleration output");
        }
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        detail::compute_accelerations(model, workspace, a);
        workspace.mark_body_accelerations();
        detail::copy_body_motions(model, workspace, workspace.a_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_accelerations(const Model<T>& model, Workspace<T, Width>& workspace,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame acceleration output");
        }
        if (workspace.batch_size() > 0 && model.num_frames() > 0
            && !workspace.has_body_accelerations()) {
            throw std::logic_error(
                "Body accelerations must be computed before updating frame accelerations");
        }
#endif
        detail::compute_frame_accelerations(model, workspace);
        workspace.mark_frame_accelerations();
        detail::copy_frame_motions(model, workspace, workspace.frame_a_data(), output, reference);
    }

    // Compute one selected frame from the cached body accelerations. This does
    // not touch unrelated frame entries.
    template <class T, int Width = native_width_v<T>>
    void frame_acceleration(const Model<T>& model, Workspace<T, Width>& workspace, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_workspace(model, workspace);
        if (frame < 0 || frame >= model.num_frames()) {
            throw std::out_of_range("Articulus SIMD frame acceleration index is out of range");
        }
        if (output != nullptr) {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(workspace.batch_size()), "frame acceleration output");
        }
        if (workspace.batch_size() > 0 && !workspace.has_body_accelerations()) {
            throw std::logic_error(
                "Body accelerations must be computed before a target frame acceleration");
        }
#endif
        detail::compute_frame_acceleration(model, workspace, frame);
        detail::copy_target_frame_motion(
            model, workspace, workspace.frame_a_data(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_accelerations(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_accelerations(model, workspace, q, v, a, body_output, reference);
        update_frame_accelerations(model, workspace, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_velocities(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_velocities(
            model, batch.workspace(), batch.q_data(), batch.v_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_velocities(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        update_frame_velocities(model, batch.workspace(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_velocities(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* body_output = nullptr, SpatialMotion<T>* frame_output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_frame_velocities(model, batch.workspace(), batch.q_data(), batch.v_data(),
            body_output, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_accelerations(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_accelerations(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_accelerations(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        update_frame_accelerations(model, batch.workspace(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_accelerations(const Model<T>& model, Batch<T, Width>& batch,
        SpatialMotion<T>* body_output = nullptr, SpatialMotion<T>* frame_output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_frame_accelerations(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), body_output, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_velocities(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_velocities(
            model, batch.workspace(), batch.q_data(), batch.v_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_velocities(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        update_frame_velocities(model, batch.workspace(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_velocities(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* body_output = nullptr, SpatialMotion<T>* frame_output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_frame_velocities(model, batch.workspace(), batch.q_data(), batch.v_data(),
            body_output, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_accelerations(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_accelerations(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frame_accelerations(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        update_frame_accelerations(model, batch.workspace(), output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_accelerations(const Model<T>& model, BatchView<T, Width>& batch,
        SpatialMotion<T>* body_output = nullptr, SpatialMotion<T>* frame_output = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        forward_frame_accelerations(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), body_output, frame_output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_velocity(const Model<T>& model, Batch<T, Width>& batch, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity(model, batch.workspace(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_velocity(const Model<T>& model, BatchView<T, Width>& batch, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_velocity(model, batch.workspace(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_acceleration(const Model<T>& model, Batch<T, Width>& batch, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration(model, batch.workspace(), frame, output, reference);
    }

    template <class T, int Width = native_width_v<T>>
    void frame_acceleration(const Model<T>& model, BatchView<T, Width>& batch, int frame,
        SpatialMotion<T>* output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
        frame_acceleration(model, batch.workspace(), frame, output, reference);
    }

} // namespace articulus::simd
