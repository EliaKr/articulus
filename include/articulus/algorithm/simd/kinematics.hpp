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

        template <class T, int Width>
        void unpack_body_poses_pack(const Model<T>& model, const Workspace<T, Width>& workspace,
            int packed_robot, int base, int lanes, SE3<T>* output)
        {
            const int bodies = model.num_bodies();
            for (int body = 0; body < bodies; ++body) {
                const auto& packed
                    = workspace.pose_data()[workspace.body_index(body, packed_robot)];
                Workspace<T, Width>::unpack_pose_lanes(
                    packed, lanes, [&](int lane, const SE3<T>& pose) {
                        output[static_cast<std::size_t>(base + lane) * bodies + body] = pose;
                    });
            }
        }

        template <class T, int Width>
        void unpack_frame_poses_pack(const Model<T>& model, const Workspace<T, Width>& workspace,
            int packed_robot, int base, int lanes, SE3<T>* output)
        {
            const int frames = model.num_frames();
            for (int frame = 0; frame < frames; ++frame) {
                const auto& packed
                    = workspace.frame_pose_data()[workspace.frame_index(frame, packed_robot)];
                Workspace<T, Width>::unpack_pose_lanes(
                    packed, lanes, [&](int lane, const SE3<T>& pose) {
                        output[static_cast<std::size_t>(base + lane) * frames + frame] = pose;
                    });
            }
        }

        template <class T, int Width>
        void unpack_body_motions_pack(const Model<T>& model, const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, int packed_robot, int base, int lanes,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            const int bodies = model.num_bodies();
            for (int body = 0; body < bodies; ++body) {
                SpatialMotion<Pack<T, Width>> value
                    = motions[workspace.body_index(body, packed_robot)];
                if (reference != ReferenceFrame::Local) {
                    value = articulus::express_motion(value,
                        workspace.pose_data()[workspace.body_index(body, packed_robot)], reference);
                }
                Workspace<T, Width>::unpack_motion_lanes(
                    value, lanes, [&](int lane, const SpatialMotion<T>& motion) {
                        output[static_cast<std::size_t>(base + lane) * bodies + body] = motion;
                    });
            }
        }

        template <class T, int Width>
        void unpack_frame_motions_pack(const Model<T>& model, const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, int packed_robot, int base, int lanes,
            SpatialMotion<T>* output, ReferenceFrame reference)
        {
            const int frames = model.num_frames();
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
        }

        template <class T, int Width>
        void unpack_target_frame_motion_pack(const Workspace<T, Width>& workspace,
            const SpatialMotion<Pack<T, Width>>* motions, int frame, int parent_body,
            int packed_robot, int base, int lanes, SpatialMotion<T>* output,
            ReferenceFrame reference)
        {
            SpatialMotion<Pack<T, Width>> value
                = motions[workspace.frame_index(frame, packed_robot)];
            if (reference != ReferenceFrame::Local) {
                const auto& body_pose
                    = workspace.pose_data()[workspace.body_index(parent_body, packed_robot)];
                value = articulus::express_motion(
                    value, body_pose * workspace.frame_transform_data()[frame], reference);
            }
            Workspace<T, Width>::unpack_motion_lanes(value, lanes,
                [&](int lane, const SpatialMotion<T>& motion) { output[base + lane] = motion; });
        }

        template <bool HasMimic, bool WithFrames, class T, int Width>
        void forward_kinematics_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, SE3<T>* body_output, SE3<T>* frame_output = nullptr)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    const int base = packed_robot * Width;
                    const int lanes = std::min(Width, batch_size - base);
                    PackBlock<T, Width> block { workspace.pack_block(worker), base, batch_size,
                        workspace.pack_block_end(worker) };
                    KinematicsContext<T, Width, HasMimic> context { model, workspace,
                        block.input(q, model.nq()), packed_robot };
                    block.attach(context);
                    articulus::detail::algorithm_core::forward_kinematics(context);
                    if (body_output != nullptr) {
                        unpack_body_poses_pack(
                            model, workspace, packed_robot, base, lanes, body_output);
                    }
                    if constexpr (WithFrames) {
                        articulus::detail::algorithm_core::update_frames(context);
                        if (frame_output != nullptr) {
                            unpack_frame_poses_pack(
                                model, workspace, packed_robot, base, lanes, frame_output);
                        }
                    } else {
                        (void)frame_output;
                    }
                });
        }

        template <bool HasMimic, bool WithFrames, class T, int Width>
        void forward_velocities_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, SpatialMotion<T>* body_output, SpatialMotion<T>* frame_output,
            ReferenceFrame reference)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    const int base = packed_robot * Width;
                    const int lanes = std::min(Width, batch_size - base);
                    PackBlock<T, Width> block { workspace.pack_block(worker), base, batch_size,
                        workspace.pack_block_end(worker) };
                    const auto* q_packed = block.input(q, model.nq());
                    const auto* v_packed = block.input(v, model.nv());
                    KinematicsContext<T, Width, HasMimic> kinematics { model, workspace, q_packed,
                        packed_robot };
                    block.attach(kinematics);
                    articulus::detail::algorithm_core::forward_kinematics(kinematics);
                    DynamicsContext<T, Width, HasMimic> dynamics { model, workspace, v_packed,
                        nullptr, packed_robot };
                    block.attach(dynamics);
                    articulus::detail::algorithm_core::forward_velocities(dynamics);
                    if (body_output != nullptr) {
                        unpack_body_motions_pack(model, workspace, workspace.v_data(), packed_robot,
                            base, lanes, body_output, reference);
                    }
                    if constexpr (WithFrames) {
                        articulus::detail::algorithm_core::update_frame_velocities(dynamics);
                        if (frame_output != nullptr) {
                            unpack_frame_motions_pack(model, workspace, workspace.frame_v_data(),
                                packed_robot, base, lanes, frame_output, reference);
                        }
                    } else {
                        (void)frame_output;
                    }
                });
        }

        template <bool HasMimic, bool WithFrames, class T, int Width>
        void forward_accelerations_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, SpatialMotion<T>* body_output,
            SpatialMotion<T>* frame_output, ReferenceFrame reference)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    const int base = packed_robot * Width;
                    const int lanes = std::min(Width, batch_size - base);
                    PackBlock<T, Width> block { workspace.pack_block(worker), base, batch_size,
                        workspace.pack_block_end(worker) };
                    const auto* q_packed = block.input(q, model.nq());
                    const auto* v_packed = block.input(v, model.nv());
                    const auto* a_packed = block.input(a, model.nv());
                    KinematicsContext<T, Width, HasMimic> kinematics { model, workspace, q_packed,
                        packed_robot };
                    block.attach(kinematics);
                    articulus::detail::algorithm_core::forward_kinematics(kinematics);
                    DynamicsContext<T, Width, HasMimic> dynamics { model, workspace, v_packed,
                        a_packed, packed_robot };
                    block.attach(dynamics);
                    articulus::detail::algorithm_core::forward_velocities(dynamics);
                    articulus::detail::algorithm_core::forward_accelerations(dynamics);
                    if (body_output != nullptr) {
                        unpack_body_motions_pack(model, workspace, workspace.a_data(), packed_robot,
                            base, lanes, body_output, reference);
                    }
                    if constexpr (WithFrames) {
                        articulus::detail::algorithm_core::update_frame_accelerations(dynamics);
                        if (frame_output != nullptr) {
                            unpack_frame_motions_pack(model, workspace, workspace.frame_a_data(),
                                packed_robot, base, lanes, frame_output, reference);
                        }
                    } else {
                        (void)frame_output;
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
            detail::forward_kinematics_pass<true, false>(model, workspace, q, output);
        } else {
            detail::forward_kinematics_pass<false, false>(model, workspace, q, output);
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
            if (output != nullptr) {
                detail::unpack_frame_poses_pack(model, workspace, packed_robot, base,
                    std::min(Width, batch_size - base), output);
            }
        });
        workspace.mark_frame_poses();
    }

    // Compute body and frame poses using the same SIMD workspace.
    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_fk_buffers(model, workspace, q);
        if (body_output != nullptr) {
            articulus::detail::require_buffer(body_output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body pose output");
        }
        if (frame_output != nullptr) {
            articulus::detail::require_buffer(frame_output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame pose output");
        }
#endif
        if (model.num_mimic_joints() > 0) {
            detail::forward_kinematics_pass<true, true>(
                model, workspace, q, body_output, frame_output);
        } else {
            detail::forward_kinematics_pass<false, true>(
                model, workspace, q, body_output, frame_output);
        }
        workspace.mark_body_poses();
        workspace.mark_frame_poses();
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
        if (model.num_mimic_joints() > 0) {
            detail::forward_velocities_pass<true, false>(
                model, workspace, q, v, output, static_cast<SpatialMotion<T>*>(nullptr), reference);
        } else {
            detail::forward_velocities_pass<false, false>(
                model, workspace, q, v, output, static_cast<SpatialMotion<T>*>(nullptr), reference);
        }
        workspace.mark_body_velocities();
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
        const int batch_size = workspace.batch_size();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                packed_robot };
            articulus::detail::algorithm_core::update_frame_velocities(context);
            if (output != nullptr) {
                const int base = packed_robot * Width;
                detail::unpack_frame_motions_pack(model, workspace, workspace.frame_v_data(),
                    packed_robot, base, std::min(Width, batch_size - base), output, reference);
            }
        });
        workspace.mark_frame_velocities();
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
        const int batch_size = workspace.batch_size();
        const int parent_body = output != nullptr && reference != ReferenceFrame::Local
            ? model.frames()[frame].parent_body
            : 0;
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                packed_robot };
            articulus::detail::algorithm_core::update_frame_velocity(context, frame);
            if (output != nullptr) {
                const int base = packed_robot * Width;
                detail::unpack_target_frame_motion_pack(workspace, workspace.frame_v_data(), frame,
                    parent_body, packed_robot, base, std::min(Width, batch_size - base), output,
                    reference);
            }
        });
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_velocities(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_velocity_buffers(model, workspace, q, v);
        if (body_output != nullptr) {
            articulus::detail::require_buffer(body_output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body velocity output");
        }
        if (frame_output != nullptr) {
            articulus::detail::require_buffer(frame_output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame velocity output");
        }
#endif
        if (model.num_mimic_joints() > 0) {
            detail::forward_velocities_pass<true, true>(
                model, workspace, q, v, body_output, frame_output, reference);
        } else {
            detail::forward_velocities_pass<false, true>(
                model, workspace, q, v, body_output, frame_output, reference);
        }
        workspace.mark_body_velocities();
        workspace.mark_frame_velocities();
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
        if (model.num_mimic_joints() > 0) {
            detail::forward_accelerations_pass<true, false>(model, workspace, q, v, a, output,
                static_cast<SpatialMotion<T>*>(nullptr), reference);
        } else {
            detail::forward_accelerations_pass<false, false>(model, workspace, q, v, a, output,
                static_cast<SpatialMotion<T>*>(nullptr), reference);
        }
        workspace.mark_body_accelerations();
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
        const int batch_size = workspace.batch_size();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                packed_robot };
            articulus::detail::algorithm_core::update_frame_accelerations(context);
            if (output != nullptr) {
                const int base = packed_robot * Width;
                detail::unpack_frame_motions_pack(model, workspace, workspace.frame_a_data(),
                    packed_robot, base, std::min(Width, batch_size - base), output, reference);
            }
        });
        workspace.mark_frame_accelerations();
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
        const int batch_size = workspace.batch_size();
        const int parent_body = output != nullptr && reference != ReferenceFrame::Local
            ? model.frames()[frame].parent_body
            : 0;
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                packed_robot };
            articulus::detail::algorithm_core::update_frame_acceleration(context, frame);
            if (output != nullptr) {
                const int base = packed_robot * Width;
                detail::unpack_target_frame_motion_pack(workspace, workspace.frame_a_data(), frame,
                    parent_body, packed_robot, base, std::min(Width, batch_size - base), output,
                    reference);
            }
        });
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_accelerations(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, SpatialMotion<T>* body_output = nullptr,
        SpatialMotion<T>* frame_output = nullptr, ReferenceFrame reference = ReferenceFrame::Local)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        detail::validate_acceleration_buffers(model, workspace, q, v, a);
        if (body_output != nullptr) {
            articulus::detail::require_buffer(body_output,
                static_cast<std::size_t>(model.num_bodies()) * workspace.batch_size(),
                "body acceleration output");
        }
        if (frame_output != nullptr) {
            articulus::detail::require_buffer(frame_output,
                static_cast<std::size_t>(model.num_frames()) * workspace.batch_size(),
                "frame acceleration output");
        }
#endif
        if (model.num_mimic_joints() > 0) {
            detail::forward_accelerations_pass<true, true>(
                model, workspace, q, v, a, body_output, frame_output, reference);
        } else {
            detail::forward_accelerations_pass<false, true>(
                model, workspace, q, v, a, body_output, frame_output, reference);
        }
        workspace.mark_body_accelerations();
        workspace.mark_frame_accelerations();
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
