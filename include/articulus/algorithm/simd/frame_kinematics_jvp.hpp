#pragma once

// clang-format off
/**
 * @file frame_kinematics_jvp.hpp
 * @brief Packed CPU SIMD tangents of the frames' poses, velocities and accelerations, and of frame and body Jacobians.
 */
// clang-format on

#include <articulus/algorithm/detail/core/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_da = block.input(da, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count;
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::frame_kinematics_jvp(context, frames,
                        frame_count, support, support_count, pose_tangent, velocity_tangent,
                        acceleration_tangent, pose, velocity, acceleration, reference);
                });
        }

        template <bool HasMimic, class T, int Width>
        void frame_kinematics_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference, int count)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            const int* support = workspace.frame_support();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            const bool need_velocity = velocity != nullptr || acceleration != nullptr
                || velocity_tangent != nullptr || acceleration_tangent != nullptr;
            const bool need_acceleration
                = acceleration != nullptr || acceleration_tangent != nullptr;
            const int f6 = frame_count * 6;
            const std::size_t pack_frame_size = static_cast<std::size_t>(f6) * Width;
            const int needed_slots = (pose_tangent != nullptr ? 1 : 0)
                + (velocity_tangent != nullptr ? 1 : 0) + (acceleration_tangent != nullptr ? 1 : 0);
            const std::size_t worker_stride
                = pack_frame_size * static_cast<std::size_t>(needed_slots);
            const std::size_t total_scratch
                = worker_stride * static_cast<std::size_t>(jvp_storage.workers);
            if (jvp_storage.frame_tangent_scratch.size() < total_scratch) {
                jvp_storage.frame_tangent_scratch.resize(total_scratch);
            }
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width, HasMimic> primal_ctx { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    primal_ctx.slot = worker;
                    block.attach(primal_ctx);
                    primal_ctx.frame_blocks = frame_count;
                    primal_ctx.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::frame_kinematics_jvp_primal(primal_ctx,
                        frames, frame_count, support, support_count, need_velocity,
                        need_acceleration, pose, velocity, acceleration, reference);

                    T* worker_buf = jvp_storage.frame_tangent_scratch.data()
                        + static_cast<std::size_t>(worker) * worker_stride;
                    T* pack_pt = pose_tangent != nullptr ? worker_buf : nullptr;
                    if (pose_tangent != nullptr) {
                        worker_buf += pack_frame_size;
                    }
                    T* pack_vt = velocity_tangent != nullptr ? worker_buf : nullptr;
                    if (velocity_tangent != nullptr) {
                        worker_buf += pack_frame_size;
                    }
                    T* pack_at = acceleration_tangent != nullptr ? worker_buf : nullptr;

                    T* pack_dq = dq ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dv = dv ? block.output_uninitialized(nv) : nullptr;
                    T* pack_da = da ? block.output_uninitialized(nv) : nullptr;

                    DynamicsContext<T, Width, HasMimic, true, true> tan_ctx { model, workspace,
                        pack_v, pack_a, packed_robot, nullptr, nullptr };
                    tan_ctx.slot = worker;
                    block.attach(tan_ctx);
                    tan_ctx.frame_blocks = frame_count;
                    tan_ctx.jvp_storage = &jvp_storage;
                    tan_ctx.dq_input = pack_dq;
                    tan_ctx.dv_input = pack_dv;
                    tan_ctx.da_input = pack_da;

                    for (int j = 0; j < count; ++j) {
                        if (dq != nullptr) {
                            block.gather_group(dq, nv, count, j, pack_dq);
                        }
                        if (dv != nullptr) {
                            block.gather_group(dv, nv, count, j, pack_dv);
                        }
                        if (da != nullptr) {
                            block.gather_group(da, nv, count, j, pack_da);
                        }
                        articulus::detail::algorithm_core::frame_kinematics_jvp_tangent(tan_ctx,
                            frames, frame_count, support, support_count, pack_pt, pack_vt, pack_at,
                            reference);
                        if (pose_tangent != nullptr) {
                            block.scatter_group(pack_pt, pose_tangent, f6, count, j);
                        }
                        if (velocity_tangent != nullptr) {
                            block.scatter_group(pack_vt, velocity_tangent, f6, count, j);
                        }
                        if (acceleration_tangent != nullptr) {
                            block.scatter_group(pack_at, acceleration_tangent, f6, count, j);
                        }
                    }
                });
        }

        template <bool HasMimic, class T, int Width, class Target>
        void target_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference, int tangent_group = 1)
        {
            const int nv = model.nv();
            const int support_count = compute_target_support(model, workspace, target);
            const int* support = workspace.frame_support();
            if (tangent_group <= 1) {
                for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                        const T* pack_dq = block.input(dq, nv);
                        DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr };
                        context.slot = worker;
                        block.attach(context);
                        context.frame_blocks = nv;
                        context.dq_input = pack_dq;
                        articulus::detail::algorithm_core::target_jacobian_columns(context, target,
                            support, support_count, jacobian, jacobian_tangent, reference);
                    });
                return;
            }
            const std::size_t stride = static_cast<std::size_t>(nv) * 6;
            const int robots = workspace.batch_size();
            std::vector<T> dj_tmp(
                jacobian_tangent != nullptr ? static_cast<std::size_t>(robots) * stride : 0);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    if (jacobian != nullptr) {
                        articulus::detail::algorithm_core::target_jacobian_columns(context, target,
                            support, support_count, jacobian, static_cast<T*>(nullptr), reference);
                    }
                    if (jacobian_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        for (int lane = 0; lane < lanes; ++lane) {
                            std::fill_n(
                                dj_tmp.data() + static_cast<std::size_t>(base + lane) * stride,
                                stride, T(0));
                        }
                        articulus::detail::algorithm_core::target_jacobian_columns(context, target,
                            support, support_count, static_cast<T*>(nullptr), dj_tmp.data(),
                            reference);
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            std::copy_n(dj_tmp.data() + static_cast<std::size_t>(robot) * stride,
                                stride,
                                jacobian_tangent
                                    + (static_cast<std::size_t>(robot) * tangent_group + j)
                                        * stride);
                        }
                    }
                });
        }

        template <class T, int Width, class Target>
        void target_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const Target& target, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference, int tangent_group = 1)
        {
            articulus::detail::require_tangent_count(tangent_group, "SIMD jacobian_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            if (jacobian_tangent != nullptr) {
                articulus::detail::require_buffer(
                    dq, batch * static_cast<std::size_t>(tangent_group) * model.nv(), "dq input");
            }
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(model.nv()) * 6 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(
                    jacobian_tangent, entries * static_cast<std::size_t>(tangent_group), T(0));
            }
            if (model.num_mimic_joints() > 0) {
                target_jacobian_jvp_pass<true>(model, workspace, q, dq, target, jacobian,
                    jacobian_tangent, reference, tangent_group);
            } else {
                target_jacobian_jvp_pass<false>(model, workspace, q, dq, target, jacobian,
                    jacobian_tangent, reference, tangent_group);
            }
        }

        template <bool HasMimic, class T, int Width>
        void frames_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* frames, int frame_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference, int tangent_group = 1)
        {
            const int nv = model.nv();
            const int support_count = compute_support(model, workspace, frames, frame_count);
            const int* support = workspace.frame_support();
            std::vector<int> chain_offsets(static_cast<std::size_t>(frame_count) + 1);
            std::vector<int> chain_bodies(static_cast<std::size_t>(frame_count)
                * static_cast<std::size_t>(model.num_bodies()));
            const ModelView<T> view = model.view();
            articulus::detail::algorithm_core::build_frame_chains(
                frames, frame_count, [&](int body) { return view.parent[body]; },
                [&](int frame) { return view.frames[frame].parent_body; }, chain_offsets.data(),
                chain_bodies.data());
            if (tangent_group <= 1) {
                for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                        const T* pack_dq = block.input(dq, nv);
                        DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr };
                        context.slot = worker;
                        block.attach(context);
                        context.frame_blocks = frame_count * nv;
                        context.dq_input = pack_dq;
                        articulus::detail::algorithm_core::frames_jacobian_columns(context, frames,
                            frame_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                            jacobian_tangent, reference);
                    });
                return;
            }
            const std::size_t stride = static_cast<std::size_t>(frame_count) * nv * 6;
            const int robots = workspace.batch_size();
            std::vector<T> dj_tmp(
                jacobian_tangent != nullptr ? static_cast<std::size_t>(robots) * stride : 0);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = frame_count * nv;
                    if (jacobian != nullptr) {
                        articulus::detail::algorithm_core::frames_jacobian_columns(context, frames,
                            frame_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                            static_cast<T*>(nullptr), reference);
                    }
                    if (jacobian_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        for (int lane = 0; lane < lanes; ++lane) {
                            std::fill_n(
                                dj_tmp.data() + static_cast<std::size_t>(base + lane) * stride,
                                stride, T(0));
                        }
                        articulus::detail::algorithm_core::frames_jacobian_columns(context, frames,
                            frame_count, chain_offsets.data(), chain_bodies.data(), nv,
                            static_cast<T*>(nullptr), dj_tmp.data(), reference);
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            std::copy_n(dj_tmp.data() + static_cast<std::size_t>(robot) * stride,
                                stride,
                                jacobian_tangent
                                    + (static_cast<std::size_t>(robot) * tangent_group + j)
                                        * stride);
                        }
                    }
                });
        }

        template <class T, int Width>
        void frames_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* frames, int frame_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference, int tangent_group = 1)
        {
            articulus::detail::require_tangent_count(tangent_group, "SIMD frame_jacobian_jvp");
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            if (jacobian_tangent != nullptr) {
                articulus::detail::require_buffer(
                    dq, batch * static_cast<std::size_t>(tangent_group) * model.nv(), "dq input");
            }
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(frame_count) * model.nv() * 6 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(
                    jacobian_tangent, entries * static_cast<std::size_t>(tangent_group), T(0));
            }
            if (frame_count == 0) {
                return;
            }
            if (model.num_mimic_joints() > 0) {
                frames_jacobian_jvp_pass<true>(model, workspace, q, dq, frames, frame_count,
                    jacobian, jacobian_tangent, reference, tangent_group);
            } else {
                frames_jacobian_jvp_pass<false>(model, workspace, q, dq, frames, frame_count,
                    jacobian, jacobian_tangent, reference, tangent_group);
            }
        }

        template <bool HasMimic, class T, int Width>
        void bodies_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* bodies, int body_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference, int tangent_group = 1)
        {
            const int nv = model.nv();
            const int support_count = compute_body_support(model, workspace, bodies, body_count);
            const int* support = workspace.frame_support();
            std::vector<int> chain_offsets(static_cast<std::size_t>(body_count) + 1);
            std::vector<int> chain_bodies(static_cast<std::size_t>(body_count)
                * static_cast<std::size_t>(model.num_bodies()));
            const ModelView<T> view = model.view();
            articulus::detail::algorithm_core::build_body_chains(
                bodies, body_count, [&](int body) { return view.parent[body]; },
                chain_offsets.data(), chain_bodies.data());
            if (tangent_group <= 1) {
                for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                        const T* pack_dq = block.input(dq, nv);
                        DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr };
                        context.slot = worker;
                        block.attach(context);
                        context.frame_blocks = body_count * nv;
                        context.dq_input = pack_dq;
                        articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies,
                            body_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                            jacobian_tangent, reference);
                    });
                return;
            }
            const std::size_t stride = static_cast<std::size_t>(body_count) * nv * 6;
            const int robots = workspace.batch_size();
            std::vector<T> dj_tmp(
                jacobian_tangent != nullptr ? static_cast<std::size_t>(robots) * stride : 0);
            for_each_support_pack<HasMimic>(model, workspace, q, support, support_count,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = body_count * nv;
                    if (jacobian != nullptr) {
                        articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies,
                            body_count, chain_offsets.data(), chain_bodies.data(), nv, jacobian,
                            static_cast<T*>(nullptr), reference);
                    }
                    if (jacobian_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        for (int lane = 0; lane < lanes; ++lane) {
                            std::fill_n(
                                dj_tmp.data() + static_cast<std::size_t>(base + lane) * stride,
                                stride, T(0));
                        }
                        articulus::detail::algorithm_core::bodies_jacobian_columns(context, bodies,
                            body_count, chain_offsets.data(), chain_bodies.data(), nv,
                            static_cast<T*>(nullptr), dj_tmp.data(), reference);
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            std::copy_n(dj_tmp.data() + static_cast<std::size_t>(robot) * stride,
                                stride,
                                jacobian_tangent
                                    + (static_cast<std::size_t>(robot) * tangent_group + j)
                                        * stride);
                        }
                    }
                });
        }

        template <class T, int Width>
        void bodies_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, const int* bodies, int body_count, T* jacobian,
            T* jacobian_tangent, ReferenceFrame reference, int tangent_group = 1)
        {
            articulus::detail::require_tangent_count(tangent_group, "SIMD body_jacobian_jvp");
            validate_body_list(model, workspace, bodies, body_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            if (jacobian_tangent != nullptr) {
                articulus::detail::require_buffer(
                    dq, batch * static_cast<std::size_t>(tangent_group) * model.nv(), "dq input");
            }
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(body_count) * model.nv() * 6 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(
                    jacobian_tangent, entries * static_cast<std::size_t>(tangent_group), T(0));
            }
            if (body_count == 0) {
                return;
            }
            if (model.num_mimic_joints() > 0) {
                bodies_jacobian_jvp_pass<true>(model, workspace, q, dq, bodies, body_count,
                    jacobian, jacobian_tangent, reference, tangent_group);
            } else {
                bodies_jacobian_jvp_pass<false>(model, workspace, q, dq, bodies, body_count,
                    jacobian, jacobian_tangent, reference, tangent_group);
            }
        }

        template <class T, int Width>
        void frame_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int frame, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference, int tangent_group = 1)
        {
            validate_frame_kinematics(model, workspace, &frame, 1);
            target_jacobian_jvp_impl(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianFrameTarget { frame }, jacobian,
                jacobian_tangent, reference, tangent_group);
        }

        template <class T, int Width>
        void body_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, int body, T* jacobian, T* jacobian_tangent,
            ReferenceFrame reference, int tangent_group = 1)
        {
            validate_body_target(model, workspace, body);
            target_jacobian_jvp_impl(model, workspace, q, dq,
                articulus::detail::algorithm_core::JacobianBodyTarget { body }, jacobian,
                jacobian_tangent, reference, tangent_group);
        }

        template <class T, int Width>
        void frame_kinematics_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da,
            const int* frames, int frame_count, T* pose_tangent, T* velocity_tangent,
            T* acceleration_tangent, T* pose, T* velocity, T* acceleration,
            ReferenceFrame reference, int tangent_group = 1)
        {
            articulus::detail::require_tangent_count(tangent_group, "SIMD frame_kinematics_jvp");
            validate_frame_kinematics(model, workspace, frames, frame_count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_valid_reference_frame(reference);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
#endif
            workspace.invalidate_body_state();
            if (tangent_group > 1) {
                if (model.num_mimic_joints() > 0) {
                    frame_kinematics_jvp_group_pass<true>(model, workspace, q, v, a, dq, dv, da,
                        frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent,
                        pose, velocity, acceleration, reference, tangent_group);
                } else {
                    frame_kinematics_jvp_group_pass<false>(model, workspace, q, v, a, dq, dv, da,
                        frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent,
                        pose, velocity, acceleration, reference, tangent_group);
                }
                return;
            }
            if (model.num_mimic_joints() > 0) {
                frame_kinematics_jvp_pass<true>(model, workspace, q, v, a, dq, dv, da, frames,
                    frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                    velocity, acceleration, reference);
            } else {
                frame_kinematics_jvp_pass<false>(model, workspace, q, v, a, dq, dv, da, frames,
                    frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose,
                    velocity, acceleration, reference);
            }
        }

    } // namespace detail

    /** @brief See `articulus::frame_kinematics_jvp`; every array is per robot. */
    template <class T, int Width = native_width_v<T>>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const int* frames,
        int frame_count, T* pose_tangent, T* velocity_tangent, T* acceleration_tangent,
        T* pose = nullptr, T* velocity = nullptr, T* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local, int tangent_group = 1)
    {
        detail::frame_kinematics_jvp_impl(model, workspace, q, v, a, dq, dv, da, frames,
            frame_count, pose_tangent, velocity_tangent, acceleration_tangent, pose, velocity,
            acceleration, reference, tangent_group);
    }

    // clang-format off
    /** @brief See `articulus::frame_jacobian_jvp`: layout
     * `array[(robot * nv + column) * 6 + component]`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int frame, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local, int tangent_group = 1)
    {
        detail::frame_jacobian_jvp_impl(
            model, workspace, q, dq, frame, jacobian, jacobian_tangent, reference, tangent_group);
    }

    /** @brief Multi-frame `frame_jacobian_jvp`: layout
     * `array[((robot * frame_count + f) * nv + column) * 6 + component]`. */
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, const int* frames, int frame_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local, int tangent_group = 1)
    {
        detail::frames_jacobian_jvp_impl(model, workspace, q, dq, frames, frame_count, jacobian,
            jacobian_tangent, reference, tangent_group);
    }

    /** @brief See `articulus::body_jacobian_jvp`: layout
     * `array[(robot * nv + column) * 6 + component]`. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, int body, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local, int tangent_group = 1)
    {
        detail::body_jacobian_jvp_impl(
            model, workspace, q, dq, body, jacobian, jacobian_tangent, reference, tangent_group);
    }

    /** @brief Multi-body `body_jacobian_jvp`: layout
     * `array[((robot * body_count + b) * nv + column) * 6 + component]`. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, const int* bodies, int body_count, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local, int tangent_group = 1)
    {
        detail::bodies_jacobian_jvp_impl(model, workspace, q, dq, bodies, body_count, jacobian,
            jacobian_tangent, reference, tangent_group);
    }

    /** @brief Multi-tangent `frame_kinematics_jvp` using `TangentGroup<T>`. */
    template <class T, int Width = native_width_v<T>>
    void frame_kinematics_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const TangentGroup<T>& tangents, const int* frames, int frame_count,
        T* pose_tangent, T* velocity_tangent, T* acceleration_tangent, T* pose = nullptr,
        T* velocity = nullptr, T* acceleration = nullptr,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD frame_kinematics_jvp");
        detail::frame_kinematics_jvp_impl(model, workspace, q, v, a, tangents.dq, tangents.dv,
            tangents.da, frames, frame_count, pose_tangent, velocity_tangent, acceleration_tangent,
            pose, velocity, acceleration, reference, tangents.count);
    }

    /** @brief Multi-tangent single-frame `frame_jacobian_jvp` using `TangentGroup<T>`. */
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const TangentGroup<T>& tangents, int frame, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD frame_jacobian_jvp");
        detail::frame_jacobian_jvp_impl(model, workspace, q, tangents.dq, frame, jacobian,
            jacobian_tangent, reference, tangents.count);
    }

    /** @brief Multi-tangent multi-frame `frame_jacobian_jvp` using `TangentGroup<T>`. */
    template <class T, int Width = native_width_v<T>>
    void frame_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const TangentGroup<T>& tangents, const int* frames, int frame_count, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference = ReferenceFrame::Local)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD frame_jacobian_jvp");
        detail::frames_jacobian_jvp_impl(model, workspace, q, tangents.dq, frames, frame_count,
            jacobian, jacobian_tangent, reference, tangents.count);
    }

    /** @brief Multi-tangent single-body `body_jacobian_jvp` using `TangentGroup<T>`. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const TangentGroup<T>& tangents, int body, T* jacobian, T* jacobian_tangent,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD body_jacobian_jvp");
        detail::body_jacobian_jvp_impl(model, workspace, q, tangents.dq, body, jacobian,
            jacobian_tangent, reference, tangents.count);
    }

    /** @brief Multi-tangent multi-body `body_jacobian_jvp` using `TangentGroup<T>`. */
    template <class T, int Width = native_width_v<T>>
    void body_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const TangentGroup<T>& tangents, const int* bodies, int body_count, T* jacobian,
        T* jacobian_tangent, ReferenceFrame reference = ReferenceFrame::Local)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD body_jacobian_jvp");
        detail::bodies_jacobian_jvp_impl(model, workspace, q, tangents.dq, bodies, body_count,
            jacobian, jacobian_tangent, reference, tangents.count);
    }

} // namespace articulus::simd
