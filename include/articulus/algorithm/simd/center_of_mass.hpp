#pragma once

// clang-format off
/**
 * @file center_of_mass.hpp
 * @brief Packed CPU SIMD center of mass, its Jacobian and their time derivatives.
 *
 * Same quantities and conventions as the scalar `algorithm/center_of_mass.hpp`, evaluated for
 * every robot of a batch. `Vec3<T>` outputs hold one entry per robot, `output[robot]`. The
 * `3 x nv` Jacobians are robot-major, each robot's column-major like the other batched
 * Jacobians: entry `(row, column)` of robot `r` is `output[(r * nv + column) * 3 + row]`.
 * Total mass is the scalar `articulus::total_mass(model)`.
 *
 * The tangents are in `center_of_mass_jvp.hpp` and the cotangents in `center_of_mass_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/simd/detail/center_of_mass_context.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, bool WithVelocity, bool WithAcceleration, class T, int Width>
        void center_of_mass_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                CenterOfMassContext<T, Width, HasMimic> context { model, workspace, packed_robot };
                Vec3<Pack<T, Width>> position, velocity, acceleration;
                articulus::detail::algorithm_core::center_of_mass_state<decltype(context),
                    WithVelocity, WithAcceleration>(context, position, &velocity, &acceleration);
                const int base = packed_robot * Width;
                for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                    com[base + lane]
                        = { position.x.lane(lane), position.y.lane(lane), position.z.lane(lane) };
                    if constexpr (WithVelocity) {
                        vcom[base + lane] = { velocity.x.lane(lane), velocity.y.lane(lane),
                            velocity.z.lane(lane) };
                    }
                    if constexpr (WithAcceleration) {
                        acom[base + lane] = { acceleration.x.lane(lane), acceleration.y.lane(lane),
                            acceleration.z.lane(lane) };
                    }
                }
            });
        }

        template <bool WithVelocity, bool WithAcceleration, class T, int Width>
        void center_of_mass_state(const Model<T>& model, Workspace<T, Width>& workspace,
            Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
        {
            if (model.num_mimic_joints() > 0) {
                center_of_mass_pass<true, WithVelocity, WithAcceleration>(
                    model, workspace, com, vcom, acom);
            } else {
                center_of_mass_pass<false, WithVelocity, WithAcceleration>(
                    model, workspace, com, vcom, acom);
            }
        }

        template <bool HasMimic, bool Derivative, class T, int Width>
        void com_jacobian_pass(const Model<T>& model, Workspace<T, Width>& workspace, T* output)
        {
            const std::array<TileOutput<T>, 1> outputs {
                { { output, static_cast<std::size_t>(3) * model.nv(), TileStart::overwrite } }
            };
            for_each_output_tile(
                workspace, outputs, [&](int packed_robot, int, const OutputTile<T, 1>& tile) {
                    CenterOfMassContext<T, Width, HasMimic> context { model, workspace,
                        packed_robot };
                    tile.attach(context);
                    if constexpr (Derivative) {
                        articulus::detail::algorithm_core::compute_com_jacobian_derivative(
                            context, tile.output(0));
                    } else {
                        articulus::detail::algorithm_core::compute_com_jacobian(
                            context, tile.output(0));
                    }
                });
        }

        template <bool Derivative, class T, int Width>
        void com_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, T* output)
        {
            if (model.num_mimic_joints() > 0) {
                com_jacobian_pass<true, Derivative>(model, workspace, output);
            } else {
                com_jacobian_pass<false, Derivative>(model, workspace, output);
            }
        }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        // `level` 0 requires the position output, 1 also the velocity, 2 also the acceleration.
        template <class T, int Width>
        void validate_com_outputs(const Workspace<T, Width>& workspace, int level,
            const Vec3<T>* com, const Vec3<T>* vcom, const Vec3<T>* acom)
        {
            const auto size = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(com, size, "COM output");
            if (level >= 1) {
                articulus::detail::require_buffer(vcom, size, "COM velocity output");
            }
            if (level >= 2) {
                articulus::detail::require_buffer(acom, size, "COM acceleration output");
            }
        }

        template <class T, int Width>
        void validate_com_jacobian_output(
            const Model<T>& model, const Workspace<T, Width>& workspace, const T* output)
        {
            articulus::detail::require_buffer(output,
                static_cast<std::size_t>(3) * model.nv() * workspace.batch_size(),
                "COM Jacobian output");
        }
#endif

    } // namespace detail

    // Center of mass of every robot for the configurations `q` (computes the body poses).
    template <class T, int Width = native_width_v<T>>
    void center_of_mass(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, Vec3<T>* com)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_fk_buffers(model, workspace, q);
        detail::validate_com_outputs<T, Width>(workspace, 0, com, nullptr, nullptr);
#endif
        forward_kinematics(model, workspace, q);
        detail::center_of_mass_state<false, false>(
            model, workspace, com, static_cast<Vec3<T>*>(nullptr), static_cast<Vec3<T>*>(nullptr));
    }

    // Center-of-mass position and velocity for `(q, v)`.
    template <class T, int Width = native_width_v<T>>
    void center_of_mass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, Vec3<T>* com, Vec3<T>* vcom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_com_outputs<T, Width>(workspace, 1, com, vcom, nullptr);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::center_of_mass_state<true, false>(
            model, workspace, com, vcom, static_cast<Vec3<T>*>(nullptr));
    }

    // Center-of-mass position, velocity and classical acceleration for `(q, v, a)`.
    template <class T, int Width = native_width_v<T>>
    void center_of_mass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_acceleration_buffers(model, workspace, q, v, a);
        detail::validate_com_outputs<T, Width>(workspace, 2, com, vcom, acom);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        detail::compute_accelerations(model, workspace, a);
        workspace.mark_body_accelerations();
        detail::center_of_mass_state<true, true>(model, workspace, com, vcom, acom);
    }

    // Center-of-mass Jacobian from the body poses already in `workspace`.
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jacobian(const Model<T>& model, Workspace<T, Width>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_com_jacobian_output(model, workspace, output);
        if (workspace.batch_size() > 0 && !workspace.has_body_poses()) {
            throw std::logic_error("Body poses must be computed before the COM Jacobian");
        }
#endif
        detail::com_jacobian<false>(model, workspace, output);
    }

    // Center-of-mass Jacobian from configurations (computes the body poses).
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jacobian(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_fk_buffers(model, workspace, q);
        detail::validate_com_jacobian_output(model, workspace, output);
#endif
        forward_kinematics(model, workspace, q);
        detail::com_jacobian<false>(model, workspace, output);
    }

    // Time derivative of the COM Jacobian from cached poses and velocities.
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jacobian_time_derivative(
        const Model<T>& model, Workspace<T, Width>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_com_jacobian_output(model, workspace, output);
        if (workspace.batch_size() > 0 && !workspace.has_body_velocities()) {
            throw std::logic_error(
                "Body velocities must be computed before the COM Jacobian derivative");
        }
#endif
        detail::com_jacobian<true>(model, workspace, output);
    }

    // Time derivative of the COM Jacobian for `(q, v)` (computes poses and velocities).
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jacobian_time_derivative(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_velocity_buffers(model, workspace, q, v);
        detail::validate_com_jacobian_output(model, workspace, output);
#endif
        forward_kinematics(model, workspace, q);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::com_jacobian<true>(model, workspace, output);
    }

    // Batch and BatchView overloads: the state comes from the batch.
    template <class T, class BatchType>
    void center_of_mass(const Model<T>& model, BatchType& batch, Vec3<T>* com)
    {
        center_of_mass(model, batch.workspace(), batch.q_data(), com);
    }

    template <class T, class BatchType>
    void center_of_mass(const Model<T>& model, BatchType& batch, Vec3<T>* com, Vec3<T>* vcom)
    {
        center_of_mass(model, batch.workspace(), batch.q_data(), batch.v_data(), com, vcom);
    }

    template <class T, class BatchType>
    void center_of_mass(
        const Model<T>& model, BatchType& batch, Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
    {
        center_of_mass(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            com, vcom, acom);
    }

    namespace detail
    {

        // The center of mass, with its tangent along dq when dq is not null.
        template <bool HasMimic, class T, int Width>
        void center_of_mass_primal_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* com, T* com_tangent)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_dq = block.input(dq, nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = 1;
                    context.dq_input = pack_dq;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::center_of_mass_primal(
                        context, com, com_tangent);
                });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The center of mass of every robot, and with `dq` its tangent `J_com(q) dq`, from
     * `q[robot * nq + coordinate]`, into `com[robot * 3 + entry]`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void center_of_mass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* dq, T* com, T* com_tangent)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, batch * model.nq(), "q input");
        if (com != nullptr) {
            articulus::detail::require_buffer(com, batch * 3, "com output");
        }
        if (com_tangent != nullptr) {
            articulus::detail::require_buffer(dq, batch * model.nv(), "dq input");
            articulus::detail::require_buffer(com_tangent, batch * 3, "com_tangent output");
        }
#endif
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::center_of_mass_primal_pass<true>(model, workspace, q, dq, com, com_tangent);
        } else {
            detail::center_of_mass_primal_pass<false>(model, workspace, q, dq, com, com_tangent);
        }
    }

} // namespace articulus::simd
