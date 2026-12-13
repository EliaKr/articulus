#pragma once

// clang-format off
/**
 * @file parameter_regressor.hpp
 * @brief Packed CPU SIMD dense RNEA parameter Jacobians:
 * - `joint_torque_regressor`: inertial torque regressor @f$Y(q,v,a) \in \mathbb{R}^{B \times n_v \times 10 N_b}@f$
 *   plus optional placement Jacobian (`B x nv x 6*nb`), gravity Jacobian (`B x nv x 3`), and
 *   joint-dynamics diagonals (`B x nv`) in the same pass.
 * - `rnea_gravity_jacobian`: standalone lightweight @f$O(N_b)@f$ gravity Jacobian (`B x nv x 3`).
 * - `rnea_joint_dynamics_jacobian`: standalone @f$O(n_v)@f$ joint-dynamics diagonals (`B x nv`).
 */
// clang-format on

#include <articulus/algorithm/detail/core/parameter_regressor.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void fill_joint_dynamics_jacobian_simd(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* v, const T* a, T* d_armature, T* d_damping,
            T* d_friction)
        {
            const int nv = model.nv();
            const int batch = workspace.batch_size();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            const std::size_t n = static_cast<std::size_t>(batch) * static_cast<std::size_t>(nv);
            if (d_armature != nullptr) {
                articulus::detail::require_buffer(a, n, "a input");
                articulus::detail::require_buffer(d_armature, n, "d_tau_d_armature output");
            }
            if (d_damping != nullptr) {
                articulus::detail::require_buffer(v, n, "v input");
                articulus::detail::require_buffer(d_damping, n, "d_tau_d_damping output");
            }
            if (d_friction != nullptr) {
                articulus::detail::require_buffer(v, n, "v input");
                articulus::detail::require_buffer(d_friction, n, "d_tau_d_friction output");
            }
#endif
            if (d_friction != nullptr && nv > 0 && !workspace.has_friction_velocity()) {
                throw std::invalid_argument(
                    "simd::rnea_joint_dynamics_jacobian: friction Jacobian requires "
                    "friction_velocity > 0 on the model or workspace");
            }
            if (d_armature == nullptr && d_damping == nullptr && d_friction == nullptr) {
                return;
            }
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int base = packed_robot * Width;
                const int lanes = base + Width <= batch ? Width : batch - base;
                for (int k = 0; k < nv; ++k) {
                    const Pack<T, Width> scale = d_friction != nullptr
                        ? workspace.friction_velocity(k, packed_robot)
                        : Pack<T, Width>(T(1));
                    for (int lane = 0; lane < lanes; ++lane) {
                        const std::size_t idx
                            = static_cast<std::size_t>(base + lane) * static_cast<std::size_t>(nv)
                            + k;
                        if (d_armature != nullptr) {
                            d_armature[idx] = a[idx];
                        }
                        if (d_damping != nullptr) {
                            d_damping[idx] = v[idx];
                        }
                        if (d_friction != nullptr) {
                            const T vel = v[idx];
                            const T s = scale.lane(lane);
                            d_friction[idx] = vel / math::sqrt(vel * vel + s * s);
                        }
                    }
                }
            });
        }

        template <bool MimicProject, class T, int Width> struct SimdRegressorEmitter
        {
            T* inertial_params { };
            T* placements { };
            T* gravity { };
            int public_nv { };
            int inertial_cols { };
            int placement_cols { };
            int base { };
            int lanes { };
            const std::int32_t* row_map { };
            const T* row_weight { };

            void add_inertial(int tree_row, int col, Pack<T, Width> value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                const std::size_t stride
                    = static_cast<std::size_t>(public_nv) * static_cast<std::size_t>(inertial_cols);
                const std::size_t offset
                    = static_cast<std::size_t>(row) * static_cast<std::size_t>(inertial_cols) + col;
                for (int lane = 0; lane < lanes; ++lane) {
                    inertial_params[static_cast<std::size_t>(base + lane) * stride + offset]
                        += weight * value.lane(lane);
                }
            }

            void add_placement(int tree_row, int col, Pack<T, Width> value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                const std::size_t stride = static_cast<std::size_t>(public_nv)
                    * static_cast<std::size_t>(placement_cols);
                const std::size_t offset
                    = static_cast<std::size_t>(row) * static_cast<std::size_t>(placement_cols)
                    + col;
                for (int lane = 0; lane < lanes; ++lane) {
                    placements[static_cast<std::size_t>(base + lane) * stride + offset]
                        += weight * value.lane(lane);
                }
            }

            void add_gravity(int tree_row, const Vec3<Pack<T, Width>>& value) const
            {
                const int row = MimicProject ? row_map[tree_row] : tree_row;
                const T weight = MimicProject ? row_weight[tree_row] : T(1);
                const std::size_t stride = static_cast<std::size_t>(public_nv) * 3;
                const std::size_t offset = static_cast<std::size_t>(row) * 3;
                for (int lane = 0; lane < lanes; ++lane) {
                    T* dst = gravity + static_cast<std::size_t>(base + lane) * stride + offset;
                    dst[0] += weight * value.x.lane(lane);
                    dst[1] += weight * value.y.lane(lane);
                    dst[2] += weight * value.z.lane(lane);
                }
            }
        };

        template <bool MimicProject, class T, int Width>
        void joint_torque_regressor_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const ParameterRegressorOutputs<T>& outputs,
            const T* external_forces, int public_nv, const std::int32_t* row_map,
            const T* row_weight)
        {
            const int nv = model.nv();
            const int nb = model.num_bodies();
            const int inertial_cols = nb * 10;
            const int placement_cols = nb * 6;
            const bool want_inertial = outputs.inertial_params != nullptr;
            const bool want_placements = outputs.placements != nullptr;
            const bool want_gravity = outputs.gravity != nullptr;
            typename Workspace<T, Width>::DerivativeStorage* storage
                = want_placements ? &workspace.derivative_storage() : nullptr;

            for_each_block_pack<false>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const int base = block.base;
                    const int lanes = block.lanes();
                    if (want_inertial) {
                        const std::size_t stride = static_cast<std::size_t>(public_nv)
                            * static_cast<std::size_t>(inertial_cols);
                        std::fill_n(
                            outputs.inertial_params + static_cast<std::size_t>(base) * stride,
                            static_cast<std::size_t>(lanes) * stride, T(0));
                    }
                    if (want_placements) {
                        const std::size_t stride = static_cast<std::size_t>(public_nv)
                            * static_cast<std::size_t>(placement_cols);
                        std::fill_n(outputs.placements + static_cast<std::size_t>(base) * stride,
                            static_cast<std::size_t>(lanes) * stride, T(0));
                    }
                    if (want_gravity) {
                        const std::size_t stride = static_cast<std::size_t>(public_nv) * 3;
                        std::fill_n(outputs.gravity + static_cast<std::size_t>(base) * stride,
                            static_cast<std::size_t>(lanes) * stride, T(0));
                    }

                    const T* pack_v = v != nullptr ? block.input(v, nv) : nullptr;
                    const T* pack_a = a != nullptr ? block.input(a, nv) : nullptr;
                    DynamicsPassContext<T, Width, false> context { model, workspace, pack_v, pack_a,
                        packed_robot, external_forces, nullptr };
                    context.slot = worker;
                    context.storage = storage;
                    block.attach(context);

                    SimdRegressorEmitter<MimicProject, T, Width> emit;
                    emit.inertial_params = outputs.inertial_params;
                    emit.placements = outputs.placements;
                    emit.gravity = outputs.gravity;
                    emit.public_nv = public_nv;
                    emit.inertial_cols = inertial_cols;
                    emit.placement_cols = placement_cols;
                    emit.base = base;
                    emit.lanes = lanes;
                    emit.row_map = row_map;
                    emit.row_weight = row_weight;

                    articulus::detail::algorithm_core::joint_torque_regressor_core(context,
                        workspace.root_acceleration(packed_robot), want_inertial, want_placements,
                        want_gravity, emit);
                });
        }

        template <bool MimicProject, class T, int Width>
        void rnea_gravity_jacobian_pass_simd(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, T* d_tau_d_gravity, int public_nv, const std::int32_t* row_map,
            const T* row_weight)
        {
            for_each_block_pack<false>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const int base = block.base;
                    const int lanes = block.lanes();
                    const std::size_t stride = static_cast<std::size_t>(public_nv) * 3;
                    std::fill_n(d_tau_d_gravity + static_cast<std::size_t>(base) * stride,
                        static_cast<std::size_t>(lanes) * stride, T(0));

                    DynamicsPassContext<T, Width, false> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);

                    SimdRegressorEmitter<MimicProject, T, Width> emit;
                    emit.gravity = d_tau_d_gravity;
                    emit.public_nv = public_nv;
                    emit.base = base;
                    emit.lanes = lanes;
                    emit.row_map = row_map;
                    emit.row_weight = row_weight;

                    articulus::detail::algorithm_core::rnea_gravity_jacobian_pass(
                        context, false, [&](int tree_row, const Vec3<Pack<T, Width>>& row) {
                            emit.add_gravity(tree_row, row);
                        });
                });
        }

    } // namespace detail

    /** @brief Compute dense inertial torque regressor `Y` (`B x nv x 10*nb`, robot-major, row-major
     * per robot). */
    template <class T, int Width = native_width_v<T>>
    void joint_torque_regressor(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, T* regressor)
    {
        ParameterRegressorOutputs<T> outputs { };
        outputs.inertial_params = regressor;
        joint_torque_regressor(model, workspace, q, v, a, outputs, static_cast<const T*>(nullptr));
    }

    /** @brief Multi-output SIMD regressor (supports inertial, placements, gravity, and
     * joint-dynamics diagonals in one pass; derivative scratch is lazily owned by `workspace`).
     * @overload */
    template <class T, int Width = native_width_v<T>>
    void joint_torque_regressor(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const ParameterRegressorOutputs<T>& outputs,
        const T* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const bool need_q = outputs.inertial_params != nullptr || outputs.placements != nullptr
            || outputs.gravity != nullptr;
        const bool need_va = outputs.inertial_params != nullptr || outputs.placements != nullptr;
        if (need_q) {
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
        }
        if (need_va) {
            articulus::detail::require_buffer(v, batch * model.nv(), "v input");
            articulus::detail::require_buffer(a, batch * model.nv(), "a input");
        }
        if (outputs.inertial_params != nullptr) {
            articulus::detail::require_buffer(outputs.inertial_params,
                batch * model.nv() * model.num_bodies() * 10, "inertial_params regressor output");
        }
        if (outputs.placements != nullptr) {
            articulus::detail::require_buffer(outputs.placements,
                batch * model.nv() * model.num_bodies() * 6, "placements Jacobian output");
        }
        if (outputs.gravity != nullptr) {
            articulus::detail::require_buffer(
                outputs.gravity, batch * model.nv() * 3, "gravity Jacobian output");
        }
#endif
        detail::fill_joint_dynamics_jacobian_simd(
            model, workspace, v, a, outputs.armature, outputs.damping, outputs.friction);
        if (outputs.inertial_params == nullptr && outputs.placements == nullptr
            && outputs.gravity == nullptr) {
            return;
        }
        workspace.invalidate_body_state();
        if (workspace.has_mimic()) {
            auto& tree = workspace.tree_state();
            detail::mimic_expand_positions(model, workspace, q, tree.q.data());
            if (v != nullptr) {
                detail::mimic_expand_rates(model, workspace, v, tree.v.data());
            }
            if (a != nullptr) {
                detail::mimic_expand_rates(model, workspace, a, tree.a.data());
            }
            workspace.tree_workspace().invalidate_body_state();
            detail::joint_torque_regressor_pass<true>(workspace.tree_model(),
                workspace.tree_workspace(), tree.q.data(), v != nullptr ? tree.v.data() : nullptr,
                a != nullptr ? tree.a.data() : nullptr, outputs, external_forces, model.nv(),
                tree.map.data(), tree.weight.data());
            return;
        }
        detail::joint_torque_regressor_pass<false>(model, workspace, q, v, a, outputs,
            external_forces, model.nv(), static_cast<const std::int32_t*>(nullptr),
            static_cast<const T*>(nullptr));
    }

    /** @brief Standalone lightweight @f$O(N_b)@f$ SIMD gravity Jacobian @f$\partial\tau/\partial
     * g@f$
     * (`B x nv x 3`, robot-major, row-major per robot). */
    template <class T, int Width = native_width_v<T>>
    void rnea_gravity_jacobian(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, T* d_tau_d_gravity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, batch * model.nq(), "q input");
        articulus::detail::require_buffer(
            d_tau_d_gravity, batch * model.nv() * 3, "d_tau_d_gravity output");
#endif
        workspace.invalidate_body_state();
        if (workspace.has_mimic()) {
            auto& tree = workspace.tree_state();
            detail::mimic_expand_positions(model, workspace, q, tree.q.data());
            workspace.tree_workspace().invalidate_body_state();
            detail::rnea_gravity_jacobian_pass_simd<true>(workspace.tree_model(),
                workspace.tree_workspace(), tree.q.data(), d_tau_d_gravity, model.nv(),
                tree.map.data(), tree.weight.data());
            return;
        }
        detail::rnea_gravity_jacobian_pass_simd<false>(model, workspace, q, d_tau_d_gravity,
            model.nv(), static_cast<const std::int32_t*>(nullptr), static_cast<const T*>(nullptr));
    }

    /** @brief Standalone @f$O(n_v)@f$ SIMD joint-dynamics Jacobian diagonals (any output pointer
     * may be null). */
    template <class T, int Width = native_width_v<T>>
    void rnea_joint_dynamics_jacobian(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* v, const T* a, T* d_tau_d_armature, T* d_tau_d_damping, T* d_tau_d_friction)
    {
        detail::fill_joint_dynamics_jacobian_simd(
            model, workspace, v, a, d_tau_d_armature, d_tau_d_damping, d_tau_d_friction);
    }

} // namespace articulus::simd
