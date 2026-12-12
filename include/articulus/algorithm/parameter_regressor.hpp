#pragma once

// clang-format off
/**
 * @file parameter_regressor.hpp
 * @brief Dense RNEA parameter Jacobians on scalar CPU:
 * - `joint_torque_regressor`: inertial regressor @f$Y(q,v,a) = \partial\tau/\partial\pi \in \mathbb{R}^{n_v \times 10 N_b}@f$
 *   (matching Pinocchio's `computeJointTorqueRegressor`), with optional body-placement Jacobian
 *   @f$\partial\tau/\partial\eta \in \mathbb{R}^{n_v \times 6 N_b}@f$, gravity Jacobian
 *   @f$\partial\tau/\partial g \in \mathbb{R}^{n_v \times 3}@f$, and joint-dynamics diagonals
 *   @f$\partial\tau/\partial(A_k, D_k, F_k) \in \mathbb{R}^{n_v}@f$ in the same pass.
 * - `rnea_gravity_jacobian`: standalone lightweight @f$O(N_b)@f$ gravity Jacobian @f$\partial\tau/\partial g \in \mathbb{R}^{n_v \times 3}@f$.
 * - `rnea_joint_dynamics_jacobian`: standalone @f$O(n_v)@f$ diagonals for armature, damping, friction.
 */
// clang-format on

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/core/parameter_regressor.hpp>
#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace articulus
{

    // clang-format off
    /**
     * @brief Nullable output bundle for `joint_torque_regressor`.
     *
     * Every pointer defaults to `nullptr`; omitted outputs incur zero computation and zero memory
     * traffic. All 2D matrices are stored row-major with `nv` rows:
     * - `inertial_params`: `nv x (10 * nb)` (standard barycentric @f$\pi_i = [m, h_x, h_y, h_z, I_{xx}^o, I_{xy}^o, I_{yy}^o, I_{xz}^o, I_{yz}^o, I_{zz}^o]@f$).
     * - `placements`: `nv x (6 * nb)` (right-trivialized SE(3) mount twist @f$\delta\eta_i@f$, angular-first).
     * - `gravity`: `nv x 3`.
     * - `armature`, `damping`, `friction`: `nv` (diagonals).
     */
    // clang-format on
    template <class T> struct ParameterRegressorOutputs
    {
        T* inertial_params { };
        T* placements { };
        T* gravity { };
        T* armature { };
        T* damping { };
        T* friction { };
    };

    namespace detail
    {

        template <class T>
        void fill_joint_dynamics_jacobian_scalar(const ModelView<T>& model, const T* v, const T* a,
            T* d_armature, T* d_damping, T* d_friction)
        {
            const int nv = model.nv;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (d_armature != nullptr) {
                require_buffer(a, static_cast<std::size_t>(nv), "a input");
                require_buffer(d_armature, static_cast<std::size_t>(nv), "d_tau_d_armature output");
            }
            if (d_damping != nullptr) {
                require_buffer(v, static_cast<std::size_t>(nv), "v input");
                require_buffer(d_damping, static_cast<std::size_t>(nv), "d_tau_d_damping output");
            }
            if (d_friction != nullptr) {
                require_buffer(v, static_cast<std::size_t>(nv), "v input");
                require_buffer(d_friction, static_cast<std::size_t>(nv), "d_tau_d_friction output");
            }
#endif
            if (d_friction != nullptr && nv > 0 && model.friction_velocity == nullptr) {
                throw std::invalid_argument(
                    "rnea_joint_dynamics_jacobian: friction Jacobian requires "
                    "friction_velocity > 0 on the model");
            }
            for (int k = 0; k < nv; ++k) {
                if (d_armature != nullptr) {
                    d_armature[k] = a[k];
                }
                if (d_damping != nullptr) {
                    d_damping[k] = v[k];
                }
                if (d_friction != nullptr) {
                    const T vel = v[k];
                    const T scale = model.friction_velocity[k];
                    d_friction[k] = vel / math::sqrt(vel * vel + scale * scale);
                }
            }
        }

        template <bool TreeLayout, class T> struct ScalarRegressorEmitter
        {
            T* inertial_params { };
            T* placements { };
            T* gravity { };
            int inertial_cols { };
            int placement_cols { };
            const int* row_map { };
            const T* row_weight { };

            ARTICULUS_HD void add_inertial(int tree_row, int col, T value)
            {
                if constexpr (TreeLayout) {
                    inertial_params[static_cast<std::size_t>(row_map[tree_row]) * inertial_cols
                        + col] += row_weight[tree_row] * value;
                } else {
                    inertial_params[static_cast<std::size_t>(tree_row) * inertial_cols + col]
                        += value;
                }
            }

            ARTICULUS_HD void add_placement(int tree_row, int col, T value)
            {
                if constexpr (TreeLayout) {
                    placements[static_cast<std::size_t>(row_map[tree_row]) * placement_cols + col]
                        += row_weight[tree_row] * value;
                } else {
                    placements[static_cast<std::size_t>(tree_row) * placement_cols + col] += value;
                }
            }

            ARTICULUS_HD void add_gravity(int tree_row, const Vec3<T>& value)
            {
                const std::size_t row = TreeLayout ? static_cast<std::size_t>(row_map[tree_row])
                                                   : static_cast<std::size_t>(tree_row);
                const T weight = TreeLayout ? row_weight[tree_row] : T(1);
                T* dst = gravity + row * 3;
                dst[0] += weight * value.x;
                dst[1] += weight * value.y;
                dst[2] += weight * value.z;
            }
        };

        template <bool TreeLayout, class T>
        void joint_torque_regressor_run(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>* derivatives, const T* q, const T* v, const T* a,
            const ParameterRegressorOutputs<T>& outputs, const SpatialForce<T>* external_forces,
            int public_nv)
        {
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T, TreeLayout> context { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(),
                external_forces, nullptr };
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.ancestor_column_offset_data = model.ancestor_column_offset;
            context.ancestor_columns_data = model.ancestor_columns;
            if (derivatives != nullptr) {
                context.world_v_data = derivatives->world_v_data();
                context.world_a_data = derivatives->world_a_data();
                context.inertia6_data = derivatives->inertia6_data();
                context.coriolis6_data = derivatives->coriolis6_data();
            }

            const int out_nv = TreeLayout ? public_nv : model.nv;
            const int nb = model.njoints;
            const int inertial_cols = nb * 10;
            const int placement_cols = nb * 6;
            if (outputs.inertial_params != nullptr) {
                std::fill(outputs.inertial_params,
                    outputs.inertial_params
                        + static_cast<std::size_t>(out_nv)
                            * static_cast<std::size_t>(inertial_cols),
                    T(0));
            }
            if (outputs.placements != nullptr) {
                std::fill(outputs.placements,
                    outputs.placements
                        + static_cast<std::size_t>(out_nv)
                            * static_cast<std::size_t>(placement_cols),
                    T(0));
            }
            if (outputs.gravity != nullptr) {
                std::fill(
                    outputs.gravity, outputs.gravity + static_cast<std::size_t>(out_nv) * 3, T(0));
            }

            ScalarRegressorEmitter<TreeLayout, T> emit;
            emit.inertial_params = outputs.inertial_params;
            emit.placements = outputs.placements;
            emit.gravity = outputs.gravity;
            emit.inertial_cols = inertial_cols;
            emit.placement_cols = placement_cols;
            if constexpr (TreeLayout) {
                auto& tree = workspace.mimic_tree;
                context.world_subspace_data = tree.world_subspace.data();
                emit.row_map = tree.map.data();
                emit.row_weight = tree.weight.data();
            } else {
                context.world_subspace_data = workspace.world_subspace_data();
            }

            const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
            algorithm_core::joint_torque_regressor_core(context, root,
                outputs.inertial_params != nullptr, outputs.placements != nullptr,
                outputs.gravity != nullptr, emit);
        }

        template <class T>
        void joint_torque_regressor_impl(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>* derivatives, const T* q, const T* v, const T* a,
            const ParameterRegressorOutputs<T>& outputs, const SpatialForce<T>* external_forces)
        {
            if (outputs.placements != nullptr && derivatives == nullptr) {
                throw std::invalid_argument(
                    "joint_torque_regressor: placements Jacobian requires a DerivativeWorkspace");
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (derivatives != nullptr) {
                validate_derivative_workspace(model, *derivatives);
            }
            const bool need_q = outputs.inertial_params != nullptr || outputs.placements != nullptr
                || outputs.gravity != nullptr;
            const bool need_va
                = outputs.inertial_params != nullptr || outputs.placements != nullptr;
            if (need_q) {
                require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            }
            if (need_va) {
                require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
                require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
            }
            if (outputs.inertial_params != nullptr) {
                require_buffer(outputs.inertial_params,
                    static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.njoints)
                        * 10,
                    "inertial_params regressor output");
            }
            if (outputs.placements != nullptr) {
                require_buffer(outputs.placements,
                    static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.njoints)
                        * 6,
                    "placements Jacobian output");
            }
            if (outputs.gravity != nullptr) {
                require_buffer(outputs.gravity, static_cast<std::size_t>(model.nv) * 3,
                    "gravity Jacobian output");
            }
#endif
            fill_joint_dynamics_jacobian_scalar(
                model, v, a, outputs.armature, outputs.damping, outputs.friction);
            if (outputs.inertial_params == nullptr && outputs.placements == nullptr
                && outputs.gravity == nullptr) {
                return;
            }
            if (model.nmimic > 0) {
                auto& tree = workspace.mimic_tree;
                mimic_expand_positions(model, q, tree.q.data());
                if (v != nullptr) {
                    mimic_expand_rates(model, v, tree.v.data());
                }
                if (a != nullptr) {
                    mimic_expand_rates(model, a, tree.a.data());
                }
                joint_torque_regressor_run<true>(tree_view(model), workspace, derivatives,
                    tree.q.data(), v != nullptr ? tree.v.data() : nullptr,
                    a != nullptr ? tree.a.data() : nullptr, outputs, external_forces, model.nv);
                return;
            }
            joint_torque_regressor_run<false>(
                model, workspace, derivatives, q, v, a, outputs, external_forces, model.nv);
        }

        template <bool TreeLayout, class T>
        void rnea_gravity_jacobian_run(const ModelView<T>& model, Workspace<T>& workspace,
            const T* q, T* d_tau_d_gravity, int public_nv)
        {
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T, TreeLayout> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            context.minv_world_transform_data = workspace.minv_world_transform_data();

            const int out_nv = TreeLayout ? public_nv : model.nv;
            std::fill(
                d_tau_d_gravity, d_tau_d_gravity + static_cast<std::size_t>(out_nv) * 3, T(0));

            ScalarRegressorEmitter<TreeLayout, T> emit;
            emit.gravity = d_tau_d_gravity;
            if constexpr (TreeLayout) {
                auto& tree = workspace.mimic_tree;
                context.world_subspace_data = tree.world_subspace.data();
                emit.row_map = tree.map.data();
                emit.row_weight = tree.weight.data();
            } else {
                context.world_subspace_data = workspace.world_subspace_data();
            }

            algorithm_core::rnea_gravity_jacobian_pass(context, false,
                [&](int tree_row, const Vec3<T>& row) { emit.add_gravity(tree_row, row); });
        }

    } // namespace detail

    /** @brief Compute the dense inertial torque regressor `Y(q, v, a)` (`nv x 10*nb`, row-major).
     */
    template <class T>
    void joint_torque_regressor(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, T* regressor)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(regressor,
            static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.njoints) * 10,
            "regressor output");
#endif
        ParameterRegressorOutputs<T> outputs { };
        outputs.inertial_params = regressor;
        detail::joint_torque_regressor_impl(model, workspace,
            static_cast<DerivativeWorkspace<T>*>(nullptr), q, v, a, outputs,
            static_cast<const SpatialForce<T>*>(nullptr));
    }

    /** @overload */
    template <class T>
    void joint_torque_regressor(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, T* regressor)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        joint_torque_regressor(model.view(), workspace, q, v, a, regressor);
    }

    /** @overload @brief Multi-output regressor without placement Jacobian (no `DerivativeWorkspace`
     * needed). */
    template <class T>
    void joint_torque_regressor(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, const ParameterRegressorOutputs<T>& outputs,
        const SpatialForce<T>* external_forces = nullptr)
    {
        detail::joint_torque_regressor_impl(model, workspace,
            static_cast<DerivativeWorkspace<T>*>(nullptr), q, v, a, outputs, external_forces);
    }

    /** @overload */
    template <class T>
    void joint_torque_regressor(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* a, const ParameterRegressorOutputs<T>& outputs,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        joint_torque_regressor(model.view(), workspace, q, v, a, outputs, external_forces);
    }

    /** @overload @brief Multi-output regressor supporting placement Jacobian via
     * `DerivativeWorkspace`. */
    template <class T>
    void joint_torque_regressor(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const ParameterRegressorOutputs<T>& outputs,
        const SpatialForce<T>* external_forces = nullptr)
    {
        detail::joint_torque_regressor_impl(
            model, workspace, &derivatives, q, v, a, outputs, external_forces);
    }

    /** @overload */
    template <class T>
    void joint_torque_regressor(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const ParameterRegressorOutputs<T>& outputs,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        joint_torque_regressor(
            model.view(), workspace, derivatives, q, v, a, outputs, external_forces);
    }

    /** @brief Standalone lightweight @f$O(N_b)@f$ gravity Jacobian @f$\partial\tau/\partial g@f$
     * (`nv x 3`, row-major). */
    template <class T>
    void rnea_gravity_jacobian(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* d_tau_d_gravity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            d_tau_d_gravity, static_cast<std::size_t>(model.nv) * 3, "d_tau_d_gravity output");
#endif
        if (model.nmimic > 0) {
            auto& tree = workspace.mimic_tree;
            detail::mimic_expand_positions(model, q, tree.q.data());
            detail::rnea_gravity_jacobian_run<true>(
                detail::tree_view(model), workspace, tree.q.data(), d_tau_d_gravity, model.nv);
            return;
        }
        detail::rnea_gravity_jacobian_run<false>(model, workspace, q, d_tau_d_gravity, model.nv);
    }

    /** @overload */
    template <class T>
    void rnea_gravity_jacobian(
        const Model<T>& model, Workspace<T>& workspace, const T* q, T* d_tau_d_gravity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        rnea_gravity_jacobian(model.view(), workspace, q, d_tau_d_gravity);
    }

    /** @brief Standalone @f$O(n_v)@f$ joint-dynamics Jacobian diagonals for armature, damping, and
     * friction (any output pointer may be null). */
    template <class T>
    void rnea_joint_dynamics_jacobian(const ModelView<T>& model, const T* v, const T* a,
        T* d_tau_d_armature, T* d_tau_d_damping, T* d_tau_d_friction)
    {
        detail::fill_joint_dynamics_jacobian_scalar(
            model, v, a, d_tau_d_armature, d_tau_d_damping, d_tau_d_friction);
    }

    /** @overload */
    template <class T>
    void rnea_joint_dynamics_jacobian(const Model<T>& model, const T* v, const T* a,
        T* d_tau_d_armature, T* d_tau_d_damping, T* d_tau_d_friction)
    {
        rnea_joint_dynamics_jacobian(
            model.view(), v, a, d_tau_d_armature, d_tau_d_damping, d_tau_d_friction);
    }

} // namespace articulus
