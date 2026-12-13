#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief Tangents of the center-of-mass Jacobian.
 */
// clang-format on

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief The center-of-mass Jacobian and, optionally, its analytical tangent along `dq`.
     *
     * Both are `array[column * 3 + component]`, in the world frame; pass `nullptr` for what is not
     * needed. The tangent is `center_of_mass_jacobian_time_derivative` at `v = dq`.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param dq Tangent of `q`, `nv` values; needed for `jacobian_tangent`.
     * @param jacobian Output @f$3\times n_v@f$ Jacobian, or `nullptr`.
     * @param jacobian_tangent Output tangent of `jacobian`, same layout, or `nullptr`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, T* jacobian, T* jacobian_tangent)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        if (jacobian_tangent != nullptr) {
            detail::require_buffer(dq, static_cast<std::size_t>(model.nv), "dq input");
        }
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const std::size_t entries = static_cast<std::size_t>(model.nv) * 3;
        if (jacobian != nullptr) {
            std::fill(jacobian, jacobian + entries, T(0));
        }
        if (jacobian_tangent != nullptr) {
            std::fill(jacobian_tangent, jacobian_tangent + entries, T(0));
        }
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.dq_input = dq;
            detail::algorithm_core::center_of_mass_jacobian_columns(
                context, jacobian, jacobian_tangent);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const T* dq, T* jacobian, T* jacobian_tangent)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian_jvp(model.view(), workspace, q, dq, jacobian, jacobian_tangent);
    }

    /**
     * @brief Fused center-of-mass position and velocity JVP along `(dq, dv)`.
     */
    template <class T>
    void center_of_mass_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* dq, const T* dv, Vec3<T>& com,
        Vec3<T>& com_velocity, Vec3<T>& dcom, Vec3<T>& dcom_velocity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, v, static_cast<const T*>(nullptr));
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.dq_input = dq;
            context.dv_input = dv;
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            const T inv_mass = detail::algorithm_core::center_of_mass_jvp_primal<true, false>(
                context, com, &com_velocity, static_cast<Vec3<T>*>(nullptr));
            detail::algorithm_core::center_of_mass_jvp_tangent<true, false>(
                context, inv_mass, dcom, &dcom_velocity, static_cast<Vec3<T>*>(nullptr));
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* dq, const T* dv, Vec3<T>& com, Vec3<T>& com_velocity,
        Vec3<T>& dcom, Vec3<T>& dcom_velocity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        center_of_mass_jvp(
            model.view(), workspace, jvp, q, v, dq, dv, com, com_velocity, dcom, dcom_velocity);
    }

    /**
     * @brief Fused center-of-mass position, velocity, and classical acceleration JVP along
     * `(dq, dv, da)`.
     */
    template <class T>
    void center_of_mass_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, Vec3<T>& com, Vec3<T>& com_velocity, Vec3<T>& com_acceleration, Vec3<T>& dcom,
        Vec3<T>& dcom_velocity, Vec3<T>& dcom_acceleration)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context
                = detail::center_of_mass_dynamics_context<HasMimic>(model, workspace, v, a);
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            const T inv_mass = detail::algorithm_core::center_of_mass_jvp_primal<true, true>(
                context, com, &com_velocity, &com_acceleration);
            detail::algorithm_core::center_of_mass_jvp_tangent<true, true>(
                context, inv_mass, dcom, &dcom_velocity, &dcom_acceleration);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da, Vec3<T>& com,
        Vec3<T>& com_velocity, Vec3<T>& com_acceleration, Vec3<T>& dcom, Vec3<T>& dcom_velocity,
        Vec3<T>& dcom_acceleration)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        center_of_mass_jvp(model.view(), workspace, jvp, q, v, a, dq, dv, da, com, com_velocity,
            com_acceleration, dcom, dcom_velocity, dcom_acceleration);
    }

    /**
     * @brief Multi-tangent center-of-mass Jacobian JVP sharing one primal kinematics pass.
     *
     * `jacobian` has `nv * 3` entries (nullable); `jacobian_tangent` has `tangents.count * nv * 3`
     * entries (nullable).
     */
    template <class T>
    void center_of_mass_jacobian_jvp(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent)
    {
        detail::require_tangent_count(tangents.count, "center_of_mass_jacobian_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const std::size_t entries = static_cast<std::size_t>(model.nv) * 3;
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            if (jacobian != nullptr) {
                std::fill(jacobian, jacobian + entries, T(0));
                context.dq_input = nullptr;
                detail::algorithm_core::center_of_mass_jacobian_columns(
                    context, jacobian, static_cast<T*>(nullptr));
            }
            if (jacobian_tangent != nullptr) {
                for (int j = 0; j < tangents.count; ++j) {
                    T* out = jacobian_tangent + static_cast<std::size_t>(j) * entries;
                    std::fill(out, out + entries, T(0));
                    context.dq_input = tangents.dq_at(j, model.nv);
                    detail::algorithm_core::center_of_mass_jacobian_columns(
                        context, static_cast<T*>(nullptr), out);
                }
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T>& workspace, const T* q,
        const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian_jvp(
            model.view(), workspace, q, tangents, jacobian, jacobian_tangent);
    }

    /**
     * @brief Multi-tangent center-of-mass position JVP sharing one primal pass.
     *
     * `dcom` holds `tangents.count` `Vec3<T>` outputs.
     */
    template <class T>
    void center_of_mass_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const TangentGroup<T>& tangents, Vec3<T>& com,
        Vec3<T>* dcom)
    {
        detail::require_tangent_count(tangents.count, "center_of_mass_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            const T inv_mass = detail::algorithm_core::center_of_mass_jvp_primal<false, false>(
                context, com, static_cast<Vec3<T>*>(nullptr), static_cast<Vec3<T>*>(nullptr));
            if (dcom != nullptr) {
                for (int j = 0; j < tangents.count; ++j) {
                    context.dq_input = tangents.dq_at(j, model.nv);
                    detail::algorithm_core::center_of_mass_jvp_tangent<false, false>(context,
                        inv_mass, dcom[j], static_cast<Vec3<T>*>(nullptr),
                        static_cast<Vec3<T>*>(nullptr));
                }
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const TangentGroup<T>& tangents, Vec3<T>& com, Vec3<T>* dcom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        center_of_mass_jvp(model.view(), workspace, jvp, q, tangents, com, dcom);
    }

    /**
     * @brief Multi-tangent center-of-mass position and velocity JVP sharing one primal pass.
     *
     * `dcom` and `dcom_velocity` each hold `tangents.count` `Vec3<T>` outputs.
     */
    template <class T>
    void center_of_mass_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const TangentGroup<T>& tangents, Vec3<T>& com,
        Vec3<T>& com_velocity, Vec3<T>* dcom, Vec3<T>* dcom_velocity)
    {
        detail::require_tangent_count(tangents.count, "center_of_mass_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context = detail::center_of_mass_dynamics_context<HasMimic>(
                model, workspace, v, static_cast<const T*>(nullptr));
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            const T inv_mass = detail::algorithm_core::center_of_mass_jvp_primal<true, false>(
                context, com, &com_velocity, static_cast<Vec3<T>*>(nullptr));
            for (int j = 0; j < tangents.count; ++j) {
                context.dq_input = tangents.dq_at(j, model.nv);
                context.dv_input = tangents.dv_at(j, model.nv);
                Vec3<T> dcom_j { };
                Vec3<T> dvel_j { };
                detail::algorithm_core::center_of_mass_jvp_tangent<true, false>(context, inv_mass,
                    dcom_j, dcom_velocity != nullptr ? &dvel_j : static_cast<Vec3<T>*>(nullptr),
                    static_cast<Vec3<T>*>(nullptr));
                if (dcom != nullptr) {
                    dcom[j] = dcom_j;
                }
                if (dcom_velocity != nullptr) {
                    dcom_velocity[j] = dvel_j;
                }
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const TangentGroup<T>& tangents, Vec3<T>& com,
        Vec3<T>& com_velocity, Vec3<T>* dcom, Vec3<T>* dcom_velocity)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        center_of_mass_jvp(
            model.view(), workspace, jvp, q, v, tangents, com, com_velocity, dcom, dcom_velocity);
    }

    /**
     * @brief Multi-tangent center-of-mass position, velocity, and classical acceleration JVP
     * sharing one primal pass.
     *
     * `dcom`, `dcom_velocity`, and `dcom_acceleration` each hold `tangents.count` `Vec3<T>`
     * outputs.
     */
    template <class T>
    void center_of_mass_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* a, const TangentGroup<T>& tangents,
        Vec3<T>& com, Vec3<T>& com_velocity, Vec3<T>& com_acceleration, Vec3<T>* dcom,
        Vec3<T>* dcom_velocity, Vec3<T>* dcom_acceleration)
    {
        detail::require_tangent_count(tangents.count, "center_of_mass_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_positive_total_mass(model);
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            auto context
                = detail::center_of_mass_dynamics_context<HasMimic>(model, workspace, v, a);
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.tangent_velocity_data = jvp.tangent_velocity_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            const T inv_mass = detail::algorithm_core::center_of_mass_jvp_primal<true, true>(
                context, com, &com_velocity, &com_acceleration);
            for (int j = 0; j < tangents.count; ++j) {
                context.dq_input = tangents.dq_at(j, model.nv);
                context.dv_input = tangents.dv_at(j, model.nv);
                context.da_input = tangents.da_at(j, model.nv);
                Vec3<T> dcom_j { };
                Vec3<T> dvel_j { };
                Vec3<T> dacc_j { };
                detail::algorithm_core::center_of_mass_jvp_tangent<true, true>(context, inv_mass,
                    dcom_j, dcom_velocity != nullptr ? &dvel_j : static_cast<Vec3<T>*>(nullptr),
                    dcom_acceleration != nullptr ? &dacc_j : static_cast<Vec3<T>*>(nullptr));
                if (dcom != nullptr) {
                    dcom[j] = dcom_j;
                }
                if (dcom_velocity != nullptr) {
                    dcom_velocity[j] = dvel_j;
                }
                if (dcom_acceleration != nullptr) {
                    dcom_acceleration[j] = dacc_j;
                }
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    /** @brief Overload taking an owning `Model`. */
    template <class T>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* a, const TangentGroup<T>& tangents, Vec3<T>& com,
        Vec3<T>& com_velocity, Vec3<T>& com_acceleration, Vec3<T>* dcom, Vec3<T>* dcom_velocity,
        Vec3<T>* dcom_acceleration)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
#endif
        center_of_mass_jvp(model.view(), workspace, jvp, q, v, a, tangents, com, com_velocity,
            com_acceleration, dcom, dcom_velocity, dcom_acceleration);
    }

} // namespace articulus
