#pragma once

// clang-format off
/**
 * @file center_of_mass.hpp
 * @brief Total mass, center of mass (position, velocity, acceleration) and its Jacobian.
 *
 * All quantities are in the world frame. The fixed universe (body 0) carries no mass.
 * The COM Jacobian is @f$3\times n_v@f$, column-major: entry @f$(r,k)@f$ is `output[3 * k + r]`.
 * Mimic joints are folded into the Jacobian columns of their sources, so it always has the
 * public @f$n_v@f$ columns.
 *
 * @details
 * @math
 * With link masses @f$m_i@f$, COMs @f$c_i@f$ (body frame) and body poses
 * @f$({}^{W}R_i,{}^{W}t_i)@f$, the total mass is @f$M=\sum_i m_i@f$ and
 * @f[ p_{\mathrm{com}}=\frac1M\sum_i m_i\left({}^{W}t_i+{}^{W}R_ic_i\right) . @f]
 * The velocity and the *classical* acceleration are the mass-weighted means of those of the
 * COM points. With the body spatial velocity @f$(\omega,v)@f$ and spatial acceleration
 * @f$(\alpha,A)@f$ in body axes, a body-fixed point @f$c@f$ has
 * @f[ v_c=v+\omega\times c,\qquad
 *     a_c=A+\omega\times v+\alpha\times c+\omega\times(\omega\times c), @f]
 * which are rotated to world axes before averaging.
 *
 * The Jacobian is @f$\dot p_{\mathrm{com}}=J_{\mathrm{com}}v@f$. A joint column
 * @f$s=(\omega,v_0)@f$ (world axes, world origin) moves the whole subtree of its body, so with
 * the subtree mass @f$m_j@f$ and moment @f$\mu_j=\sum_{i\in\mathrm{sub}(j)}m_ip_i@f$
 * @f[ J_{\mathrm{com},k}=\frac1M\left(m_jv_0+\omega\times\mu_j\right) . @f]
 * Its time derivative @f$\dot J_{\mathrm{com}}@f$ satisfies
 * @f$\ddot p_{\mathrm{com}}=J_{\mathrm{com}}a+\dot J_{\mathrm{com}}v@f$ (see docs/articulus_math.pdf).
 *
 * @impl One backward pass accumulates the subtree masses and moments, one loop over the joint
 * columns assembles the Jacobian.
 * @complexity @f$O(N_b+n_v)@f$.
 *
 * @guide{math,Section "Center of mass and Jacobian time derivatives"}
 *
 * The tangents are in `center_of_mass_jvp.hpp` and the cotangents in `center_of_mass_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/center_of_mass_context.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T, bool WithVelocity, bool WithAcceleration>
        void center_of_mass_state_impl(const ModelView<T>& model, Workspace<T>& workspace,
            Vec3<T>* com, Vec3<T>* velocity, Vec3<T>* acceleration)
        {
            CenterOfMassContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), false, workspace.v.data(),
                workspace.joint_jacobian_rate.data(), false, workspace.a.data(),
                workspace.com_subtree_mass.data(), workspace.com_subtree_moment.data(),
                workspace.com_subtree_moment_rate.data() };
            algorithm_core::center_of_mass_state<decltype(context), WithVelocity, WithAcceleration>(
                context, *com, velocity, acceleration);
        }

        template <bool HasMimic, class T>
        void com_jacobian_impl(const ModelView<T>& model, Workspace<T>& workspace, T* output)
        {
            CenterOfMassContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(),
                workspace.has_jacobian_rates(), workspace.a.data(),
                workspace.com_subtree_mass.data(), workspace.com_subtree_moment.data(),
                workspace.com_subtree_moment_rate.data() };
            algorithm_core::compute_com_jacobian(context, output);
        }

        template <bool HasMimic, class T>
        void com_jacobian_derivative_impl(
            const ModelView<T>& model, Workspace<T>& workspace, T* output)
        {
            CenterOfMassContext<T, HasMimic> context { model, nullptr, workspace.Xup.data(),
                workspace.pose.data(), workspace.joint_jacobian.data(), workspace.has_jacobians(),
                workspace.v.data(), workspace.joint_jacobian_rate.data(),
                workspace.has_jacobian_rates(), workspace.a.data(),
                workspace.com_subtree_mass.data(), workspace.com_subtree_moment.data(),
                workspace.com_subtree_moment_rate.data() };
            algorithm_core::compute_com_jacobian_derivative(context, output);
        }

        template <class T>
        void compute_com_jacobian(const ModelView<T>& model, Workspace<T>& workspace, T* output)
        {
            require_positive_total_mass(model);
            if (model.nmimic > 0) {
                com_jacobian_impl<true>(model, workspace, output);
            } else {
                com_jacobian_impl<false>(model, workspace, output);
            }
        }

        template <class T>
        void compute_com_jacobian_derivative(
            const ModelView<T>& model, Workspace<T>& workspace, T* output)
        {
            require_positive_total_mass(model);
            if (model.nmimic > 0) {
                com_jacobian_derivative_impl<true>(model, workspace, output);
            } else {
                com_jacobian_derivative_impl<false>(model, workspace, output);
            }
        }

        template <class T, bool WithVelocity, bool WithAcceleration>
        void compute_center_of_mass(const ModelView<T>& model, Workspace<T>& workspace,
            Vec3<T>* com, Vec3<T>* velocity, Vec3<T>* acceleration)
        {
            require_positive_total_mass(model);
            if (model.nmimic > 0) {
                center_of_mass_state_impl<true, T, WithVelocity, WithAcceleration>(
                    model, workspace, com, velocity, acceleration);
            } else {
                center_of_mass_state_impl<false, T, WithVelocity, WithAcceleration>(
                    model, workspace, com, velocity, acceleration);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Total mass of the model, @f$\sum_i m_i@f$ over all bodies (the universe excluded).
     * @complexity @f$O(N_b)@f$.
     */
    // clang-format on
    template <class T> T total_mass(const ModelView<T>& model)
    {
        T total { };
        for (int body = 1; body < model.njoints; ++body) {
            total += model.inertia[body].mass;
        }
        return total;
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `total_mass(model.view())`.
     */
    // clang-format on
    template <class T> T total_mass(const Model<T>& model) { return total_mass(model.view()); }

    // clang-format off
    /**
     * @brief Center-of-mass position in the world frame for configuration `q`.
     *
     * Computes the body poses (and caches them in `workspace`).
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param com Output, world position of the COM.
     * @math @f$p_{\mathrm{com}}=\frac1M\sum_i m_i({}^{W}t_i+{}^{W}R_ic_i)@f$.
     * @complexity @f$O(N_b)@f$.
     */
    // clang-format on
    template <class T>
    void center_of_mass(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, Vec3<T>* com)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(com, 1, "COM output");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        detail::compute_center_of_mass<T, false, false>(model, workspace, com, nullptr, nullptr);
    }

    // clang-format off
    /**
     * @overload
     * @brief Center-of-mass position and velocity for `(q, v)`.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param com Output, world position of the COM.
     * @param vcom Output, world velocity of the COM, @f$\dot p_{\mathrm{com}}=J_{\mathrm{com}}v@f$.
     */
    // clang-format on
    template <class T>
    void center_of_mass(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        Vec3<T>* com, Vec3<T>* vcom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(com, 1, "COM output");
        detail::require_buffer(vcom, 1, "COM velocity output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_center_of_mass<T, true, false>(model, workspace, com, vcom, nullptr);
    }

    // clang-format off
    /**
     * @overload
     * @brief Center-of-mass position, velocity and acceleration for `(q, v, a)`.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param a Generalized acceleration, length `nv`.
     * @param com Output, world position of the COM.
     * @param vcom Output, world velocity of the COM.
     * @param acom Output, world *classical* acceleration of the COM,
     * @f$\ddot p_{\mathrm{com}}=J_{\mathrm{com}}a+\dot J_{\mathrm{com}}v@f$. The universe is at
     * rest (no gravity offset).
     */
    // clang-format on
    template <class T>
    void center_of_mass(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(com, 1, "COM output");
        detail::require_buffer(vcom, 1, "COM velocity output");
        detail::require_buffer(acom, 1, "COM acceleration output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        detail::compute_accelerations(model, workspace, a);
        workspace.mark_body_accelerations();
        detail::compute_center_of_mass<T, true, true>(model, workspace, com, vcom, acom);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass(const Model<T>& model, Workspace<T>& workspace, const T* q, Vec3<T>* com)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass(model.view(), workspace, q, com);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        Vec3<T>* com, Vec3<T>* vcom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass(model.view(), workspace, q, v, com, vcom);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* a, Vec3<T>* com, Vec3<T>* vcom, Vec3<T>* acom)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass(model.view(), workspace, q, v, a, com, vcom, acom);
    }

    // clang-format off
    /**
     * @brief Center-of-mass Jacobian from body poses already in `workspace`.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param output Dense @f$3\times n_v@f$ column-major output (`output[3 * k + r]`).
     *
     * Requires valid body poses. A valid joint-Jacobian cache (`compute_jacobians`) is reused.
     * @math @f$\dot p_{\mathrm{com}}=J_{\mathrm{com}}v@f$; see the file documentation.
     * @complexity @f$O(N_b+n_v)@f$.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian(const ModelView<T>& model, Workspace<T>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_poses(workspace, 1);
        detail::require_buffer(
            output, static_cast<std::size_t>(3) * model.nv, "COM Jacobian output");
#endif
        detail::compute_com_jacobian(model, workspace, output);
    }

    // clang-format off
    /**
     * @overload
     * @brief Center-of-mass Jacobian from a configuration (computes all body poses).
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            output, static_cast<std::size_t>(3) * model.nv, "COM Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        workspace.mark_body_poses();
        detail::compute_com_jacobian(model, workspace, output);
    }

    // clang-format off
    /**
     * @brief Time derivative of the center-of-mass Jacobian from cached poses and velocities.
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param output Dense @f$3\times n_v@f$ column-major output.
     *
     * Requires valid body poses and velocities (`forward_velocities`).
     * @math @f$\ddot p_{\mathrm{com}}=J_{\mathrm{com}}a+\dot J_{\mathrm{com}}v@f$, and
     * @f$\dot J_{\mathrm{com}}v@f$ is the COM acceleration for zero joint acceleration.
     * @complexity @f$O(N_b+n_v)@f$.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_time_derivative(
        const ModelView<T>& model, Workspace<T>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_body_velocities(workspace, 1);
        detail::require_buffer(
            output, static_cast<std::size_t>(3) * model.nv, "COM Jacobian output");
#endif
        detail::compute_com_jacobian_derivative(model, workspace, output);
    }

    // clang-format off
    /**
     * @overload
     * @brief Time derivative of the COM Jacobian for `(q, v)` (computes poses and velocities).
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_time_derivative(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(
            output, static_cast<std::size_t>(3) * model.nv, "COM Jacobian output");
#endif
        detail::compute_kinematics(model, q, workspace);
        detail::compute_velocities(model, workspace, v);
        workspace.mark_body_velocities();
        detail::compute_com_jacobian_derivative(model, workspace, output);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian(const Model<T>& model, Workspace<T>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian(model.view(), workspace, output);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass_jacobian(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian(
        const Model<T>& model, Workspace<T>& workspace, const T* q, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian(model.view(), workspace, q, output);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_time_derivative(
        const Model<T>& model, Workspace<T>& workspace, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian_time_derivative(model.view(), workspace, output);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `center_of_mass_jacobian_time_derivative(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void center_of_mass_jacobian_time_derivative(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        center_of_mass_jacobian_time_derivative(model.view(), workspace, q, v, output);
    }

    namespace detail
    {

        // The context of the COM derivatives, which share the dynamics recursions' per-body arrays.
        template <bool HasMimic, class T>
        DynamicsContext<T, HasMimic> center_of_mass_dynamics_context(
            const ModelView<T>& model, Workspace<T>& workspace, const T* v, const T* a)
        {
            return DynamicsContext<T, HasMimic> { model, v, a, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data() };
        }

    } // namespace detail

} // namespace articulus
