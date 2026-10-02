#pragma once

// clang-format off
/**
 * @file mass_matrix_inverse_jvp.hpp
 * @brief The inverse mass matrix applied to a vector, without assembling it.
 *
 * @details
 * @f$M(q)^{-1}x@f$ for a given direction @f$x@f$, in one @f$O(N_b)@f$ matrix-free
 * solve -- without ever assembling the dense @f$n_v\times n_v@f$ `Minv`
 * `mass_matrix_inverse()` would need for the same product. This is `aba_jvp`'s own
 * chain rule, @f$d(\ddot q)=M(q)^{-1}(d\tau-g)@f$, specialized to @f$dq=dv=0@f$: `g`
 * (RNEA-JVP) is then identically zero (no velocity, no primal `rnea()` pass), leaving
 * exactly the matrix-free solve against the position-only articulated-inertia
 * factorization `mass_matrix_inverse()` itself already builds
 * (`initialize_aba_position_only`/`backward_aba_position_only`, or their clustered
 * mimic counterpart) -- cheaper than `mass_matrix_inverse()` itself, which still has
 * to assemble the dense `n_v x n_v` output via three additional world-frame passes
 * this entry point skips entirely.
 *
 * @guide{Section "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/mass_matrix_inverse.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <limits>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void mass_matrix_inverse_jvp_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* x, T* Mx)
        {
            DynamicsContext<T, HasMimic> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            context.articulated_inertia_data = workspace.articulated_inertia.data();
            context.articulated_U_data = workspace.articulated_U.data();
            context.articulated_D_factor_data = workspace.articulated_D_factor.data();
            context.articulated_D_inverse_scalar_data
                = workspace.articulated_D_inverse_scalar.data();
            context.articulated_u_data = workspace.articulated_u.data();
            context.tangent_force_data = jvp.tangent_force_data();
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();

            bool succeeded;
            if constexpr (HasMimic) {
                auto& scratch = workspace.mimic_aba;
                context.mimic_ub_data = scratch.ub.data();
                context.mimic_ustar_data = scratch.ustar.data();
                context.mimic_dacc_data = scratch.dacc.data();
                context.mimic_dstar_data = scratch.dstar.data();
                context.mimic_eacc_data = scratch.eacc.data();
                context.mimic_estar_data = scratch.estar.data();
                context.mimic_value_data = scratch.value.data();
                context.mimic_tmp_data = scratch.tmp.data();
                context.mimic_sq_offset_data = scratch.sq_offset.data();
                algorithm_core::initialize_aba_position_only(context);
                algorithm_core::initialize_mimic_clusters(context);
                succeeded = algorithm_core::backward_aba_clustered<false>(context);
            } else {
                algorithm_core::initialize_aba_position_only(context);
                succeeded = algorithm_core::backward_aba_position_only(context);
            }
            if (!succeeded) {
                context.handle_aba_failure(0);
            }

            // The residual that aba_jvp's solve would eliminate, dtau - g, is
            // exactly x here (dq = dv = 0 makes g identically zero): copy it
            // into Mx and alias dtau_output/ddq_output to the same buffer,
            // the same "answer buffer doubles as scratch" trick aba_jvp uses
            // (every later write only follows reads already done with it).
            const int nv = model.nv;
            for (int i = 0; i < nv; ++i) {
                Mx[i] = x[i];
            }
            context.dtau_output = Mx;
            context.ddq_output = Mx;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                algorithm_core::solve_mass_from_aba_factors(context);
            }
        }

        template <class T>
        void mass_matrix_inverse_jvp_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* x, T* Mx)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            try {
                if (model.nmimic > 0) {
                    mass_matrix_inverse_jvp_impl<true>(model, workspace, jvp, x, Mx);
                } else {
                    mass_matrix_inverse_jvp_impl<false>(model, workspace, jvp, x, Mx);
                }
            } catch (...) {
                std::fill(Mx, Mx + model.nv, std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)^{-1}x@f$ directly, without assembling @f$M^{-1}@f$.
     *
     * @param model Articulated model (mimic joints are supported).
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`); only its acceleration and
     *        force tangent arrays are touched.
     * @param q Configuration, length `nq`.
     * @param x Input vector, length `nv`.
     * @param Mx Output @f$M(q)^{-1}x@f$, length `nv`.
     *
     * @impl
     * The position-only articulated-inertia factorization `mass_matrix_inverse()` itself
     * builds (`initialize_aba_position_only`/`backward_aba_position_only`, or for a mimic
     * model its constraint-embedding cluster counterpart), followed by `aba_jvp`'s own
     * matrix-free backward+forward solve against that factorization -- no new recursion,
     * since @f$dq=dv=0@f$ already makes RNEA-JVP's contribution vanish identically.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape; cheaper than `mass_matrix_inverse()`,
     * which assembles the full @f$n_v\times n_v@f$ output.
     *
     * @hint
     * Exact check without finite differences (@f$M^{-1}@f$ is linear, not approximated):
     * equals `mass_matrix_inverse(..., Minv); Minv . x` and equals
     * `aba_jvp(q, v, tau, dq=0, dv=0, dtau=x, qddot, dqddot).dqddot` for any `(v, tau)`.
     *
     * @see mass_matrix_inverse, aba_jvp, crba_jvp
     * @guide{Section "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void mass_matrix_inverse_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, T* Mx)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv), "x input");
        detail::require_buffer(Mx, static_cast<std::size_t>(model.nv), "Mx output");
#endif
        detail::mass_matrix_inverse_jvp_unchecked(model, workspace, jvp, q, x, Mx);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to
     *  `mass_matrix_inverse_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void mass_matrix_inverse_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, T* Mx)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv()), "x input");
        detail::require_buffer(Mx, static_cast<std::size_t>(model.nv()), "Mx output");
#endif
        detail::mass_matrix_inverse_jvp_unchecked(model.view(), workspace, jvp, q, x, Mx);
    }

} // namespace articulus
