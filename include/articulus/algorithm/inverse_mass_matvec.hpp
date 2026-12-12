#pragma once

// clang-format off
/**
 * @file inverse_mass_matvec.hpp
 * @brief The inverse mass matrix applied to a vector, without assembling it.
 *
 * @details
 * @f$M(q)^{-1}x@f$ for a given direction @f$x@f$, in one @f$O(N_b)@f$ matrix-free
 * solve -- without ever assembling the dense @f$n_v\times n_v@f$ `Minv`
 * `inverse_mass_matrix()` would need for the same product. This is `aba_jvp`'s own
 * chain rule, @f$d(\ddot q)=M(q)^{-1}(d\tau-g)@f$, specialized to @f$dq=dv=0@f$: `g`
 * (RNEA-JVP) is then identically zero (no velocity, no primal `rnea()` pass), leaving
 * exactly the matrix-free solve against the position-only articulated-inertia
 * factorization `inverse_mass_matrix()` itself already builds
 * (`initialize_aba_position_only`/`backward_aba_position_only`, or their clustered
 * mimic counterpart) -- cheaper than `inverse_mass_matrix()` itself, which still has
 * to assemble the dense `n_v x n_v` output via three additional world-frame passes
 * this entry point skips entirely.
 *
 * @guide{math,Section "Mass-matrix products"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <limits>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        DynamicsContext<T, HasMimic> make_inverse_mass_context(const ModelView<T>& model,
            Workspace<T>& workspace, SpatialForce<T>* tangent_force,
            SpatialMotion<T>* tangent_acceleration)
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
            context.tangent_force_data = tangent_force;
            context.tangent_acceleration_data = tangent_acceleration;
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
            }
            return context;
        }

        template <bool HasMimic, class T>
        void factor_inverse_mass_aba(DynamicsContext<T, HasMimic>& context)
        {
            bool succeeded;
            if constexpr (HasMimic) {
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
        }

        template <bool HasMimic, class T>
        void solve_inverse_mass_from_factors(
            DynamicsContext<T, HasMimic>& context, int nv, const T* x, T* z)
        {
            // The residual that aba_jvp's solve would eliminate, dtau - g, is
            // exactly x here (dq = dv = 0 makes g identically zero): copy it
            // into z and alias dtau_output/ddq_output to the same buffer,
            // the same "answer buffer doubles as scratch" trick aba_jvp uses
            // (every later write only follows reads already done with it).
            for (int i = 0; i < nv; ++i) {
                z[i] = x[i];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                algorithm_core::solve_mass_from_aba_factors(context);
            }
        }

        template <bool HasMimic, class T>
        void inverse_mass_matvec_impl(const ModelView<T>& model, Workspace<T>& workspace,
            SpatialForce<T>* tangent_force, SpatialMotion<T>* tangent_acceleration, const T* x,
            T* z)
        {
            auto context = make_inverse_mass_context<HasMimic>(
                model, workspace, tangent_force, tangent_acceleration);
            factor_inverse_mass_aba<HasMimic>(context);
            solve_inverse_mass_from_factors<HasMimic>(context, model.nv, x, z);
        }

        template <class T>
        void inverse_mass_matvec_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            SpatialForce<T>* tangent_force, SpatialMotion<T>* tangent_acceleration, const T* q,
            const T* x, T* z)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            try {
                if (model.nmimic > 0) {
                    inverse_mass_matvec_impl<true>(
                        model, workspace, tangent_force, tangent_acceleration, x, z);
                } else {
                    inverse_mass_matvec_impl<false>(
                        model, workspace, tangent_force, tangent_acceleration, x, z);
                }
            } catch (...) {
                std::fill(z, z + model.nv, std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

        template <class T>
        void inverse_mass_matvec_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* x, T* z)
        {
            inverse_mass_matvec_unchecked(model, workspace, jvp.tangent_force_data(),
                jvp.tangent_acceleration_data(), q, x, z);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ directly, without assembling @f$M^{-1}@f$.
     *
     * @param model Articulated model (mimic joints are supported).
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`); only its acceleration and
     *        force tangent arrays are touched.
     * @param q Configuration, length `nq`.
     * @param x Input vector, length `nv`.
     * @param z Output @f$M(q)^{-1}x@f$, length `nv`.
     *
     * @impl
     * The position-only articulated-inertia factorization `inverse_mass_matrix()` itself
     * builds (`initialize_aba_position_only`/`backward_aba_position_only`, or for a mimic
     * model its constraint-embedding cluster counterpart), followed by `aba_jvp`'s own
     * matrix-free backward+forward solve against that factorization -- no new recursion,
     * since @f$dq=dv=0@f$ already makes RNEA-JVP's contribution vanish identically.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape; cheaper than `inverse_mass_matrix()`,
     * which assembles the full @f$n_v\times n_v@f$ output.
     *
     * @hint
     * Exact check without finite differences (@f$M^{-1}@f$ is linear, not approximated):
     * equals `inverse_mass_matrix(..., Minv); Minv . x` and equals
     * `aba_jvp(q, v, tau, dq=0, dv=0, dtau=x, a, da).da` for any `(v, tau)`.
     *
     * @see inverse_mass_matrix, aba_jvp, mass_matvec
     * @guide{math,Section "Mass-matrix products"}
     */
    // clang-format on
    template <class T>
    void inverse_mass_matvec(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* x, T* z)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv), "x input");
        detail::require_buffer(z, static_cast<std::size_t>(model.nv), "z output");
#endif
        detail::inverse_mass_matvec_unchecked(model, workspace, jvp, q, x, z);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to
     *  `inverse_mass_matvec(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void inverse_mass_matvec(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* x, T* z)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv()), "x input");
        detail::require_buffer(z, static_cast<std::size_t>(model.nv()), "z output");
#endif
        detail::inverse_mass_matvec_unchecked(model.view(), workspace, jvp, q, x, z);
    }

} // namespace articulus
