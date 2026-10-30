#pragma once

// clang-format off
/**
 * @file mass_matvec.hpp
 * @brief The mass matrix applied to a vector, without assembling the matrix.
 *
 * @details
 * @f$M(q)\,x@f$ for a given direction @f$x@f$, computed directly by CRBA's
 * own defining recursion generalized from one basis column to an arbitrary
 * vector, in one @f$O(N_b)@f$ tree pass -- without ever assembling the
 * @f$n_v\times n_v@f$ matrix `crba()` would need for the same product. This
 * is exactly what `rnea_jvp` already computes for a direction with `dq = dv
 * = 0` and `da = x` (RNEA is affine in the acceleration argument, so that
 * JVP reduces to exactly @f$M(q)x@f$); this entry point is a dedicated,
 * cheaper specialization that skips the (then provably zero) velocity
 * tangent and the primal `rnea()` pass entirely, needing only `q` and `x`.
 *
 * @guide{math,Section "Mass-matrix products"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/mass_matvec.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>

namespace articulus
{

    namespace detail
    {

        template <bool HasMimic, class T>
        void mass_matvec_impl(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* x, T* Mx)
        {
            DynamicsContext<T, HasMimic> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            context.da_input = x;
            context.tangent_acceleration_data = jvp.tangent_acceleration_data();
            context.tangent_force_data = jvp.tangent_force_data();
            context.dtau_output = Mx;
            algorithm_core::mass_matrix_vector_product(context);
        }

        template <class T>
        void mass_matvec_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            JvpWorkspace<T>& jvp, const T* q, const T* x, T* Mx)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            if (model.nmimic > 0) {
                mass_matvec_impl<true>(model, workspace, jvp, x, Mx);
            } else {
                mass_matvec_impl<false>(model, workspace, jvp, x, Mx);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)\,x@f$ directly, without assembling @f$M@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`); only its acceleration and
     *        force tangent arrays are touched.
     * @param q Configuration, length `nq`.
     * @param x Input vector, length `nv`.
     * @param Mx Output @f$M(q)x@f$, length `nv`.
     *
     * @impl
     * One forward+backward tree pass over `a_i = X_i a_{p(i)} + S_i x_i`,
     * `f_i = I_i a_i`, `(Mx)_i = S_i^T f_i`; see `detail/core/mass_matvec.hpp`.
     * No velocity, bias, gravity, or external-force state is read or
     * computed, since @f$M@f$ depends only on @f$q@f$.
     *
     * @complexity @f$O(N_b)@f$ regardless of tree shape.
     *
     * @hint
     * Exact check without finite differences (CRBA's own mass-matrix identity,
     * since `M` is linear, not approximated): `mass_matvec(..., x, Mx)` equals
     * `rnea(q, 0, x, tau) - rnea(q, 0, 0, tau0); Mx = tau - tau0`, and equals
     * `rnea_jvp(q, v, a, dq=0, dv=0, da=x, tau, dtau).dtau` for any `(v, a)`.
     *
     * @see crba, rnea_jvp
     * @guide{math,Section "Mass-matrix products"}
     */
    // clang-format on
    template <class T>
    void mass_matvec(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* x, T* Mx)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv), "x input");
        detail::require_buffer(Mx, static_cast<std::size_t>(model.nv), "Mx output");
#endif
        detail::mass_matvec_unchecked(model, workspace, jvp, q, x, Mx);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `mass_matvec(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void mass_matvec(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* x, T* Mx)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_jvp_workspace(model, jvp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv()), "x input");
        detail::require_buffer(Mx, static_cast<std::size_t>(model.nv()), "Mx output");
#endif
        detail::mass_matvec_unchecked(model.view(), workspace, jvp, q, x, Mx);
    }

} // namespace articulus
