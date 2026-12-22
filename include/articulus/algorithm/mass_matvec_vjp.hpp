#pragma once

// clang-format off
/**
 * @file mass_matvec_vjp.hpp
 * @brief Reverse-mode (vector-Jacobian product) companions to mass_matvec/inverse_mass_matvec.
 *
 * @details
 * `mass_matvec(q, x)` computes @f$y=M(q)x@f$ and `inverse_mass_matvec(q, x)` computes
 * @f$z=M(q)^{-1}x@f$; both are matrix-free matrix-vector products, linear in
 * `x` but nonlinear in `q`. This file adds their reverse-mode companions:
 * given a cotangent on the output, the cotangents on both `q` and `x`.
 *
 * @math
 * `mass_matvec_vjp`: @f$M(q)x=\mathrm{RNEA}_0(q,0,x)@f$, RNEA without gravity (at @f$v=0@f$
 * there is no velocity-product bias, the joints' damping and friction vanish, and their armature
 * adds @f$Ax@f$, which is part of @f$M@f$), so @f$\bar q@f$ and @f$\bar x@f$ are exactly
 * `rnea_vjp`'s own @f$\bar q@f$ and @f$\bar a@f$ for that one call, seeded with @f$\bar y@f$.
 *
 * `inverse_mass_matvec_vjp`: from @f$M(q)z(q)\equiv x@f$ (x held fixed), differentiating gives
 * @f$M(q)\,dz=-(dM/dq[dq])\,z@f$, so @f$dz=-M(q)^{-1}(dM/dq[dq])z@f$; pairing with
 * @f$\bar z@f$ and setting @f$\bar w:=M(q)^{-1}\bar z@f$ (another `inverse_mass_matvec` call) gives
 * @f$\bar z^{\mathsf T} dz=-\bar w^{\mathsf T}(dM/dq[dq])z@f$, the right side being exactly
 * `mass_matvec_vjp`'s own @f$\bar q@f$ (at @f$x=z@f$, output cotangent @f$\bar w@f$), negated.
 * @f$\bar x=\bar w@f$ directly (@f$\partial z/\partial x=M(q)^{-1}@f$, symmetric).
 *
 * @hint
 * Verified against the adjoint dot-product identity using finite differences of
 * `mass_matvec`/`inverse_mass_matvec` themselves (no independent dense `dM/dq` oracle exists in this
 * library, since nothing else needs that third-order tensor).
 *
 * @guide{math,Section "Mass-matrix products"}
 */
// clang-format on

#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Reverse-mode companion to `mass_matvec`: given @f$\bar y@f$ (a cotangent on
     * @f$y=M(q)x@f$), compute @f$\bar q@f$ and @f$\bar x@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param vjp VJP scratch paired with `model` (see `VjpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param x Input vector, length `nv`.
     * @param y_bar Cotangent on `y`, length `nv`.
     * @param y Output @f$y=M(q)x@f$, length `nv` (same as `mass_matvec(..., x, y)`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), length `nv`.
     * @param x_bar Output cotangent on `x`, length `nv`.
     *
     * @impl One `rnea_vjp` pass at @f$(q,v=0,a=x)@f$ without gravity, seeded with `y_bar`;
     * see the file-level @math note for the identity. @f$O(N_b)@f$, no `crba`/dense `M` ever
     * assembled.
     *
     * @see mass_matvec, inverse_mass_matvec_vjp, rnea_vjp
     * @guide{math,Section "Mass-matrix products"}
     */
    // clang-format on
    template <class T>
    void mass_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv), "x input");
        detail::require_buffer(y_bar, static_cast<std::size_t>(model.nv), "y_bar input");
        detail::require_buffer(y, static_cast<std::size_t>(model.nv), "y output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(x_bar, static_cast<std::size_t>(model.nv), "x_bar output");
#endif
        detail::rnea_vjp_unchecked(model, workspace, vjp, q, vjp.mass_zero.data(), x, y_bar,
            static_cast<const SpatialForce<T>*>(nullptr), y, q_bar, vjp.mass_v_bar.data(), x_bar,
            static_cast<const ContactForces<T>*>(nullptr), false);
    }

    /** @overload */
    template <class T>
    void mass_matvec_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        mass_matvec_vjp(model.view(), workspace, vjp, q, x, y_bar, y, q_bar, x_bar);
    }

    // clang-format off
    /**
     * @brief Reverse-mode companion to `inverse_mass_matvec`: given @f$\bar z@f$ (a cotangent on
     * @f$z=M(q)^{-1}x@f$), compute @f$\bar q@f$ and @f$\bar x@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model` (overwritten; not a cache of results).
     * @param vjp VJP scratch paired with `model` (see `VjpWorkspace`).
     * @param q Configuration, length `nq`.
     * @param x Input vector, length `nv`.
     * @param z_bar Cotangent on `z`, length `nv`.
     * @param z Output @f$z=M(q)^{-1}x@f$, length `nv` (same as `inverse_mass_matvec(..., x, z)`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), length `nv`.
     * @param x_bar Output cotangent on `x`, length `nv`.
     *
     * @impl One forward kinematics pass and one position-only ABA factorization reused across both
     * linear solves (`z` and @f$\bar w=M(q)^{-1}\bar z@f$, which is also `x_bar` directly),
     * followed by one gravity-free `rnea_vjp` pass reusing the same kinematics with `z` as `a` and
     * @f$\bar w@f$ as output cotangent, negated; see the file-level @math note. @f$O(N_b)@f$, no
     * `inverse_mass_matrix`/dense @f$M^{-1}@f$ ever assembled.
     *
     * @see inverse_mass_matvec, mass_matvec_vjp, aba_vjp
     * @guide{math,Section "Mass-matrix products"}
     */
    // clang-format on
    template <class T>
    void inverse_mass_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(x, static_cast<std::size_t>(model.nv), "x input");
        detail::require_buffer(z_bar, static_cast<std::size_t>(model.nv), "z_bar input");
        detail::require_buffer(z, static_cast<std::size_t>(model.nv), "z output");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar output");
        detail::require_buffer(x_bar, static_cast<std::size_t>(model.nv), "x_bar output");
#endif
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, q, workspace);
        const auto run = [&](auto mimic) {
            constexpr bool HasMimic = decltype(mimic)::value;
            try {
                auto context = detail::make_inverse_mass_context<HasMimic>(model, workspace,
                    vjp.mass_solve_force_data(), vjp.mass_solve_acceleration_data());
                detail::factor_inverse_mass_aba<HasMimic>(context);
                detail::solve_inverse_mass_from_factors<HasMimic>(context, model.nv, x, z);
                detail::solve_inverse_mass_from_factors<HasMimic>(context, model.nv, z_bar, x_bar);
            } catch (...) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                std::fill(z, z + nv, nan);
                std::fill(q_bar, q_bar + nv, nan);
                std::fill(x_bar, x_bar + nv, nan);
                throw;
            }
            detail::rnea_vjp_impl<HasMimic>(model, workspace, vjp, vjp.mass_zero.data(), z, x_bar,
                static_cast<const SpatialForce<T>*>(nullptr), vjp.mass_y.data(), q_bar,
                vjp.mass_v_bar.data(), vjp.mass_x_bar.data(),
                static_cast<const ContactForces<T>*>(nullptr), false);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
        for (std::size_t i = 0; i < nv; ++i) {
            q_bar[i] = -q_bar[i];
        }
    }

    /** @overload */
    template <class T>
    void inverse_mass_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_vjp_workspace(model, vjp);
#endif
        inverse_mass_matvec_vjp(model.view(), workspace, vjp, q, x, z_bar, z, q_bar, x_bar);
    }

} // namespace articulus
