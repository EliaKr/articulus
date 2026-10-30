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
 * `mass_matvec_vjp`: @f$M(q)x=\mathrm{RNEA}(q,0,x)-\mathrm{RNEA}(q,0,0)@f$ (RNEA is affine
 * in its acceleration argument, and at @f$v=0@f$ there is no velocity-product bias), so
 * @f$\bar q@f$ is exactly the difference of `rnea_vjp`'s own @f$\bar q@f$ output for those
 * two calls (both seeded with the same @f$\bar y@f$), and @f$\bar x@f$ is exactly the
 * first call's own @f$\bar a@f$ output (RNEA's @f$a@f$-derivative is @f$M(q)@f$ at either
 * point, since it does not depend on @f$a@f$ at all).
 *
 * `inverse_mass_matvec_vjp`: from @f$M(q)z(q)\equiv x@f$ (x held fixed), differentiating gives
 * @f$M(q)\,dz=-(dM/dq\cdot dq)\,z@f$, so @f$dz=-M(q)^{-1}(dM/dq\cdot dq)z@f$; pairing with
 * @f$\bar z@f$ and setting @f$\bar w:=M(q)^{-1}\bar z@f$ (another `inverse_mass_matvec` call) gives
 * @f$\bar z\cdot dz=-\bar w\cdot(dM/dq\cdot dq)z@f$, the right side being exactly
 * `mass_matvec_vjp`'s own @f$\bar q@f$ (at @f$x=z@f$, output cotangent @f$\bar w@f$), negated.
 * @f$\bar x=\bar w@f$ directly (@f$\partial z/\partial x=M(q)^{-1}@f$, symmetric).
 *
 * @hint
 * Verified against the adjoint dot-product identity using finite differences of
 * `mass_matvec`/`inverse_mass_matvec` themselves (no independent dense `dM/dq` oracle exists in this
 * library, since nothing else needs that third-order tensor).
 *
 * @guide{Section "Analytical derivatives"}
 */
// clang-format on

#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

#include <vector>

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
     * @impl Two `rnea_vjp` calls at @f$(q,v=0,a=x)@f$ and @f$(q,v=0,a=0)@f$, both seeded
     * with `y_bar`; see the file-level @math note for the identity. @f$O(N_b)@f$, no
     * `crba`/dense `M` ever assembled.
     *
     * @see mass_matvec, inverse_mass_matvec_vjp, rnea_vjp
     * @guide{Section "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void mass_matvec_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> zero(nv, T(0));
        std::vector<T> tau1(nv), v_bar1(nv);
        rnea_vjp(model, workspace, vjp, q, zero.data(), x, y_bar, tau1.data(), q_bar, v_bar1.data(),
            x_bar);
        std::vector<T> tau0(nv), q_bar0(nv), v_bar0(nv), a_bar0(nv);
        rnea_vjp(model, workspace, vjp, q, zero.data(), zero.data(), y_bar, tau0.data(),
            q_bar0.data(), v_bar0.data(), a_bar0.data());
        for (std::size_t i = 0; i < nv; ++i) {
            y[i] = tau1[i] - tau0[i];
            q_bar[i] -= q_bar0[i];
        }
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
     * @impl Two `inverse_mass_matvec` calls (for `z` and for @f$\bar w=M(q)^{-1}\bar z@f$, which is
     * also `x_bar` directly) plus one `mass_matvec_vjp` call reusing `z` as its own `x`
     * argument and @f$\bar w@f$ as its own output cotangent, negated; see the file-level
     * @math note. @f$O(N_b)@f$, no `inverse_mass_matrix`/dense @f$M^{-1}@f$ ever assembled.
     * Allocates a throwaway `JvpWorkspace` internally (not yet on the hot-path scratch
     * convention the rest of the library follows).
     *
     * @see inverse_mass_matvec, mass_matvec_vjp, aba_vjp
     * @guide{Section "Analytical derivatives"}
     */
    // clang-format on
    template <class T>
    void inverse_mass_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        JvpWorkspace<T> jvp(model);
        inverse_mass_matvec(model, workspace, jvp, q, x, z);
        inverse_mass_matvec(model, workspace, jvp, q, z_bar, x_bar);
        std::vector<T> discard_y(nv), discard_x_bar(nv);
        mass_matvec_vjp(
            model, workspace, vjp, q, z, x_bar, discard_y.data(), q_bar, discard_x_bar.data());
        for (std::size_t i = 0; i < nv; ++i) {
            q_bar[i] = -q_bar[i];
        }
    }

} // namespace articulus
