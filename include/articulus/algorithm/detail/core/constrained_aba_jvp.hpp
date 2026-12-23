#pragma once

#include <articulus/algorithm/detail/core/constrained_aba.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_jvp.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

// The tangents of the constrained dynamics, by the implicit function theorem. With
//
//   R1 = rnea(q, v, a; lambda) - tau = M a + h - J_c^T lambda - tau
//   R2 = contact_acceleration(q, v, a) + gamma(q, v)
//
// and K = [M -J_c^T; J_c 0] their Jacobian in (a, lambda), the tangent of the solution is
// K (da, dlambda) = (dtau - dR1, -dR2), with dR1, dR2 the tangents at fixed (a, lambda): RNEA-JVP
// with the contacts and da = 0, and the contact accelerations' JVP plus Baumgarte's. The solve is
// constrained_solve, on the factors the primal left. The impulses are the same with
// R1 = M dv_jump - J_c^T Lambda (RNEA at v = 0 without gravity) and R2 = J_c (dv_jump + (1 + e) v).
namespace articulus::detail::algorithm_core
{

    // Whether gamma's tangent needs the frames' pose tangents in contact_motion().
    template <class Context, class Settings>
    ARTICULUS_HD bool constraint_needs_pose(const Context& context, const Settings& settings)
    {
        return context.contact_set->has_world_coordinates()
            || (settings.Kp != 0 && context.constraint_references != nullptr);
    }

    // The tangent of the placement error along the frame's tangent twist t.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_placement_error_tangent(
        Context& context, int contact, const SpatialMotion<typename Context::value_type>& t)
    {
        using value_type = typename Context::value_type;
        if (context.contact_set->is_point(contact)) {
            const auto e = constraint_placement_error(context, contact).linear;
            return { Vec3<value_type> { }, t.linear - t.angular.cross(e) };
        }
        const auto value = [&](int entry) { return context.constraint_reference(contact, entry); };
        const auto W = contact_frame_from_world(context, contact);
        const Mat3<value_type> Rt
            = Quaternion<value_type> { value(0), value(1), value(2), value(3) }
                  .unit_matrix()
                  .transpose();
        const SE3<value_type> error { SO3<value_type>(Rt * W.E.transpose()),
            Rt * (W.r - Vec3<value_type> { value(4), value(5), value(6) }) };
        return constraint_se3(error, 1, t);
    }

    // dr += the tangent of gamma in the contacts' coordinates, T_c (P (Kd dV + Kp de) + t x
    // gamma_f), the last term being the turn of the coordinates (its rotation for
    // LocalWorldAligned). The bodies' velocity tangents are done, and with constraint_needs_pose
    // the pose tangents.
    template <class Context, class Settings>
    ARTICULUS_HD void add_baumgarte_jvp(
        Context& context, const Settings& settings, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        const bool position = settings.Kp != 0 && context.constraint_references != nullptr;
        if (settings.Kd == 0 && !position) {
            return;
        }
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const auto V = X.apply_motion(context.velocity(body));
            const auto gamma = constraint_baumgarte(context, settings, contact, V);
            SpatialMotion<value_type> d { };
            if (settings.Kd != 0) {
                d += X.apply_motion(context.tangent_velocity(body)) * value_type(settings.Kd);
            }
            const ReferenceFrame coordinates = set.coordinates(contact);
            SpatialMotion<value_type> t { };
            if (position || coordinates != ReferenceFrame::Local) {
                t = X.apply_motion(context.contact_motion(body));
            }
            if (position) {
                d += constraint_placement_error_tangent(context, contact, t)
                    * value_type(settings.Kp);
            }
            d = constraint_projection(context, contact, d);
            if (coordinates == ReferenceFrame::LocalWorldAligned) {
                d += SpatialMotion<value_type> { t.angular.cross(gamma.angular),
                    t.angular.cross(gamma.linear) };
            } else if (coordinates == ReferenceFrame::World) {
                d += cross_motion(t, gamma);
            }
            store_contact_motion(context, dr, contact,
                load_contact_motion(context, dr, contact)
                    + constraint_motion_to_coordinates(context, contact, d));
        }
    }

    template <class Context>
    ARTICULUS_HD void negate_contact_values(Context& context, typename Context::scalar_type* values)
    {
        for (int entry = 0; entry < context.contact_set->force_dimension; ++entry) {
            context.store_contact_value(values, entry, -context.contact_value(values, entry));
        }
    }

    // dR2 at fixed a into dr (the contacts' coordinates), after the gravity-free primal passes
    // (and, with world coordinates, contact_world_transforms): the contact accelerations' tangent
    // with da as the context has it, plus gamma's.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_tangent(
        Context& context, const Settings& settings, typename Context::scalar_type* dr)
    {
        contact_acceleration_tangent(context, dr);
        if (settings.Kp != 0 && context.constraint_references != nullptr
            && !context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        add_baumgarte_jvp(context, settings, dr);
    }

    // The same with the primal passes; r is scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_jvp(Context& context, const Settings& settings,
        typename Context::scalar_type* r, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        forward_velocities(context);
        forward_accelerations(context, SpatialMotion<value_type> { });
        contact_accelerations(context, r);
        constraint_residual_tangent(context, settings, dr);
    }

    // Primal RNEA prep for constrained_aba_tangent_rhs_from_primal: populates velocity,
    // acceleration (with gravity), c (= v x jv), and force (with -lambda) once per robot.
    template <class Context>
    ARTICULUS_HD void constrained_aba_tangent_prepare_primal(Context& context,
        const SpatialMotion<typename Context::value_type>& root,
        const typename Context::scalar_type* a, const typename Context::scalar_type* lambda,
        typename Context::scalar_type* tau)
    {
        context.a_input = a;
        context.da_input = nullptr;
        context.contact_forces = lambda;
        context.contact_force_tangents = nullptr;
        context.tau_output = tau;
        rnea(context, root);
        context.contact_forces = nullptr;
    }

    // Pure non-mutating tangent RHS from already-prepared primal RNEA state (velocity,
    // acceleration with gravity, c = v x jv, force). Stores transported (dg_lin, g_lin) in
    // tangent_force(body) (free after rnea_jvp_tangent) so primal acceleration() and c() stay
    // intact across multiple tangents.
    template <class Context, class Settings>
    ARTICULUS_HD void constrained_aba_tangent_rhs_from_primal(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        const typename Context::scalar_type* a, const typename Context::scalar_type* lambda,
        const typename Context::scalar_type* dtau, typename Context::scalar_type* rhs,
        typename Context::scalar_type* rhs_contacts)
    {
        using value_type = typename Context::value_type;
        context.a_input = a;
        context.da_input = nullptr;
        context.contact_forces = lambda;
        context.contact_force_tangents = nullptr;
        context.dtau_output = rhs;
        rnea_jvp_tangent(context);
        context.constraint_subtract_from(rhs, dtau);
        context.contact_forces = nullptr;
        // Transported gravity g_i = E_i g_p and its tangent dg_i = E_i dg_p - s_i.angular x g_i,
        // stored in tangent_force(body) = { dg_lin, g_lin } (free after rnea_jvp_tangent).
        const auto root_tangent = root_acceleration_tangent(context);
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const Vec3<value_type> g_lin
                = X.E * (parent >= 0 ? context.tangent_force(parent).force : root.linear);
            const Vec3<value_type> dg_lin
                = X.E * (parent >= 0 ? context.tangent_force(parent).torque : root_tangent.linear)
                - transport_motion_tangent(context, body).angular.cross(g_lin);
            context.tangent_force(body) = SpatialForce<value_type> { dg_lin, g_lin };
            context.tangent_acceleration(body).linear -= dg_lin;
        }
        if (context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
        }
        contact_acceleration_tangent_from_gravity_state(context, rhs_contacts);
        if (settings.Kp != 0 && context.constraint_references != nullptr
            && !context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        add_baumgarte_jvp(context, settings, rhs_contacts);
        negate_contact_values(context, rhs_contacts);
    }

    // The right-hand side (rhs, rhs_contacts) of the tangent's solve: (dtau - dR1, -dR2) at a and
    // lambda along the context's dq and dv. tau and r are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void constrained_aba_tangent_rhs(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        const typename Context::scalar_type* a, const typename Context::scalar_type* lambda,
        const typename Context::scalar_type* dtau, typename Context::scalar_type* tau,
        typename Context::scalar_type* rhs, typename Context::scalar_type* /*r*/,
        typename Context::scalar_type* rhs_contacts)
    {
        constrained_aba_tangent_prepare_primal(context, root, a, lambda, tau);
        constrained_aba_tangent_rhs_from_primal(
            context, root, settings, a, lambda, dtau, rhs, rhs_contacts);
    }

    // -(d T_c^T) lambda* in contact c's frame, given the frame's pose tangent twist `twist` and
    // frame-local multiplier `lambda_f`:
    //   Local:             0
    //   LocalWorldAligned: (w_f, 0) x* lambda_f   (also for Point + World, linear part only)
    //   World (Wrench):    t_f x* lambda_f
    template <class V>
    ARTICULUS_HD SpatialMotion<V> constraint_frame_turn_tangent(ReferenceFrame coordinates,
        bool is_point, const SpatialMotion<V>& twist, const SpatialForce<V>& lambda_f)
    {
        if (coordinates == ReferenceFrame::Local) {
            return { };
        }
        SpatialMotion<V> w = twist;
        if (coordinates == ReferenceFrame::LocalWorldAligned || is_point) {
            w.linear = Vec3<V> { };
        }
        const SpatialForce<V> turned = cross_force(w, lambda_f);
        if (is_point) {
            return { Vec3<V> { }, turned.force };
        }
        return { turned.torque, turned.force };
    }

    // t_out = (dJ_f) u - (d T_c^T) lambda* in the contacts' frames along the context's dq, for
    // u = M^-1 J_f^T G_f^+ lambda_f* (same coordinate layout as a) and lambda (contacts'
    // coordinates). Uses acceleration(), tangent_acceleration() and contact_motion() as scratch.
    template <class Context>
    ARTICULUS_HD void redundant_multiplier_local_tangent(Context& context,
        const typename Context::scalar_type* u, const typename Context::scalar_type* lambda,
        typename Context::scalar_type* t_out)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        // U_b = J_b u in acceleration(), dU_b = (dJ_b) u in tangent_acceleration().
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const motion base = parent >= 0
                ? context.xup(body).apply_motion(context.acceleration(parent))
                : motion { };
            const motion parent_du = parent >= 0
                ? context.xup(body).apply_motion(context.tangent_acceleration(parent))
                : motion { };
            context.acceleration(body) = base + input_motion(context, body, u);
            context.tangent_acceleration(body)
                = parent_du - cross_motion(transport_motion_tangent(context, body), base);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            motion value = constraint_projection(
                context, contact, X.apply_motion(context.tangent_acceleration(body)));
            const ReferenceFrame coordinates = set.coordinates(contact);
            if (coordinates != ReferenceFrame::Local) {
                const motion twist = X.apply_motion(context.contact_motion(body));
                auto lambda_f = constraint_force_from_coordinates(
                    context, contact, contact_values(context, lambda, contact));
                if (set.is_point(contact)) {
                    lambda_f.torque = Vec3<value_type> { };
                }
                value += constraint_frame_turn_tangent(
                    coordinates, set.is_point(contact), twist, lambda_f);
            }
            store_contact_motion(context, t_out, contact, value);
        }
    }

    // Fast sufficient per-lane test for full row rank of the frame-local constraint Jacobian J_f
    // on non-mimic trees with small contact dimension: accumulates lower-triangular A = J_f J_f^T
    // in one backward tree sweep (skipping bodies with no descendant contacts) and runs an
    // in-place LDL^T factorization with scale-invariant relative pivot threshold
    // D_i > rel_pivot * A_ii (equivalent to Cholesky on the row-equilibrated correlation matrix,
    // without square roots).
    // Returns a per-lane mask: 0 on lanes proven well-conditioned full rank (so I - P_f == 0
    // identically), 1 on lanes that may be rank-deficient or near-singular (or on mimic models /
    // larger contact sets) so the caller runs the exact matrix-free null-space contraction only
    // where needed.
    template <class Context>
#ifdef __CUDACC__
    __noinline__
#endif
        ARTICULUS_HD typename Context::value_type contacts_null_mask_recursive(Context& context)
    {
        using value_type = typename Context::value_type;
        using scalar_type = typename Context::scalar_type;
        if constexpr (Context::has_mimic) {
            return value_type(scalar_type(1));
        }
        static constexpr int max_contacts = 4;
        static constexpr int max_m = 12;
        const auto& set = *context.contact_set;
        const int count = set.count;
        const int m = set.force_dimension;
        if (m <= 0) {
            return value_type(scalar_type(0));
        }
        if (count > max_contacts || m > max_m) {
            return value_type(scalar_type(1));
        }
        const int nb = context.body_count();
        int nv = 0;
        for (int j = 0; j < nb; ++j) {
            nv += context.joint_dimension(j);
        }
        if (m > nv) {
            return value_type(scalar_type(1));
        }
        SpatialTransform<value_type> x_contact[max_contacts];
        int cur_body[max_contacts];
        for (int c = 0; c < count; ++c) {
            x_contact[c] = contact_placement(context, c);
            cur_body[c] = set.body[c];
        }
        value_type A[(max_m * (max_m + 1)) / 2] { };
        value_type col_vals[max_m] { };
        int active[max_contacts];
        for (int j = nb - 1; j >= 0; --j) {
            int active_count = 0;
            for (int c = 0; c < count; ++c) {
                if (cur_body[c] == j) {
                    active[active_count++] = c;
                }
            }
            if (active_count == 0) {
                continue;
            }
            const int jdim = context.joint_dimension(j);
            for (int col = 0; col < jdim; ++col) {
                const auto S = context.joint_subspace(j, col);
                for (int a = 0; a < active_count; ++a) {
                    const int c = active[a];
                    const auto proj
                        = constraint_projection(context, c, x_contact[c].apply_motion(S));
                    const int off = set.offset[c];
                    if (set.is_point(c)) {
                        col_vals[off + 0] = proj.linear[0];
                        col_vals[off + 1] = proj.linear[1];
                        col_vals[off + 2] = proj.linear[2];
                    } else {
                        col_vals[off + 0] = proj.angular[0];
                        col_vals[off + 1] = proj.angular[1];
                        col_vals[off + 2] = proj.angular[2];
                        col_vals[off + 3] = proj.linear[0];
                        col_vals[off + 4] = proj.linear[1];
                        col_vals[off + 5] = proj.linear[2];
                    }
                }
                for (int a = 0; a < active_count; ++a) {
                    const int ca = active[a];
                    const int off_a = set.offset[ca];
                    const int dim_a = set.is_point(ca) ? 3 : 6;
                    for (int b = 0; b <= a; ++b) {
                        const int cb = active[b];
                        const int off_b = set.offset[cb];
                        const int dim_b = set.is_point(cb) ? 3 : 6;
                        for (int ra = 0; ra < dim_a; ++ra) {
                            const int row = off_a + ra;
                            const value_type va = col_vals[row];
                            const int row_base = (row * (row + 1)) / 2;
                            const int rb_end = (a == b) ? (ra + 1) : dim_b;
                            for (int rb = 0; rb < rb_end; ++rb) {
                                const int col_idx = off_b + rb;
                                A[row_base + col_idx] += va * col_vals[col_idx];
                            }
                        }
                    }
                }
            }
            const int parent = context.parent(j);
            const auto xup_j = context.xup(j);
            for (int a = 0; a < active_count; ++a) {
                const int c = active[a];
                if (parent >= 0) {
                    x_contact[c] = SpatialTransform<value_type>::compose(x_contact[c], xup_j);
                }
                cur_body[c] = parent;
            }
        }
        const scalar_type min_diag = math::constants<scalar_type>::epsilon > scalar_type(1e-12)
            ? scalar_type(1e-10)
            : scalar_type(1e-18);
        const scalar_type rel_pivot = math::constants<scalar_type>::epsilon > scalar_type(1e-12)
            ? scalar_type(1e-5)
            : scalar_type(1e-6);
        value_type ld[max_m] { };
        if constexpr (std::is_same_v<value_type, scalar_type>) {
            for (int i = 0; i < m; ++i) {
                const int i_base = (i * (i + 1)) / 2;
                const scalar_type a_ii = A[i_base + i];
                if (!(a_ii > min_diag)) {
                    return scalar_type(1);
                }
                scalar_type diag = a_ii;
                for (int k = 0; k < i; ++k) {
                    const scalar_type l_ik = A[i_base + k];
                    const scalar_type ld_k = l_ik * A[(k * (k + 1)) / 2 + k];
                    ld[k] = ld_k;
                    diag -= l_ik * ld_k;
                }
                if (!(diag > rel_pivot * a_ii)) {
                    return scalar_type(1);
                }
                A[i_base + i] = diag;
                const scalar_type inv_d = scalar_type(1) / diag;
                for (int j = i + 1; j < m; ++j) {
                    const int j_base = (j * (j + 1)) / 2;
                    scalar_type sum = A[j_base + i];
                    for (int k = 0; k < i; ++k) {
                        sum -= A[j_base + k] * ld[k];
                    }
                    A[j_base + i] = sum * inv_d;
                }
            }
            return scalar_type(0);
        } else {
            auto ok = value_type(scalar_type(1)) > scalar_type(0);
            for (int i = 0; i < m; ++i) {
                const int i_base = (i * (i + 1)) / 2;
                const value_type a_ii = A[i_base + i];
                value_type diag = a_ii;
                for (int k = 0; k < i; ++k) {
                    const value_type l_ik = A[i_base + k];
                    const value_type ld_k = l_ik * A[(k * (k + 1)) / 2 + k];
                    ld[k] = ld_k;
                    diag -= l_ik * ld_k;
                }
                ok = ok && (a_ii > min_diag) && (diag > value_type(rel_pivot) * a_ii);
                const value_type safe_diag = select(ok, diag, value_type(scalar_type(1)));
                A[i_base + i] = safe_diag;
                const value_type inv_d = value_type(scalar_type(1)) / safe_diag;
                for (int j = i + 1; j < m; ++j) {
                    const int j_base = (j * (j + 1)) / 2;
                    value_type sum = A[j_base + i];
                    for (int k = 0; k < i; ++k) {
                        sum -= A[j_base + k] * ld[k];
                    }
                    A[j_base + i] = sum * inv_d;
                }
            }
            return select(ok, value_type(scalar_type(0)), value_type(scalar_type(1)));
        }
    }

    // Matrix-free null-space correction dlambda += T_c^-T (I - P_f)((dJ_f) u - (d T_c^T) lambda*)
    // on the recursive solver's ABA factors: solves J_f u = lambda_f (consistent for minimum-norm
    // forces) on the existing factors, evaluates t = (dJ_f) u - (d T_c^T) lambda*, and iterates the
    // non-expansive contraction S(r) = r - J_f (M + k J_f^T J_f)^-1 J_f^T (k r) = mu (G_f + mu
    // I)^-1 r whose fixed point is (I - P_f) t (0 on full-rank contacts). `u_scratch` (nv) and
    // `r_scratch` (m) are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void add_redundant_multiplier_tangent_recursive(Context& context,
        const Settings& settings, const typename Context::scalar_type* lambda,
        typename Context::scalar_type* u_scratch, typename Context::scalar_type* r_scratch,
        typename Context::scalar_type* dlambda)
    {
        using value_type = typename Context::value_type;
        using scalar_type = typename Context::scalar_type;
        using motion = SpatialMotion<value_type>;
        if (dlambda == nullptr
            || (context.dq_input == nullptr && !has_placement_tangents_hook(context))
            || context.contact_set->force_dimension == 0) {
            return;
        }
        value_type dq_sq { };
        for (int body = 0; body < context.body_count(); ++body) {
            dq_sq += motion_squared_norm(transport_motion_tangent(context, body));
        }
        if (context.constraint_converged(dq_sq, scalar_type(0))) {
            return;
        }
        const value_type null_mask = contacts_null_mask_recursive(context);
        if (context.constraint_converged(null_mask, scalar_type(0))) {
            return;
        }
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        value_type lambda_sq { };
        for (int contact = 0; contact < set.count; ++contact) {
            const auto f = constraint_force_from_coordinates(
                context, contact, contact_values(context, lambda, contact));
            const motion proj = constraint_projection(context, contact, as_motion(f));
            lambda_sq += motion_squared_norm(proj);
            context.constraint_offset(contact) = -proj;
            context.constraint_force(contact) = SpatialForce<value_type> { };
        }
        if (context.constraint_converged(lambda_sq, scalar_type(0))) {
            return;
        }
        // Solve K (u, alpha) = (0, lambda_f) on the existing ABA factors.
        constraint_solve_from_offsets(context, settings, nullptr, u_scratch, nullptr);
        redundant_multiplier_local_tangent(context, u_scratch, lambda, r_scratch);
        value_type r0_norm_sq { };
        for (int contact = 0; contact < set.count; ++contact) {
            const motion rc = load_contact_motion(context, r_scratch, contact) * null_mask;
            r0_norm_sq += motion_squared_norm(rc);
            context.constraint_offset(contact) = -rc;
        }
        if (context.constraint_converged(r0_norm_sq, scalar_type(0))) {
            return;
        }
        const value_type scale = value_type(1) + r0_norm_sq;
        const scalar_type tol2 = settings.tolerance * settings.tolerance;
        const scalar_type stall = settings.mu_stall * settings.mu_stall;
        value_type prev_step_sq { };
        bool compare = false;
        for (int iteration = 0;; ++iteration) {
            for (int contact = 0; contact < set.count; ++contact) {
                context.constraint_force(contact) = SpatialForce<value_type> { };
            }
            const value_type penalty = value_type(scalar_type(1) / context.constraint_mu);
            constraint_system_solve(context, penalty, nullptr, u_scratch);
            value_type r_norm_sq { }, step_norm_sq { };
            for (int contact = 0; contact < set.count; ++contact) {
                const motion old_neg_r = context.constraint_offset(contact);
                // rho = J_f x - r = -S(r); jx = J_f x = r - S(r).
                const motion rho = constraint_residual(context, contact);
                const motion jx = rho - old_neg_r;
                r_norm_sq += motion_squared_norm(rho);
                step_norm_sq += motion_squared_norm(jx);
                context.constraint_offset(contact) = rho;
            }
            if (context.constraint_converged(r_norm_sq / scale, tol2)) {
                return;
            }
            const value_type step_rel = step_norm_sq / scale;
            if (iteration >= settings.max_iterations
                || context.constraint_converged(step_rel, tol2)) {
                break;
            }
            if (compare && context.constraint_mu > settings.mu_min
                && context.constraint_stalled(step_rel, prev_step_sq, stall, tol2)) {
                const scalar_type mu = context.constraint_mu * settings.mu_decrease;
                context.constraint_mu = mu > settings.mu_min ? mu : settings.mu_min;
                if (!constraint_factorization(
                        context, value_type(scalar_type(1) / context.constraint_mu))) {
                    context.finish_aba();
                    return;
                }
                context.finish_aba();
                compare = false;
                continue;
            }
            prev_step_sq = step_rel;
            compare = true;
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const motion r_null = (-context.constraint_offset(contact)) * null_mask;
            const auto delta = constraint_force_to_coordinates(context, contact, as_force(r_null));
            const motion current = load_contact_motion(context, dlambda, contact);
            store_contact_motion(context, dlambda, contact, current + as_motion(delta));
        }
    }

    // (da, dlambda) of the constrained dynamics along the context's dq, dv and dtau, after
    // constrained_aba on this context gave a and lambda. tau, rhs (nv) and r, rhs_contacts (the
    // contacts' size) are scratch. When `delta_lambda` is given (lambda* - lambda_guess for a
    // warm-started solve), it is used for the redundant-contact null-space lift and frame turn.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constrained_aba_tangent(
        Context& context, const SpatialMotion<typename Context::value_type>& root,
        const Settings& settings, const typename Context::scalar_type* a,
        const typename Context::scalar_type* lambda, const typename Context::scalar_type* dtau,
        typename Context::scalar_type* tau, typename Context::scalar_type* rhs,
        typename Context::scalar_type* r, typename Context::scalar_type* rhs_contacts,
        typename Context::scalar_type* da, typename Context::scalar_type* dlambda,
        const typename Context::scalar_type* delta_lambda = nullptr)
    {
        constrained_aba_tangent_rhs(
            context, root, settings, a, lambda, dtau, tau, rhs, r, rhs_contacts);
        const auto status = constrained_solve(context, settings, rhs, rhs_contacts, da, dlambda);
        add_redundant_multiplier_tangent_recursive(
            context, settings, delta_lambda != nullptr ? delta_lambda : lambda, tau, r, dlambda);
        return status;
    }

    // The right-hand side of the impulses' tangent: (-dR1, -dR2) along the context's dq, with
    // v_input and dv_input zero, w = dv_jump + (1 + e) v and dw = (1 + e) dv.
    template <class Context>
    ARTICULUS_HD void impulse_dynamics_tangent_rhs(Context& context,
        const typename Context::scalar_type* dv_jump, const typename Context::scalar_type* impulse,
        const typename Context::scalar_type* w, const typename Context::scalar_type* dw,
        typename Context::scalar_type* tau, typename Context::scalar_type* rhs,
        typename Context::scalar_type* r, typename Context::scalar_type* rhs_contacts)
    {
        using value_type = typename Context::value_type;
        const SpatialMotion<value_type> still { };
        context.a_input = dv_jump;
        context.da_input = nullptr;
        context.contact_forces = impulse;
        context.contact_force_tangents = nullptr;
        context.tau_output = tau;
        context.dtau_output = rhs;
        set_parameter_gravity_and_passive_hook(context, false, false);
        rnea(context, still);
        rnea_jvp_tangent(context);
        context.constraint_subtract_from(rhs, nullptr);
        context.contact_forces = nullptr;
        context.a_input = w;
        context.da_input = dw;
        contact_acceleration_jvp(context, r, rhs_contacts);
        set_parameter_gravity_and_passive_hook(context, true, true);
        negate_contact_values(context, rhs_contacts);
    }

    // (d dv_jump, dimpulse) of impulse_dynamics along the context's dq, after it gave dv_jump and
    // impulse on this context. The context's v_input and dv_input are zero; w is
    // dv_jump + (1 + e) v and dw is (1 + e) dv. tau, rhs, r, rhs_contacts are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> impulse_dynamics_tangent(
        Context& context, const Settings& settings, const typename Context::scalar_type* dv_jump,
        const typename Context::scalar_type* impulse, const typename Context::scalar_type* w,
        const typename Context::scalar_type* dw, typename Context::scalar_type* tau,
        typename Context::scalar_type* rhs, typename Context::scalar_type* r,
        typename Context::scalar_type* rhs_contacts, typename Context::scalar_type* ddv_jump,
        typename Context::scalar_type* dimpulse,
        const typename Context::scalar_type* delta_impulse = nullptr)
    {
        impulse_dynamics_tangent_rhs(context, dv_jump, impulse, w, dw, tau, rhs, r, rhs_contacts);
        const auto status
            = constrained_solve(context, settings, rhs, rhs_contacts, ddv_jump, dimpulse);
        add_redundant_multiplier_tangent_recursive(context, settings,
            delta_impulse != nullptr ? delta_impulse : impulse, tau, r, dimpulse);
        return status;
    }

} // namespace articulus::detail::algorithm_core
