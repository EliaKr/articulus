#pragma once

#include <articulus/algorithm/detail/core/contacts_derivatives.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>

namespace articulus::detail::algorithm_core
{

    // Analytical derivatives of RNEA: dtau/dq and dtau/dv (dtau/da is the
    // mass matrix M, already produced by crba() - not recomputed here).
    //
    // Every joint's motion subspace S is configuration-independent (see
    // include/articulus/model/joint.hpp) and every manifold joint uses
    // right/body-local trivialization (q_next = q . exp(dq)), so a coordinate
    // k's perturbation direction is exactly its own subspace column - the
    // same convention `v` already lives in.
    //
    // The recursion runs in the WORLD frame, so quantities are added between
    // bodies with no per-(body, column) frame transforms. Notation: s_k is
    // coordinate k's subspace column in the world frame, b(k) the body owning
    // it, p_k that body's parent, v_i / a_i the world velocity/acceleration of
    // body i, I_i its world inertia, f_i = I a + v x* (I v) - f_ext its
    // (world) Newton-Euler force, and "x" / "x*" the motion / force cross
    // products. For any body i at or below b(k):
    //
    //   ds_j/dq_k = s_k x s_j                          (j at or below b(k))
    //   dv_i/dq_k = s_k x (v_i - v_pk)
    //   da_i/dq_k = s_k x (a_i - a_pk) - (s_k x v_pk) x (v_i - v_pk)
    //   dv_i/dv_k = s_k,   da_i/dv_k = s_k x (v_i - v_pk - v_bk)
    //
    // (a_pk includes the gravity "root acceleration"). Everything about body
    // i that is rigidly attached to it rotates with the subtree, so
    //
    //   df_i/dq_k = s_k x* f_i + h(i,k),
    //   h(i,k)    = I (da - s_k x a_i) + B dv_k,  dv_k = -s_k x v_pk,
    //   B x       = x x* (I v) + v x* (I x)
    //
    // and the terms that do not follow the rigid rotation are gathered in h.
    // With F_j = sum of f over j's subtree and tau_j = s_j . F_j, the s_k x* F_j
    // piece cancels exactly against ds_j/dq_k, leaving dtau_j/dq_k = s_j . H(j,k)
    // for k at or above j, with H(j,k) the subtree sum of h(., k).
    //
    // h is linear in per-body world matrices and per-coordinate vectors:
    //
    //   h(i,k)  = I_i c0_k + C_i dv_k,   c0_k = -s_k x a_pk - dv_k x v_pk
    //   hv(i,k) = C_i s_k - I_i e_k,     e_k  = s_k x (v_pk + v_bk)
    //   C_i     = B_i - I_i [v_i x]
    //
    // so summing over a subtree just sums the matrices (composite Ic_j, Cc_j),
    // and every pair costs one 6-dot product per output:
    //
    //   dtau_j/dq_k = F_j . c0_k + G_j . dv_k    (k at or above j)
    //   dtau_j/dv_k = G_j . s_k  - F_j . e_k
    //   F_j = Ic s_j,  G_j = Cc^T s_j
    //
    // For k strictly below j the subtree of b(k) alone matters, giving one
    // vector per k: dtau_j/dq_k = s_j . (Ic c0_k + Cc dv_k + s_k x* F_b(k)),
    // dtau_j/dv_k = s_j . (Cc s_k - Ic e_k). External forces are constant in
    // each body's own frame (they rotate with the body, so they are inside
    // "s_k x* f_i").

    // At rest (AtRest = true: v = 0, and only dtau/dq wanted) every velocity
    // term vanishes: C_i = 0 (B_i is linear in v_i), dv_k = 0 and e_k = 0, so
    //
    //   dtau_j/dq_k = F_j . c0_k                       (k at or above j)
    //   dtau_j/dq_k = s_j . (Ic c0_k + s_k x* F_b(k))  (k strictly below j)
    //
    // with c0_k = -s_k x a_pk, and neither C nor dtau/dv is formed.

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void fill_coriolis_column(const SpatialMatrix6<T>& inertia,
        const SpatialMotion<T>& v, const SpatialForce<T>& momentum, int j, SpatialMatrix6<T>& C)
    {
        SpatialMotion<T> basis { };
        if (j < 3) {
            basis.angular[j] = T(1);
        } else {
            basis.linear[j - 3] = T(1);
        }
        const SpatialForce<T> inertia_column { { inertia(0, j), inertia(1, j), inertia(2, j) },
            { inertia(3, j), inertia(4, j), inertia(5, j) } };
        // Column j of B - I [v x] (I is symmetric, so I x is a transpose_mul).
        const SpatialForce<T> b_column
            = cross_force(basis, momentum) + cross_force(v, inertia_column);
        const SpatialForce<T> i_column = inertia.transpose_mul(cross_motion(v, basis));
        // Stored TRANSPOSED (row j = column j of C), so that transpose_mul() applies C itself.
        for (int row = 0; row < 3; ++row) {
            C(j, row) = b_column.torque[row] - i_column.torque[row];
            C(j, row + 3) = b_column.force[row] - i_column.force[row];
        }
    }

    // Forward pass over bodies: converts the local-frame velocity /
    // acceleration / force left in the context by the primal recursion into
    // the world frame and builds the per-body matrices and per-coordinate
    // constants. Requires compute_world_frame(), and initialize_rnea_forces()
    // having stored each body's local force.
    template <bool AtRest = false, class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_derivatives_forward(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        const int n = context.body_count();

        exec.par_for(n, [&](int body) {
            const auto& world = context.minv_world_transform(body);
            context.world_a(body) = world.apply_motion_to_parent(context.acceleration(body));
            context.force(body) = world.apply_force_to_parent(context.force(body));
            if constexpr (!AtRest) {
                context.world_v(body) = world.apply_motion_to_parent(context.velocity(body));
            }
            // Bodies with no joint at or above them do not depend on any
            // coordinate, so their matrices are never needed.
            if (context.ancestor_column_begin(body) != context.ancestor_column_end(body)) {
                context.inertia6(body)
                    = context.inertia_matrix(body).transform_symmetric_to_parent(world);
                if constexpr (!AtRest && Exec::is_serial) {
                    const SpatialMatrix6<T>& inertia = context.inertia6(body);
                    const SpatialMotion<T>& v = context.world_v(body);
                    const SpatialForce<T> momentum = inertia.mul(v);
                    SpatialMatrix6<T> C;
                    for (int j = 0; j < 6; ++j) {
                        fill_coriolis_column(inertia, v, momentum, j, C);
                    }
                    context.coriolis6(body) = C;
                }
            }
        });
        exec.sync();

        if constexpr (!AtRest && !Exec::is_serial) {
            exec.par_for(n * 6, [&](int idx) {
                const int body = idx / 6;
                const int j = idx % 6;
                if (context.ancestor_column_begin(body) == context.ancestor_column_end(body)) {
                    return;
                }
                const SpatialMatrix6<T>& inertia = context.inertia6(body);
                const SpatialMotion<T>& v = context.world_v(body);
                const SpatialForce<T> momentum = inertia.mul(v);
                fill_coriolis_column(inertia, v, momentum, j, context.coriolis6(body));
            });
        }

        exec.par_for(n, [&](int body) {
            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                return;
            }
            const int parent = context.parent(body);
            const int vi = context.velocity_index(body);
            const SpatialMotion<T> parent_a
                = parent >= 0 ? context.world_a(parent) : SpatialMotion<T> { };
            if constexpr (AtRest) {
                for (int column = 0; column < dimension; ++column) {
                    const int k = vi + column;
                    context.coord_c0(k) = -cross_motion(context.world_subspace(k), parent_a);
                }
            } else {
                const SpatialMotion<T> parent_v
                    = parent >= 0 ? context.world_v(parent) : SpatialMotion<T> { };
                const SpatialMotion<T>& v = context.world_v(body);
                for (int column = 0; column < dimension; ++column) {
                    const int k = vi + column;
                    const SpatialMotion<T> s = context.world_subspace(k);
                    const SpatialMotion<T> dv = -cross_motion(s, parent_v);
                    context.coord_dv(k) = dv;
                    context.coord_c0(k) = -cross_motion(s, parent_a) - cross_motion(dv, parent_v);
                    context.coord_e(k) = cross_motion(s, parent_v + v);
                }
            }
        });
        exec.sync();
    }

    // One body of the backward pass at rest (see above): dtau/dq only.
    template <class Context>
    ARTICULUS_HD void rnea_derivatives_backward_at_rest(
        Context& context, int body, int begin, int end)
    {
        using T = typename Context::value_type;
        const int dimension = context.joint_dimension(body);
        const int vi = context.velocity_index(body);
        const int parent = context.parent(body);
        const SpatialMatrix6<T>& inertia = context.inertia6(body);
        for (int column = 0; column < dimension; ++column) {
            const SpatialForce<T> f_j = inertia.transpose_mul(context.world_subspace(vi + column));
            for (int idx = begin; idx < end; ++idx) {
                const int k = context.ancestor_column(idx);
                context.store_dtau_dq(body, column, k, motion_force_dot(context.coord_c0(k), f_j));
            }
        }
        if (parent < 0 || dimension == 0) {
            return;
        }
        const int parent_begin = context.ancestor_column_begin(parent);
        const int parent_end = context.ancestor_column_end(parent);
        for (int column = 0; parent_begin != parent_end && column < dimension; ++column) {
            const int k = vi + column;
            const SpatialForce<T> h_q = inertia.transpose_mul(context.coord_c0(k))
                + cross_force(context.world_subspace(k), context.force(body));
            for (int idx = parent_begin; idx < parent_end; ++idx) {
                const int j = context.ancestor_column(idx);
                context.store_dtau_dq_entry(j, k, motion_force_dot(context.world_subspace(j), h_q));
            }
        }
    }

    // Write all structurally nonzero derivative entries owned by `body`, given its
    // finalized composite world inertia6, coriolis6, and subtree force.
    template <bool AtRest = false, bool WithMass = false, class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void rnea_derivatives_write_body(Context& context, int body)
    {
        using T = typename Context::value_type;
        const int begin = context.ancestor_column_begin(body);
        const int end = context.ancestor_column_end(body);
        if (begin == end) {
            return;
        }
        if constexpr (AtRest) {
            rnea_derivatives_backward_at_rest(context, body, begin, end);
            return;
        }
        const int dimension = context.joint_dimension(body);
        const int vi = context.velocity_index(body);
        const int parent = context.parent(body);
        const SpatialMatrix6<T>& inertia = context.inertia6(body);
        const SpatialMatrix6<T>& coriolis = context.coriolis6(body); // holds C^T

        // k at or above j (the body's own coordinates as j).
        for (int column = 0; column < dimension; ++column) {
            const int row = vi + column;
            const SpatialMotion<T> s_j = context.world_subspace(row);
            const SpatialForce<T> f_j = inertia.transpose_mul(s_j);
            const SpatialForce<T> g_j = coriolis.mul(s_j); // C^T s_j (coriolis holds C^T)
            for (int idx = begin; idx < end; ++idx) {
                const int k = context.ancestor_column(idx);
                const SpatialMotion<T>& c0 = context.coord_c0(k);
                const SpatialMotion<T>& dv = context.coord_dv(k);
                const SpatialMotion<T> s_k = context.world_subspace(k);
                const SpatialMotion<T>& e = context.coord_e(k);
                context.store_dtau_dq(
                    body, column, k, motion_force_dot(c0, f_j) + motion_force_dot(dv, g_j));
                context.store_dtau_dv(
                    body, column, k, motion_force_dot(s_k, g_j) - motion_force_dot(e, f_j));
                if constexpr (WithMass) {
                    if (k <= row) {
                        context.store_rnea_mass_entry(row, k, motion_force_dot(s_k, f_j));
                    }
                }
            }
        }

        // k strictly below every higher joint j: one vector per k.
        if (parent >= 0 && dimension > 0) {
            const int parent_begin = context.ancestor_column_begin(parent);
            const int parent_end = context.ancestor_column_end(parent);
            if (parent_begin != parent_end) {
                for (int column = 0; column < dimension; ++column) {
                    const int k = vi + column;
                    const SpatialMotion<T> s_k = context.world_subspace(k);
                    const SpatialForce<T> h_q = inertia.transpose_mul(context.coord_c0(k))
                        + coriolis.transpose_mul(context.coord_dv(k))
                        + cross_force(s_k, context.force(body));
                    const SpatialForce<T> c_s = coriolis.transpose_mul(s_k);
                    const SpatialForce<T> i_e = inertia.transpose_mul(context.coord_e(k));
                    const SpatialForce<T> h_v { c_s.torque - i_e.torque, c_s.force - i_e.force };
                    for (int idx = parent_begin; idx < parent_end; ++idx) {
                        const int j = context.ancestor_column(idx);
                        const SpatialMotion<T> s_j = context.world_subspace(j);
                        context.store_dtau_dq_entry(j, k, motion_force_dot(s_j, h_q));
                        context.store_dtau_dv_entry(j, k, motion_force_dot(s_j, h_v));
                    }
                }
            }
        }
    }

    // Backward pass (leaf -> root): accumulates the subtree sums of I and C,
    // writes every structurally nonzero dtau entry with 6-dot products, and
    // accumulates the subtree force F into force(parent). With WithMass, also
    // fills the symmetric mass matrix M = dtau/da from the same composite
    // world inertia and already-computed f_j = I^c s_j.
    template <bool AtRest = false, bool WithMass = false, class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_derivatives_backward(Context& context, const Exec& exec = { })
    {
        auto accumulate_parent = [&](int body) {
            const int parent = context.parent(body);
            if (parent < 0) {
                return;
            }
            if (context.ancestor_column_begin(parent) != context.ancestor_column_end(parent)) {
                context.inertia6(parent) += context.inertia6(body);
                if constexpr (!AtRest) {
                    context.coriolis6(parent) += context.coriolis6(body);
                }
            }
            context.force(parent) += context.force(body);
        };

        if constexpr (Exec::is_serial) {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                rnea_derivatives_write_body<AtRest, WithMass>(context, body);
                accumulate_parent(body);
            }
        } else {
            exec.dag_bwd_colored(context, [](int) { }, accumulate_parent);
            exec.par_for(context.body_count(),
                [&](int body) { rnea_derivatives_write_body<AtRest, WithMass>(context, body); });
            exec.sync();
        }
    }

    // Everything after the primal recursion (which must have left the
    // local-frame v / a / force in the context): world frame -> derivatives.
    // With AtRest, dtau/dv is not written (its output may be null).
    template <bool AtRest = false, bool WithMass = false, class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_derivatives_world_passes(Context& context, const Exec& exec = { })
    {
        rnea_derivatives_forward<AtRest>(context, exec);
        rnea_derivatives_backward<AtRest, WithMass>(context, exec);
        if (exec.is_leader()) {
            contact_derivatives_hook(context);
        }
        exec.sync();
        if constexpr (!AtRest) {
            add_passive_slope_to_dtau_dv(context, exec);
        }
        if constexpr (WithMass) {
            add_armature_to_rnea_mass(context, exec);
        }
    }

    // AtRest: the context's v must be zero; only dtau/dq is written.
    template <bool AtRest = false, bool WithMass = false, class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_derivatives(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const Exec& exec = { })
    {
        if constexpr (Exec::is_serial) {
            forward_velocities(context);
            forward_accelerations(context, root_acceleration);
        } else {
            exec.dag_fwd(context, [&](int body) {
                forward_velocity_of_body(context, body);
                forward_acceleration_of_body(context, body, root_acceleration);
            });
        }
        initialize_rnea_forces(context, exec);
        compute_world_frame(context, exec);
        rnea_derivatives_world_passes<AtRest, WithMass>(context, exec);
    }

} // namespace articulus::detail::algorithm_core
