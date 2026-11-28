#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>
#include <articulus/algorithm/detail/core/coriolis.hpp>

// The derivatives of the dense C(q, v), A_G(q) and dA_G(q, v), each in one pass over the tree
// instead of one per column. All three are sums over bodies of the world-frame I_i and
// B_i = B(v_i, I_i) of core/coriolis.hpp, against the world columns s_k and ds_k = v_b(k) x s_k:
//
//   C = sum_i J_i^T (B_i J_i + I_i dJ_i),   A_W = sum_i I_i J_i,   dA_W = sum_i (dI_i J_i + I_i
//   dJ_i)
//
// with dI_i = B_i + B_i^T, and A_G, dA_G the shifts of A_W, dA_W to the center c. So column k of
// dA_W is F_k + H_k, with F_k = Ic ds_k + Bc s_k and H_k = Bc^T s_k on the composites of b(k),
// the same vectors that give C_jk = s_j . F_k and C_kj = ds_j . (Ic s_k) + s_j . H_k.
//
// A coordinate q_l moves the subtree of its body rigidly along s_l, so with w_i = J_i dq the
// tangent twist of body i, every world quantity attached to a body turns with it:
//
//   ds_k = w_b(k) x s_k,   dI_i = w_i x* I_i - I_i (w_i x),   dv_i = dv_p + sum_k (ds_k v_k + s_k
//   dv_k)
//
// and B_i follows from v_i and I_i. The JVP carries these tangents through the dense assembly,
// with composites of dI and dB beside those of I and B. The VJP runs it backwards: the adjoints of
// the composites at b(k) are added to body b(k) alone, a root-to-leaf prefix sum turns them into
// the adjoints of every I_i and B_i, and those of I_i, s_k and v_i reach q through the duals of
// the rigid rotation,
//
//   Ibar . (w x* I - I (w x)) = w . rho(Ibar, I),   sbar . (w x s) = w . (s x* sbar),
//
// summed over each subtree: q_bar_l = s_l . Phi_b(l), Phi_b the sum of rho_i and s_k x* sbar_k
// below and at b. Bodies with no coordinate at or above them never move and are skipped, but
// still count in the center of mass.
namespace articulus::detail::algorithm_core
{

    template <class T> ARTICULUS_HD T spatial_entry(const SpatialMotion<T>& motion, int index)
    {
        return index < 3 ? motion.angular[index] : motion.linear[index - 3];
    }

    template <class T> ARTICULUS_HD T spatial_entry(const SpatialForce<T>& force, int index)
    {
        return index < 3 ? force.torque[index] : force.force[index - 3];
    }

    template <class T>
    ARTICULUS_HD SpatialForce<T> scaled_force(const SpatialForce<T>& force, const T& scale)
    {
        return { force.torque * scale, force.force * scale };
    }

    template <class T>
    ARTICULUS_HD SpatialMotion<T> matrix_column(const SpatialMatrix6<T>& matrix, int column)
    {
        return { { matrix(0, column), matrix(1, column), matrix(2, column) },
            { matrix(3, column), matrix(4, column), matrix(5, column) } };
    }

    // matrix += scale a b^T.
    template <class T, class Left, class Right>
    ARTICULUS_HD void add_outer(
        SpatialMatrix6<T>& matrix, const Left& a, const Right& b, const T& scale)
    {
        for (int row = 0; row < 6; ++row) {
            const T left = spatial_entry(a, row) * scale;
            for (int column = 0; column < 6; ++column) {
                matrix(row, column) += left * spatial_entry(b, column);
            }
        }
    }

    // a^T b, or with `transpose_left` a b, or with `transpose_right` a b^T.
    template <class T>
    ARTICULUS_HD SpatialMatrix6<T> matrix_product(const SpatialMatrix6<T>& a,
        const SpatialMatrix6<T>& b, bool transpose_left, bool transpose_right)
    {
        SpatialMatrix6<T> result;
        for (int row = 0; row < 6; ++row) {
            for (int column = 0; column < 6; ++column) {
                T sum { };
                for (int inner = 0; inner < 6; ++inner) {
                    sum += (transpose_left ? a(inner, row) : a(row, inner))
                        * (transpose_right ? b(column, inner) : b(inner, column));
                }
                result(row, column) = sum;
            }
        }
        return result;
    }

    // The axial vector of a 3 x 3 block: [a]x . block = a . axial.
    template <class T>
    ARTICULUS_HD Vec3<T> block_axial(const SpatialMatrix6<T>& matrix, int row, int column)
    {
        return { matrix(row + 2, column + 1) - matrix(row + 1, column + 2),
            matrix(row, column + 2) - matrix(row + 2, column),
            matrix(row + 1, column) - matrix(row, column + 1) };
    }

    // dI = w x* I - I (w x), for any 6 x 6 I mapping motions to forces.
    template <class T>
    ARTICULUS_HD SpatialMatrix6<T> rigid_tangent(
        const SpatialMatrix6<T>& inertia, const SpatialMotion<T>& w)
    {
        SpatialMatrix6<T> result;
        for (int column = 0; column < 6; ++column) {
            const auto turned
                = force_difference(cross_force(w, as_force(matrix_column(inertia, column))),
                    inertia.mul(cross_motion(w, unit_motion<T>(column))));
            for (int row = 0; row < 6; ++row) {
                result(row, column) = spatial_entry(turned, row);
            }
        }
        return result;
    }

    // rho with Ibar . (w x* I - I (w x)) = w . rho: with P = Ibar I^T and Q = I^T Ibar, the force
    // cross product [[w], [v]; 0, [w]] pairs with P and the motion one [[w], 0; [v], [w]] with Q.
    // Only the 18 entries of P and 18 entries of Q read by block_axial are computed.
    template <class T>
    ARTICULUS_HD SpatialForce<T> rigid_cotangent(
        const SpatialMatrix6<T>& adjoint, const SpatialMatrix6<T>& inertia)
    {
        const auto p = [&](int row, int column) {
            T sum { };
            for (int k = 0; k < 6; ++k) {
                sum += adjoint(row, k) * inertia(column, k);
            }
            return sum;
        };
        const auto q = [&](int row, int column) {
            T sum { };
            for (int k = 0; k < 6; ++k) {
                sum += inertia(k, row) * adjoint(k, column);
            }
            return sum;
        };
        const auto axial_p = [&](int r, int c) {
            return Vec3<T> { p(r + 2, c + 1) - p(r + 1, c + 2), p(r, c + 2) - p(r + 2, c),
                p(r + 1, c) - p(r, c + 1) };
        };
        const auto axial_q = [&](int r, int c) {
            return Vec3<T> { q(r + 2, c + 1) - q(r + 1, c + 2), q(r, c + 2) - q(r + 2, c),
                q(r + 1, c) - q(r, c + 1) };
        };
        return { axial_p(0, 0) + axial_p(3, 3) - axial_q(0, 0) - axial_q(3, 3),
            axial_p(0, 3) - axial_q(3, 0) };
    }

    // inertia_bar += scale * ((v x*)^T adjoint - adjoint (v x)^T).
    template <class T>
    ARTICULUS_HD void add_rigid_inertia_cotangent(const SpatialMatrix6<T>& adjoint,
        const SpatialMotion<T>& v, const T& scale, SpatialMatrix6<T>& inertia_bar)
    {
        for (int column = 0; column < 6; ++column) {
            const auto turned = cross_motion(v, matrix_column(adjoint, column));
            for (int row = 0; row < 6; ++row) {
                inertia_bar(row, column) -= spatial_entry(turned, row) * scale;
            }
        }
        for (int row = 0; row < 6; ++row) {
            SpatialMotion<T> adjoint_row { { adjoint(row, 0), adjoint(row, 1), adjoint(row, 2) },
                { adjoint(row, 3), adjoint(row, 4), adjoint(row, 5) } };
            const auto turned = cross_motion(v, adjoint_row);
            for (int column = 0; column < 6; ++column) {
                inertia_bar(row, column) -= spatial_entry(turned, column) * scale;
            }
        }
    }

    // The gradients of Bbar . B(v, I) in v and I, with B = 1/2 (v x* I - I (v x) + Y(I v)) and
    // Y(f) y = y x* f: Bbar . Y(f) = f . beta.
    template <class T>
    ARTICULUS_HD void coriolis_body_cotangent(const SpatialMatrix6<T>& adjoint,
        const SpatialMotion<T>& v, const SpatialMatrix6<T>& inertia, SpatialForce<T>& v_bar,
        SpatialMatrix6<T>& inertia_bar)
    {
        const T half { T(0.5) };
        const SpatialMotion<T> beta { -block_axial(adjoint, 0, 0),
            -block_axial(adjoint, 0, 3) - block_axial(adjoint, 3, 0) };
        v_bar
            += scaled_force(rigid_cotangent(adjoint, inertia) + inertia.transpose_mul(beta), half);
        add_rigid_inertia_cotangent(adjoint, v, half, inertia_bar);
        add_outer(inertia_bar, beta, v, half);
    }

    // The gradients of Cbar . C(q, v) + Abar . A_G(q) + Dbar . dA_G(q, v) + Ibar . I_G(q), each
    // cotangent optional: C_bar as C_bar[row * nv + column], I_G's as inertia_bar[row * 6 +
    // column], the others as array[column * 6 + entry], all through the context's frame arrays,
    // added onto its q_bar and v_bar outputs (either null). Only I_G's angular block I_c moves (see
    // centroidal_map_columns): its cotangent B is one on every body's world inertia about the
    // origin, and M ((B + B^T) c - 2 tr(B) c) one on the center.
    // Scratch: world_v() = v_i, world_a() = the subtree sum of vbar, inertia6() and coriolis6() =
    // the composites then their adjoints, tangent_inertia6() = per-body world inertia,
    // coord_c0() = sbar_k, coord_e() = dsbar_k, force() = Phi.
    template <class Context>
    ARTICULUS_HD void dense_vjp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* C_bar, const typename Context::scalar_type* map_bar,
        const typename Context::scalar_type* rate_bar,
        const typename Context::scalar_type* inertia_bar = nullptr)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using force = SpatialForce<value_type>;
        using matrix = SpatialMatrix6<value_type>;
        const bool has_coriolis = C_bar != nullptr;
        const bool has_rate = rate_bar != nullptr;
        const bool coriolis = has_coriolis || has_rate;
        const bool rate_only = has_rate && !has_coriolis;
        const bool centroidal = map_bar != nullptr || has_rate || inertia_bar != nullptr;
        const value_type one { typename Context::scalar_type(1) };
        compute_world_frame(context);
        // Single forward sweep: world_v, world inertia6 (also kept in tangent_inertia6 to avoid
        // repeating transform_symmetric_to_parent in the second pass), coriolis6 (B^T when C_bar
        // is present, or symmetric dI = v x* I - I (v x) when only rate_bar is present), coord_dv,
        // and the composite center / rate directly from the world inertias (no composite_center or
        // shifted_center_of_mass sweeps).
        value_type total_mass { };
        Vec3<value_type> total_moment { }, total_linear_momentum { };
        for (int body = 0; body < context.body_count(); ++body) {
            if (!body_moves(context, body)) {
                if (centroidal && body >= 1) {
                    const auto& in = context.inertia(body);
                    const auto& w = context.minv_world_transform(body);
                    total_mass = total_mass + in.mass;
                    total_moment += (w.r + w.E.transpose() * in.center) * in.mass;
                }
                continue;
            }
            const int parent = context.parent(body);
            const motion velocity = v != nullptr
                ? ((body_moves(context, parent) ? context.world_v(parent) : motion { })
                      + world_joint_motion(context, body, v))
                : motion { };
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            context.world_v(body) = velocity;
            const matrix inertia = context.inertia_matrix(body).transform_symmetric_to_parent(
                context.minv_world_transform(body));
            context.inertia6(body) = inertia;
            context.tangent_inertia6(body) = inertia;
            if (has_coriolis) {
                context.coriolis6(body) = coriolis_body_matrix_transposed(velocity, inertia);
            } else if (has_rate) {
                context.coriolis6(body) = rigid_tangent(inertia, velocity);
            }
            if (centroidal && body >= 1) {
                total_mass = total_mass + inertia(3, 3);
                total_moment += Vec3<value_type> { inertia(2, 4), inertia(0, 5), inertia(1, 3) };
                if (has_rate) {
                    total_linear_momentum += inertia.mul(velocity).force;
                }
            }
            if (coriolis) {
                for (int column = 0; column < dimension; ++column) {
                    context.coord_dv(vi + column)
                        = cross_motion(velocity, context.world_subspace(vi + column));
                }
            }
        }
        CompositeCenter<value_type> center { };
        const value_type inverse_mass = centroidal ? one / total_mass : value_type { };
        if (centroidal) {
            center.mass = total_mass;
            center.com = total_moment * inverse_mass;
            center.rate = has_rate ? total_linear_momentum * inverse_mass : Vec3<value_type> { };
        }
        const int nv = context.velocity_dimension();
        for (int k = 0; k < nv; ++k) {
            context.coord_c0(k) = motion { };
            context.coord_e(k) = motion { };
        }
        Vec3<value_type> com_bar { }, com_rate_bar { };

        // Leaf to root: the composites, the adjoints of s and ds, and those of the composites,
        // kept at the body that owns the columns.
        for (int body = context.body_count() - 1; body >= 0; --body) {
            if (!body_moves(context, body)) {
                continue;
            }
            const matrix Ic = context.inertia6(body);
            const matrix Bt = coriolis ? context.coriolis6(body) : matrix { };
            matrix Ibar { }, Bbar { };
            const int begin = context.ancestor_column_begin(body);
            const int end = context.ancestor_column_end(body);
            const int dimension = context.joint_dimension(body);
            const int above_end = end - dimension;
            const int vi = context.velocity_index(body);
            for (int column = 0; column < dimension; ++column) {
                const int k = vi + column;
                const motion s_k = context.world_subspace(k);
                const motion ds_k = coriolis ? context.coord_dv(k) : motion { };
                force sbar { }, dsbar { };
                if (has_coriolis) {
                    const force F_k = Ic.mul(ds_k) + Bt.transpose_mul(s_k);
                    motion Fbar { };
                    for (int index = begin; index < end; ++index) {
                        const int j = context.ancestor_column(index);
                        const value_type entry = context.load_frame_entry(C_bar, j, nv, k);
                        context.coord_c0(j) += as_motion(scaled_force(F_k, entry));
                        Fbar += context.world_subspace(j) * entry;
                    }
                    dsbar += Ic.mul(Fbar);
                    sbar += Bt.mul(Fbar);
                    add_outer(Ibar, Fbar, ds_k, one);
                    add_outer(Bbar, Fbar, s_k, one);
                    if (above_end > begin) {
                        const force G_k = Ic.mul(s_k);
                        const force H_k = Bt.mul(s_k);
                        motion M { }, N { };
                        for (int index = begin; index < above_end; ++index) {
                            const int j = context.ancestor_column(index);
                            const value_type entry = context.load_frame_entry(C_bar, k, nv, j);
                            M += context.coord_dv(j) * entry;
                            N += context.world_subspace(j) * entry;
                            context.coord_e(j) += as_motion(scaled_force(G_k, entry));
                            context.coord_c0(j) += as_motion(scaled_force(H_k, entry));
                        }
                        sbar += Ic.mul(M) + Bt.transpose_mul(N);
                        add_outer(Ibar, s_k, M, one);
                        add_outer(Bbar, s_k, N, one);
                    }
                }
                if (centroidal) {
                    const force a = (map_bar != nullptr || has_rate) ? Ic.mul(s_k) : force { };
                    motion abar { };
                    if (map_bar != nullptr) {
                        const motion cotangent = as_motion(context.load_frame_force(map_bar, k));
                        abar = { cotangent.angular,
                            cotangent.linear + center.com.cross(cotangent.angular) };
                        com_bar += cotangent.angular.cross(a.force);
                    }
                    if (has_rate) {
                        const force r = rate_only
                            ? (Ic.mul(ds_k) + Bt.mul(s_k))
                            : (Ic.mul(ds_k) + Bt.transpose_mul(s_k) + Bt.mul(s_k));
                        const motion cotangent = as_motion(context.load_frame_force(rate_bar, k));
                        const motion rbar { cotangent.angular,
                            cotangent.linear + center.com.cross(cotangent.angular) };
                        com_bar += cotangent.angular.cross(r.force);
                        com_rate_bar += cotangent.angular.cross(a.force);
                        abar.linear += center.rate.cross(cotangent.angular);
                        sbar += rate_only ? Bt.mul(rbar) : (Bt.mul(rbar) + Bt.transpose_mul(rbar));
                        dsbar += Ic.mul(rbar);
                        add_outer(Ibar, rbar, ds_k, one);
                        add_outer(Bbar, rbar, s_k, one);
                        if (!rate_only) {
                            add_outer(Bbar, s_k, rbar, one);
                        }
                    }
                    if (map_bar != nullptr || has_rate) {
                        sbar += Ic.mul(abar);
                        add_outer(Ibar, abar, s_k, one);
                    }
                }
                context.coord_c0(k) += as_motion(sbar);
                context.coord_e(k) += as_motion(dsbar);
            }
            const int parent = context.parent(body);
            if (body_moves(context, parent)) {
                context.inertia6(parent) += Ic;
                if (coriolis) {
                    context.coriolis6(parent) += Bt;
                }
            }
            context.inertia6(body) = Ibar;
            if (coriolis) {
                context.coriolis6(body) = Bbar;
            }
        }

        Mat3<value_type> origin_bar { };
        if (inertia_bar != nullptr) {
            set_frame_array_size(context, 6);
            for (int row = 0; row < 3; ++row) {
                const auto entries = context.load_frame_force(inertia_bar, row);
                for (int column = 0; column < 3; ++column) {
                    origin_bar(row, column) = entries.torque[column];
                }
            }
            set_frame_array_size(context, nv);
            const auto& c = center.com;
            const value_type trace = origin_bar(0, 0) + origin_bar(1, 1) + origin_bar(2, 2);
            const Vec3<value_type> both = origin_bar * c + origin_bar.transpose() * c;
            com_bar += (both - c * (trace + trace)) * center.mass;
        }

        // Root to leaf: the adjoints of every I_i and B_i, then those of v_i and the rigid dual.
        const value_type half { typename Context::scalar_type(0.5) };
        const Mat3<value_type> moment_bar = Mat3<value_type>::skew(com_bar * (inverse_mass * half));
        const motion momentum_bar { Vec3<value_type> { }, com_rate_bar * inverse_mass };
        for (int body = 0; body < context.body_count(); ++body) {
            if (!body_moves(context, body)) {
                continue;
            }
            const int parent = context.parent(body);
            if (body_moves(context, parent)) {
                context.inertia6(body) += context.inertia6(parent);
                if (coriolis) {
                    context.coriolis6(body) += context.coriolis6(parent);
                }
            }
            const matrix& inertia = context.tangent_inertia6(body);
            const motion velocity = context.world_v(body);
            matrix Ibar = context.inertia6(body);
            force vbar { };
            if (has_coriolis) {
                coriolis_body_cotangent(context.coriolis6(body), velocity, inertia, vbar, Ibar);
            } else if (has_rate) {
                const matrix& Dbar = context.coriolis6(body);
                vbar += rigid_cotangent(Dbar, inertia);
                add_rigid_inertia_cotangent(Dbar, velocity, one, Ibar);
            }
            if (centroidal) {
                // c M = the first moment, the upper right block [m c]x of each I; l = M dc/dt.
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column) {
                        Ibar(row, column + 3) += moment_bar(row, column);
                    }
                }
                if (has_rate) {
                    vbar += inertia.mul(momentum_bar);
                    add_outer(Ibar, momentum_bar, velocity, one);
                }
                if (inertia_bar != nullptr) {
                    for (int row = 0; row < 3; ++row) {
                        for (int column = 0; column < 3; ++column) {
                            Ibar(row, column) += origin_bar(row, column);
                        }
                    }
                }
            }
            context.world_a(body) = as_motion(vbar);
            context.force(body) = rigid_cotangent(Ibar, inertia);
        }

        // Leaf to root: the velocity adjoint through v_i = v_p + sum s_k v_k and ds_k, and Phi.
        for (int body = context.body_count() - 1; body >= 0; --body) {
            if (!body_moves(context, body)) {
                continue;
            }
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            const motion velocity = context.world_v(body);
            force V = as_force(context.world_a(body));
            force Phi = context.force(body);
            for (int column = 0; column < dimension; ++column) {
                const int k = vi + column;
                const force dsbar = as_force(context.coord_e(k));
                V += cross_force(context.world_subspace(k), dsbar);
                Phi += cross_force(context.world_subspace(k),
                    as_force(context.coord_c0(k)) + force_negated(cross_force(velocity, dsbar)));
            }
            // s_k gets V v_k from v_i = v_p + sum s_k v_k.
            Phi += cross_force(world_joint_motion(context, body, v), V);
            for (int column = 0; column < dimension; ++column) {
                const motion s_k = context.world_subspace(vi + column);
                if (context.v_bar_output != nullptr) {
                    context.accumulate_v_bar(body, column, motion_force_dot(s_k, V));
                }
                if (context.q_bar_output != nullptr) {
                    context.accumulate_q_bar(body, column, motion_force_dot(s_k, Phi));
                }
            }
            const int parent = context.parent(body);
            if (body_moves(context, parent)) {
                context.world_a(parent) += as_motion(V);
                context.force(parent) += Phi;
            }
        }
    }

    // C(q, v) and dA_G(q, v) with their tangents along (dq, dv), each output optional: C and dC as
    // C[row * nv + column], the rates as array[column * 6 + entry], all added onto outputs that
    // start at zero. Scratch: velocity() = w_i, world_v() = v_i, world_a() = dv_i, inertia6(),
    // coriolis6(), tangent_inertia6() and tangent_coriolis6() = I, B^T and their tangents, then
    // their composites, coord_dv() = ds_k, coord_c0() = its rotation w x s_k and coord_e() = the
    // tangent of ds_k.
    template <class Context>
    ARTICULUS_HD void dense_jvp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* dq, const typename Context::scalar_type* dv,
        typename Context::scalar_type* C, typename Context::scalar_type* dC,
        typename Context::scalar_type* rate, typename Context::scalar_type* drate)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using force = SpatialForce<value_type>;
        using matrix = SpatialMatrix6<value_type>;
        const bool coriolis = C != nullptr || dC != nullptr;
        const bool centroidal = rate != nullptr || drate != nullptr;
        const bool rate_only = centroidal && !coriolis;
        compute_world_frame(context);
        value_type total_mass { };
        Vec3<value_type> total_moment { }, total_linear_momentum { };
        Vec3<value_type> moment_tangent { }, momentum_tangent { };
        for (int body = 0; body < context.body_count(); ++body) {
            if (!body_moves(context, body)) {
                if (centroidal && body >= 1) {
                    const auto& in = context.inertia(body);
                    const auto& wt = context.minv_world_transform(body);
                    total_mass = total_mass + in.mass;
                    total_moment += (wt.r + wt.E.transpose() * in.center) * in.mass;
                }
                continue;
            }
            const int parent = context.parent(body);
            const bool parent_moves = body_moves(context, parent);
            const motion w = (parent_moves ? context.velocity(parent) : motion { })
                + world_joint_motion(context, body, dq);
            const motion own = world_joint_motion(context, body, v);
            const motion velocity = (parent_moves ? context.world_v(parent) : motion { }) + own;
            const motion velocity_tangent = (parent_moves ? context.world_a(parent) : motion { })
                + cross_motion(w, own) + world_joint_motion(context, body, dv);
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            for (int column = 0; column < dimension; ++column) {
                context.coord_c0(vi + column)
                    = cross_motion(w, context.world_subspace(vi + column));
            }
            context.velocity(body) = w;
            context.world_v(body) = velocity;
            context.world_a(body) = velocity_tangent;
            const matrix inertia = context.inertia_matrix(body).transform_symmetric_to_parent(
                context.minv_world_transform(body));
            const matrix inertia_tangent = rigid_tangent(inertia, w);
            context.inertia6(body) = inertia;
            context.tangent_inertia6(body) = inertia_tangent;
            if (rate_only) {
                context.coriolis6(body) = rigid_tangent(inertia, velocity);
                context.tangent_coriolis6(body) = rigid_tangent(inertia, velocity_tangent)
                    + rigid_tangent(inertia_tangent, velocity);
            } else {
                context.coriolis6(body) = coriolis_body_matrix_transposed(velocity, inertia);
                context.tangent_coriolis6(body)
                    = coriolis_body_matrix_transposed(velocity_tangent, inertia)
                    + coriolis_body_matrix_transposed(velocity, inertia_tangent);
            }
            for (int column = 0; column < dimension; ++column) {
                const int k = vi + column;
                const motion s_k = context.world_subspace(k);
                context.coord_dv(k) = cross_motion(velocity, s_k);
                context.coord_e(k) = cross_motion(velocity_tangent, s_k)
                    + cross_motion(velocity, context.coord_c0(k));
            }
            if (centroidal && body >= 1) {
                total_mass = total_mass + inertia(3, 3);
                total_moment += Vec3<value_type> { inertia(2, 4), inertia(0, 5), inertia(1, 3) };
                total_linear_momentum += inertia.mul(velocity).force;
                moment_tangent += Vec3<value_type> { inertia_tangent(2, 4), inertia_tangent(0, 5),
                    inertia_tangent(1, 3) };
                momentum_tangent
                    += (inertia_tangent.mul(velocity) + inertia.mul(velocity_tangent)).force;
            }
        }
        CompositeCenter<value_type> center { };
        const value_type inverse_mass = centroidal
            ? value_type(typename Context::scalar_type(1)) / total_mass
            : value_type { };
        if (centroidal) {
            center.mass = total_mass;
            center.com = total_moment * inverse_mass;
            center.rate = total_linear_momentum * inverse_mass;
        }
        const Vec3<value_type> com_tangent = moment_tangent * inverse_mass;
        const Vec3<value_type> com_rate_tangent = momentum_tangent * inverse_mass;
        const int nv = context.velocity_dimension();

        for (int body = context.body_count() - 1; body >= 0; --body) {
            if (!body_moves(context, body)) {
                continue;
            }
            const matrix& Ic = context.inertia6(body);
            const matrix& Bt = context.coriolis6(body);
            const matrix& dIc = context.tangent_inertia6(body);
            const matrix& dBt = context.tangent_coriolis6(body);
            const int begin = context.ancestor_column_begin(body);
            const int end = context.ancestor_column_end(body);
            const int dimension = context.joint_dimension(body);
            const int above_end = end - dimension;
            const int vi = context.velocity_index(body);
            for (int column = 0; column < dimension; ++column) {
                const int k = vi + column;
                const motion s_k = context.world_subspace(k);
                const motion ds_k = context.coord_dv(k);
                const motion turned_k = context.coord_c0(k);
                const motion dds_k = context.coord_e(k);
                if (rate_only) {
                    const force r = Ic.mul(ds_k) + Bt.mul(s_k);
                    const force G = Ic.mul(s_k);
                    if (rate != nullptr) {
                        context.add_frame_motion(rate, k,
                            motion {
                                r.torque - center.com.cross(r.force) - center.rate.cross(G.force),
                                r.force });
                    }
                    if (drate != nullptr) {
                        const force dr
                            = dIc.mul(ds_k) + Ic.mul(dds_k) + dBt.mul(s_k) + Bt.mul(turned_k);
                        const force dG = dIc.mul(s_k) + Ic.mul(turned_k);
                        context.add_frame_motion(drate, k,
                            motion { dr.torque - com_tangent.cross(r.force)
                                    - center.com.cross(dr.force) - com_rate_tangent.cross(G.force)
                                    - center.rate.cross(dG.force),
                                dr.force });
                    }
                    continue;
                }
                const force F = Ic.mul(ds_k) + Bt.transpose_mul(s_k);
                const force dF = (dC != nullptr || drate != nullptr)
                    ? (dIc.mul(ds_k) + Ic.mul(dds_k) + dBt.transpose_mul(s_k)
                          + Bt.transpose_mul(turned_k))
                    : force { };
                if (coriolis) {
                    for (int index = begin; index < end; ++index) {
                        const int j = context.ancestor_column(index);
                        const motion s_j = context.world_subspace(j);
                        if (C != nullptr) {
                            context.add_frame_entry(C, j, nv, k, motion_force_dot(s_j, F));
                        }
                        if (dC != nullptr) {
                            context.add_frame_entry(dC, j, nv, k,
                                motion_force_dot(context.coord_c0(j), F)
                                    + motion_force_dot(s_j, dF));
                        }
                    }
                }
                if (above_end > begin || centroidal) {
                    const force G = Ic.mul(s_k);
                    const force H = Bt.mul(s_k);
                    const force dG = (dC != nullptr || drate != nullptr)
                        ? (dIc.mul(s_k) + Ic.mul(turned_k))
                        : force { };
                    const force dH = (dC != nullptr || drate != nullptr)
                        ? (dBt.mul(s_k) + Bt.mul(turned_k))
                        : force { };
                    if (coriolis) {
                        for (int index = begin; index < above_end; ++index) {
                            const int j = context.ancestor_column(index);
                            const motion s_j = context.world_subspace(j);
                            const motion ds_j = context.coord_dv(j);
                            if (C != nullptr) {
                                context.add_frame_entry(C, k, nv, j,
                                    motion_force_dot(ds_j, G) + motion_force_dot(s_j, H));
                            }
                            if (dC != nullptr) {
                                context.add_frame_entry(dC, k, nv, j,
                                    motion_force_dot(context.coord_e(j), G)
                                        + motion_force_dot(ds_j, dG)
                                        + motion_force_dot(context.coord_c0(j), H)
                                        + motion_force_dot(s_j, dH));
                            }
                        }
                    }
                    if (centroidal) {
                        const force r = F + H;
                        const force dr = dF + dH;
                        if (rate != nullptr) {
                            context.add_frame_motion(rate, k,
                                motion { r.torque - center.com.cross(r.force)
                                        - center.rate.cross(G.force),
                                    r.force });
                        }
                        if (drate != nullptr) {
                            context.add_frame_motion(drate, k,
                                motion { dr.torque - com_tangent.cross(r.force)
                                        - center.com.cross(dr.force)
                                        - com_rate_tangent.cross(G.force)
                                        - center.rate.cross(dG.force),
                                    dr.force });
                        }
                    }
                }
            }
            const int parent = context.parent(body);
            if (body_moves(context, parent)) {
                context.inertia6(parent) += Ic;
                context.coriolis6(parent) += Bt;
                context.tangent_inertia6(parent) += dIc;
                context.tangent_coriolis6(parent) += dBt;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
