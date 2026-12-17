#pragma once

// clang-format off
/**
 * @file parameter_regressor.hpp
 * @brief Shared host/device/SIMD core kernels for dense RNEA parameter Jacobians:
 * - inertial torque regressor @f$Y(q,v,a) = \partial\tau/\partial\pi \in \mathbb{R}^{n_v \times 10 N_b}@f$
 * - body-placement Jacobian @f$\partial\tau/\partial\eta \in \mathbb{R}^{n_v \times 6 N_b}@f$
 * - gravity Jacobian @f$\partial\tau/\partial g_{\mathrm{grav}} \in \mathbb{R}^{n_v \times 3}@f$
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/detail/core/world_frame.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>

namespace articulus::detail::algorithm_core
{

    // Lightweight O(nb) gravity Jacobian pass: computes d_tau / d_gravity (nv x 3) from already
    // computed Xup (and minv_world_transform + world_subspace if world_ready == true). Uses
    // context.force(body) as scratch: force(body).torque.x = subtree mass M_b, force(body).force =
    // shifted-world composite first moment h_b = sum_{j >= b} m_j c_j^W.
    //
    // For each coordinate k on body b with world subspace s_k = (w_k, v_k):
    //   d tau_k / d g = h_b x w_k - M_b v_k.
    template <class Context, class EmitGravity, class Exec = SerialExec>
    ARTICULUS_HD void rnea_gravity_jacobian_pass(
        Context& context, bool world_ready, EmitGravity&& emit_gravity, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        if (!world_ready) {
            compute_world_frame(context, exec);
        }
        const int count = context.body_count();
        exec.par_for(count, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const value_type mass = context.body_mass(body);
            const Vec3<value_type> h_local = context.body_first_moment(body);
            const auto& world = context.minv_world_transform(body);
            // World position of COM: p_c = r + E^T c  =>  h_world = m * r + E^T (m * c).
            const Vec3<value_type> h_world = world.r * mass + world.E.transpose() * h_local;
            context.force(body)
                = SpatialForce<value_type> { { mass, value_type(0), value_type(0) }, h_world };
        });
        exec.sync();
        exec.dag_bwd_colored(
            context,
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const value_type mass = context.force(body).torque.x;
                const Vec3<value_type> h = context.force(body).force;
                const int dimension = context.joint_dimension(body);
                const int vi = context.velocity_index(body);
                for (int column = 0; column < dimension; ++column) {
                    const int k = vi + column;
                    const auto s = context.world_subspace(k);
                    const Vec3<value_type> row = h.cross(s.angular) - s.linear * mass;
                    emit_gravity(k, row);
                }
            },
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int parent = context.parent(body);
                if (parent >= 0) {
                    context.force(parent).torque.x += context.force(body).torque.x;
                    context.force(parent).force += context.force(body).force;
                }
            });
    }

    // Compute the 6 shifted-world mount basis twists E_{anc, m}^W and corresponding
    // dv_{anc, m} = -E_m^W x v_{parent}^W, c0_{anc, m} = -E_m^W x a_{parent}^W - dv_m x
    // v_{parent}^W for body `anc`'s placement Xtree[anc] (right-trivialized SE(3) twist in
    // angular-first order).
    template <class Context>
    ARTICULUS_HD void mount_placement_world_terms(Context& context,
        const SpatialMotion<typename Context::value_type>& root, int anc,
        SpatialMotion<typename Context::value_type> e_out[6],
        SpatialMotion<typename Context::value_type> dv_out[6],
        SpatialMotion<typename Context::value_type> c0_out[6])
    {
        using value_type = typename Context::value_type;
        const int parent = context.parent(anc);
        const SpatialTransform<value_type> world_mount = parent >= 0
            ? SpatialTransform<value_type>::compose(
                  context.body_xtree(anc), context.minv_world_transform(parent))
            : SpatialTransform<value_type>::compose(context.body_xtree(anc),
                  SpatialTransform<value_type> { Mat3<value_type>::identity(),
                      context.minv_world_transform(0).r - context.xup(0).r });
        const SpatialMotion<value_type> parent_v
            = parent >= 0 ? context.world_v(parent) : SpatialMotion<value_type> { };
        const SpatialMotion<value_type> parent_a = parent >= 0 ? context.world_a(parent) : root;

        for (int m = 0; m < 6; ++m) {
            SpatialMotion<value_type> basis { };
            if (m < 3) {
                basis.angular[m] = value_type(1);
            } else {
                basis.linear[m - 3] = value_type(1);
            }
            const SpatialMotion<value_type> e_w = world_mount.apply_motion_to_parent(basis);
            const SpatialMotion<value_type> dv = -cross_motion(e_w, parent_v);
            const SpatialMotion<value_type> c0
                = -cross_motion(e_w, parent_a) - cross_motion(dv, parent_v);
            e_out[m] = e_w;
            dv_out[m] = dv;
            c0_out[m] = c0;
        }
    }

    // Core multi-output RNEA parameter regressor: computes any requested subset of
    //   - inertial regressor Y = d_tau / d_pi (nv x 10*nb),
    //   - placement Jacobian d_tau / d_eta (nv x 6*nb),
    //   - gravity Jacobian d_tau / d_g (nv x 3)
    // in one shared kinematics pass.
    //
    // `Emitter` must provide:
    //   emit.add_inertial(int tree_row, int col, value_type val)
    //   emit.add_placement(int tree_row, int col, value_type val)
    //   emit.add_gravity(int tree_row, const Vec3<value_type>& val)
    //
    // Output buffers must be zero-initialized before calling (dirty-buffer safety is enforced by
    // the caller). When `want_placements` is true, `context` must have `world_v`, `world_a`,
    // `inertia6`, and `coriolis6` scratch attached.
    template <class Context, class Emitter, class Exec = SerialExec>
    ARTICULUS_HD void joint_torque_regressor_core(Context& context,
        const SpatialMotion<typename Context::value_type>& root, bool want_inertial,
        bool want_placements, bool want_gravity, Emitter& emit, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        const int count = context.body_count();
        if (count == 0) {
            return;
        }

        if (want_inertial || want_placements) {
            forward_velocities(context, exec);
            forward_accelerations(context, root, exec);
        }
        compute_world_frame(context, exec);

        if (want_inertial) {
            exec.par_for(count, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int begin = context.ancestor_column_begin(body);
                const int end = context.ancestor_column_end(body);
                if (begin == end) {
                    return;
                }
                value_type Y_local[60];
                body_regressor_matrix(context.velocity(body), context.acceleration(body), Y_local);
                const auto& world = context.minv_world_transform(body);
                for (int p = 0; p < 10; ++p) {
                    const SpatialForce<value_type> f_local {
                        { Y_local[0 * 10 + p], Y_local[1 * 10 + p], Y_local[2 * 10 + p] },
                        { Y_local[3 * 10 + p], Y_local[4 * 10 + p], Y_local[5 * 10 + p] }
                    };
                    const SpatialForce<value_type> f_world = world.apply_force_to_parent(f_local);
                    const int col = body * 10 + p;
                    for (int idx = begin; idx < end; ++idx) {
                        const int k = context.ancestor_column(idx);
                        emit.add_inertial(
                            k, col, motion_force_dot(context.world_subspace(k), f_world));
                    }
                }
            });
            exec.sync();
        }

        if (want_gravity) {
            rnea_gravity_jacobian_pass(
                context, true,
                [&](int tree_row, const Vec3<value_type>& row) {
                    emit.add_gravity(tree_row, row);
                },
                exec);
        }

        if (!want_placements) {
            return;
        }

        // Placement Jacobian d_tau / d_eta (nv x 6*nb): reuses world-frame composite inertia I^c
        // and composite Coriolis C^c (stored transposed as C^T in coriolis6, matching
        // rnea_derivatives.hpp).
        initialize_rnea_forces(context, exec);
        exec.par_for(count, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const auto& world = context.minv_world_transform(body);
            const SpatialMotion<value_type> v
                = world.apply_motion_to_parent(context.velocity(body));
            const SpatialMotion<value_type> a
                = world.apply_motion_to_parent(context.acceleration(body));
            context.world_v(body) = v;
            context.world_a(body) = a;
            context.force(body) = world.apply_force_to_parent(context.force(body));

            const SpatialMatrix6<value_type> inertia
                = context.inertia_matrix(body).transform_symmetric_to_parent(world);
            context.inertia6(body) = inertia;
            const SpatialForce<value_type> momentum = inertia.mul(v);
            SpatialMatrix6<value_type> C;
            for (int j = 0; j < 6; ++j) {
                SpatialMotion<value_type> basis { };
                if (j < 3) {
                    basis.angular[j] = value_type(1);
                } else {
                    basis.linear[j - 3] = value_type(1);
                }
                const SpatialForce<value_type> inertia_column { { inertia(0, j), inertia(1, j),
                                                                    inertia(2, j) },
                    { inertia(3, j), inertia(4, j), inertia(5, j) } };
                const SpatialForce<value_type> b_column
                    = cross_force(basis, momentum) + cross_force(v, inertia_column);
                const SpatialForce<value_type> i_column
                    = inertia.transpose_mul(cross_motion(v, basis));
                // Stored transposed (row j = column j of C) so transpose_mul applies C and mul
                // applies C^T.
                for (int row = 0; row < 3; ++row) {
                    C(j, row) = b_column.torque[row] - i_column.torque[row];
                    C(j, row + 3) = b_column.force[row] - i_column.force[row];
                }
            }
            context.coriolis6(body) = C;
        });
        exec.sync();

        auto emit_body_placements = [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            SpatialMotion<value_type> e_w[6];
            SpatialMotion<value_type> dv[6];
            SpatialMotion<value_type> c0[6];
            SpatialForce<value_type> f_j[6];
            SpatialForce<value_type> g_j[6];
            const int dimension = context.joint_dimension(body);
            const int vi = context.velocity_index(body);
            const int parent = context.parent(body);
            const SpatialMatrix6<value_type>& inertia = context.inertia6(body);
            const SpatialMatrix6<value_type>& coriolis = context.coriolis6(body);

            // Case 1: ancestor-or-self mounts `anc` affecting `body`'s own coordinates `j`.
            if (dimension > 0) {
                for (int col = 0; col < dimension; ++col) {
                    const SpatialMotion<value_type> s_j = context.world_subspace(vi + col);
                    f_j[col] = inertia.transpose_mul(s_j);
                    g_j[col] = coriolis.mul(s_j);
                }
                for (int anc = body; anc >= 0; anc = context.parent(anc)) {
                    mount_placement_world_terms(context, root, anc, e_w, dv, c0);
                    for (int col = 0; col < dimension; ++col) {
                        const int tree_row = vi + col;
                        for (int m = 0; m < 6; ++m) {
                            emit.add_placement(tree_row, anc * 6 + m,
                                motion_force_dot(c0[m], f_j[col])
                                    + motion_force_dot(dv[m], g_j[col]));
                        }
                    }
                }
            }

            // Case 2: `body`'s mount affecting coordinates `j` strictly above `body`.
            if (parent >= 0) {
                const int parent_begin = context.ancestor_column_begin(parent);
                const int parent_end = context.ancestor_column_end(parent);
                if (parent_begin != parent_end) {
                    mount_placement_world_terms(context, root, body, e_w, dv, c0);
                    for (int m = 0; m < 6; ++m) {
                        const SpatialForce<value_type> h_q = inertia.transpose_mul(c0[m])
                            + coriolis.transpose_mul(dv[m])
                            + cross_force(e_w[m], context.force(body));
                        const int pcol = body * 6 + m;
                        for (int idx = parent_begin; idx < parent_end; ++idx) {
                            const int j = context.ancestor_column(idx);
                            emit.add_placement(
                                j, pcol, motion_force_dot(context.world_subspace(j), h_q));
                        }
                    }
                }
            }
        };

        if constexpr (Exec::is_serial) {
            for (int body = count - 1; body >= 0; --body) {
                emit_body_placements(body);
                const int parent = context.parent(body);
                if (parent >= 0) {
                    context.inertia6(parent) += context.inertia6(body);
                    context.coriolis6(parent) += context.coriolis6(body);
                    context.force(parent) += context.force(body);
                }
            }
        } else {
            exec.dag_bwd_colored(
                context, [](int) { },
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    const int parent = context.parent(body);
                    if (parent >= 0) {
                        context.inertia6(parent) += context.inertia6(body);
                        context.coriolis6(parent) += context.coriolis6(body);
                        context.force(parent) += context.force(body);
                    }
                });
            exec.par_for(count, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE { emit_body_placements(body); });
            exec.sync();
        }
    }

} // namespace articulus::detail::algorithm_core
