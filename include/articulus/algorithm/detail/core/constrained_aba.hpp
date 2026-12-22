#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/manifold/se3.hpp>

#include <limits>
#include <type_traits>
#include <utility>

// The constrained dynamics: M a - J_c^T lambda = tau - h with J_c a + dJ_c v + gamma = 0, by a
// proximal (augmented-Lagrangian) iteration on the contact forces whose inner solve is ABA.
//
// Everything is solved in the contacts' frames: rho_c = P_c A_c + o_c is contact c's residual, with
// A_c its frame's spatial acceleration, P_c the projection on its constrained directions (the
// linear part of a point contact) and o_c the terms that do not depend on a (the classical
// acceleration's w x v, Baumgarte's terms, gravity, which ABA's accelerations include). With
// penalty k = 1 / mu, each iteration solves
//
//   (M + k J^T J) a = tau - h + J^T (lambda_f - k o)      lambda_f <- lambda_f - k rho(a)
//
// and J^T J is a sum over contacts of J_b^T (X_f^T P_c X_f) J_b: a constant spatial inertia
// k X_f^T P_c X_f added to the contact's body. The articulated inertias, and so ABA's factors,
// depend only on (q, mu): they are built once, and each refinement is the matrix-free mass solve
// of inverse_mass_matvec on them with the contact wrenches of lambda_f, added to the first solve.
//
// The contact's coordinates are an invertible map T_c of its frame's residual, r_c = T_c rho_c,
// with lambda = T_c^-T lambda_f, so they change neither the solution nor the factorization.
//
// The context carries, next to the contacts of core/contacts.hpp, the per-contact scratch
// constraint_force() (lambda_f) and constraint_offset() (o_c), contact_motion() as the bodies'
// current accelerations, tangent_force()/tangent_acceleration() for the mass solve, the solve's
// step buffer (constraint_step_begin/store/from) and the first solve's coordinates
// (constraint_base_data).
namespace articulus::detail::algorithm_core
{

    // The refinements taken and the squared norm of the final residual.
    template <class V> struct ConstraintStatus
    {
        int iterations { };
        V residual_squared { };
    };

    // The status of a solve whose factorization failed (with validation, a joint-space inertia
    // that is not clearly positive): a NaN residual, never mistaken for a converged solve. The
    // scalar backend throws before; a batched backend poisons that robot's outputs from it.
    template <class Context>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> failed_constraint_status()
    {
        using scalar = typename Context::scalar_type;
        return { 0, typename Context::value_type(std::numeric_limits<scalar>::quiet_NaN()) };
    }

    // The settings of a first cotangent attempt: its refinements stop at a plateau far above the
    // tolerance instead of lowering mu down to mu_min and running to max_iterations. With
    // redundant contacts an unprojected force cotangent has no exact solution, so the attempt
    // cannot converge, and its caller projects the cotangent and solves again with the settings
    // themselves.
    template <class Settings> struct StopAtStall : Settings
    {
    };

    template <class Settings> struct stops_at_stall : std::false_type
    {
    };

    template <class Settings> struct stops_at_stall<StopAtStall<Settings>> : std::true_type
    {
    };

    template <class Settings>
    ARTICULUS_HD StopAtStall<Settings> stop_at_stall(const Settings& settings)
    {
        StopAtStall<Settings> attempt { };
        static_cast<Settings&>(attempt) = settings;
        return attempt;
    }

    // P_c m: the linear part of a point contact.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_projection(
        const Context& context, int contact, const SpatialMotion<typename Context::value_type>& m)
    {
        if (context.contact_set->is_point(contact)) {
            return { Vec3<typename Context::value_type> { }, m.linear };
        }
        return m;
    }

    // T_c: a frame residual in the contact's coordinates.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_motion_to_coordinates(
        Context& context, int contact, const SpatialMotion<typename Context::value_type>& local)
    {
        switch (context.contact_set->coordinates(contact)) {
        case ReferenceFrame::Local:
            return local;
        case ReferenceFrame::LocalWorldAligned: {
            const auto Et = contact_frame_from_world(context, contact).E.transpose();
            return { Et * local.angular, Et * local.linear };
        }
        default:
            return contact_frame_from_world(context, contact).apply_motion_to_parent(local);
        }
    }

    // T_c^-1: a residual in the contact's coordinates in its frame.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_motion_from_coordinates(
        Context& context, int contact, const SpatialMotion<typename Context::value_type>& given)
    {
        switch (context.contact_set->coordinates(contact)) {
        case ReferenceFrame::Local:
            return given;
        case ReferenceFrame::LocalWorldAligned: {
            const auto E = contact_frame_from_world(context, contact).E;
            return { E * given.angular, E * given.linear };
        }
        default:
            return contact_frame_from_world(context, contact).apply_motion(given);
        }
    }

    // T_c^-T: lambda from lambda_f, the inverse of contact_frame_wrench.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> constraint_force_to_coordinates(
        Context& context, int contact, const SpatialForce<typename Context::value_type>& local)
    {
        switch (context.contact_set->coordinates(contact)) {
        case ReferenceFrame::Local:
            return local;
        case ReferenceFrame::LocalWorldAligned: {
            const auto Et = contact_frame_from_world(context, contact).E.transpose();
            return { Et * local.torque, Et * local.force };
        }
        default:
            return contact_frame_from_world(context, contact).apply_force_to_parent(local);
        }
    }

    // T_c^T: lambda_f from lambda, the inverse of constraint_force_to_coordinates.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> constraint_force_from_coordinates(
        Context& context, int contact, const SpatialForce<typename Context::value_type>& given)
    {
        switch (context.contact_set->coordinates(contact)) {
        case ReferenceFrame::Local:
            return given;
        case ReferenceFrame::LocalWorldAligned: {
            const auto E = contact_frame_from_world(context, contact).E;
            return { E * given.torque, E * given.force };
        }
        default:
            return force_to_child(contact_frame_from_world(context, contact), given);
        }
    }

    // lambda_f from the forces in `lambda` (the contacts' coordinates): the warm start. A point's
    // torque, which its coordinates do not hold, is zero. The world transforms are done.
    template <class Context>
    ARTICULUS_HD void load_constraint_forces(
        Context& context, const typename Context::scalar_type* lambda)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            auto force = constraint_force_from_coordinates(
                context, contact, as_force(load_contact_motion(context, lambda, contact)));
            if (set.is_point(contact)) {
                force.torque = Vec3<value_type> { };
            }
            context.constraint_force(contact) = force;
        }
    }

    // output += value at contact `contact`'s rows and joint j's column `column`, through the
    // context's add_contact_jacobian_entry: the linear part of a point, the motion of a wrench.
    template <class Context>
    ARTICULUS_HD void add_contact_column(Context& context, typename Context::scalar_type* output,
        int contact, int body, int column, const SpatialMotion<typename Context::value_type>& value)
    {
        const auto& set = *context.contact_set;
        const int offset = set.offset[contact];
        if (set.is_point(contact)) {
            for (int row = 0; row < 3; ++row) {
                context.add_contact_jacobian_entry(
                    output, offset + row, body, column, value.linear[row]);
            }
            return;
        }
        for (int row = 0; row < 3; ++row) {
            context.add_contact_jacobian_entry(
                output, offset + row, body, column, value.angular[row]);
            context.add_contact_jacobian_entry(
                output, offset + 3 + row, body, column, value.linear[row]);
        }
    }

    // J_f += the Jacobian of the contacts' frames, P_c X_f S of each column on each contact's
    // path to the root (J_f is zero on entry), through add_contact_jacobian_entry. The kinematics
    // are done.
    template <class Context>
    ARTICULUS_HD void constraint_frame_jacobian(Context& context, typename Context::scalar_type* Jf)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto Xf = contact_placement(context, contact);
            // X: from body j to the contact's body, along the walk.
            SpatialTransform<value_type> X = SpatialTransform<value_type>::identity();
            for (int j = set.body[contact]; j >= 0; j = context.parent(j)) {
                for (int column = 0; column < context.vjp_dimension(j); ++column) {
                    const auto S
                        = Xf.apply_motion(X.apply_motion(context.joint_subspace(j, column)));
                    add_contact_column(context, Jf, contact, j, column,
                        constraint_projection(context, contact, S));
                }
                X = SpatialTransform<value_type>::compose(X, context.xup(j));
            }
        }
    }

    // Each contact frame's transform from the world, through the context's
    // store_constraint_frame. The world transforms are done.
    template <class Context>
    ARTICULUS_HD void store_constraint_frames(
        Context& context, typename Context::scalar_type* frames)
    {
        for (int contact = 0; contact < context.contact_set->count; ++contact) {
            context.store_constraint_frame(
                frames, contact, contact_frame_from_world(context, contact));
        }
    }

    // The contact's values in `output`: the force of a point, the wrench of a wrench contact.
    template <class Context>
    ARTICULUS_HD void store_contact_force(Context& context, typename Context::scalar_type* output,
        int contact, const SpatialForce<typename Context::value_type>& value)
    {
        store_contact_motion(context, output, contact, as_motion(value));
    }

    // The SE(3) logarithm, its right Jacobian's action (or its transpose's) on a pose, as motions.
    // A batched value type (lanes) takes them lane by lane.
    template <class V>
    ARTICULUS_HD SpatialMotion<V> constraint_se3(
        const SE3<V>& pose, int operation, const SpatialMotion<V>& direction)
    {
        if constexpr (std::is_arithmetic_v<V>) {
            const Twist6<V> twist { direction.angular, direction.linear };
            const Twist6<V> result = operation == 0 ? pose.log()
                : operation == 1 ? pose.log_right_jacobian_action(twist)
                                 : pose.log_right_jacobian_transpose_action(twist);
            return { result.angular, result.linear };
        } else {
            using S = std::decay_t<decltype(std::declval<const V&>().lane(0))>;
            constexpr int width = V::width;
            S out[6][width] { };
            for (int lane = 0; lane < width; ++lane) {
                SE3<S> one { };
                for (int i = 0; i < 9; ++i) {
                    one.rotation.rotation.v[i] = pose.rotation.rotation.v[i].lane(lane);
                }
                one.translation = { pose.translation.x.lane(lane), pose.translation.y.lane(lane),
                    pose.translation.z.lane(lane) };
                const SpatialMotion<S> d { { direction.angular.x.lane(lane),
                                               direction.angular.y.lane(lane),
                                               direction.angular.z.lane(lane) },
                    { direction.linear.x.lane(lane), direction.linear.y.lane(lane),
                        direction.linear.z.lane(lane) } };
                const auto value = constraint_se3(one, operation, d);
                for (int k = 0; k < 3; ++k) {
                    out[k][lane] = value.angular[k];
                    out[3 + k][lane] = value.linear[k];
                }
            }
            return { { V::load(out[0]), V::load(out[1]), V::load(out[2]) },
                { V::load(out[3]), V::load(out[4]), V::load(out[5]) } };
        }
    }

    template <class V> ARTICULUS_HD V motion_squared_norm(const SpatialMotion<V>& m)
    {
        return m.angular.squared_norm() + m.linear.squared_norm();
    }

    // The placement error of the contact frame against its reference, in the frame: the position
    // error of a point, the logarithm of M_ref^-1 M_f for a wrench. The references hold 7 values
    // per contact, a unit quaternion (w, x, y, z) and a position, as a free-flyer configuration.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_placement_error(
        Context& context, int contact)
    {
        using value_type = typename Context::value_type;
        const auto value = [&](int entry) { return context.constraint_reference(contact, entry); };
        const auto W = contact_frame_from_world(context, contact);
        const Vec3<value_type> d = W.r - Vec3<value_type> { value(4), value(5), value(6) };
        if (context.contact_set->is_point(contact)) {
            return { Vec3<value_type> { }, W.E * d };
        }
        const Mat3<value_type> Rt
            = Quaternion<value_type> { value(0), value(1), value(2), value(3) }
                  .unit_matrix()
                  .transpose();
        const SE3<value_type> error { SO3<value_type>(Rt * W.E.transpose()), Rt * d };
        return constraint_se3(error, 0, SpatialMotion<value_type> { });
    }

    // gamma in the frame: Kd P V + Kp P e.
    template <class Context, class Settings>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_baumgarte(Context& context,
        const Settings& settings, int contact, const SpatialMotion<typename Context::value_type>& V)
    {
        using value_type = typename Context::value_type;
        SpatialMotion<value_type> gamma { };
        if (settings.Kd != 0) {
            gamma += V * value_type(settings.Kd);
        }
        if (settings.Kp != 0 && context.constraint_references != nullptr) {
            gamma += constraint_placement_error(context, contact) * value_type(settings.Kp);
        }
        return constraint_projection(context, contact, gamma);
    }

    // o_c of the dynamics, and lambda_f = 0. The bodies' velocities, and the world transforms, are
    // done; root is ABA's root acceleration (minus gravity), which its accelerations include.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_dynamics_offsets(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const auto V = X.apply_motion(context.velocity(set.body[contact]));
            SpatialMotion<value_type> offset = constraint_baumgarte(context, settings, contact, V)
                - contact_frame_from_world(context, contact).apply_motion(root);
            if (set.is_point(contact)
                || set.coordinates(contact) == ReferenceFrame::LocalWorldAligned) {
                offset.linear += V.angular.cross(V.linear);
            }
            context.constraint_offset(contact) = constraint_projection(context, contact, offset);
            context.constraint_force(contact) = SpatialForce<value_type> { };
        }
    }

    // o_c = -T_c^-1 b_c for a solve with J_c x = b (in the contacts' coordinates; null is zero),
    // and lambda_f = 0.
    template <class Context>
    ARTICULUS_HD void constraint_solve_offsets(
        Context& context, const typename Context::scalar_type* b)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            SpatialMotion<value_type> offset { };
            if (b != nullptr) {
                offset = -constraint_projection(context, contact,
                    constraint_motion_from_coordinates(
                        context, contact, load_contact_motion(context, b, contact)));
            }
            context.constraint_offset(contact) = offset;
            context.constraint_force(contact) = SpatialForce<value_type> { };
        }
    }

    // articulated_inertia() += k X_f^T P_c X_f of every contact, and with bias
    // articulated_bias() += X_f^T (k o_c - lambda_f): the contact wrench X_f^T (lambda_f - k o_c)
    // taken as an external force. Because X_f.E is orthogonal, X_f^T P_c X_f depends only on
    // r = X_f.r: [[(||r||^2 I - r r^T) + rot I, [r]_x], [-[r]_x, I]] with rot = 0 (Point) or 1
    // (Wrench).
    template <class Context>
    ARTICULUS_HD void add_constraint_inertias(
        Context& context, typename Context::value_type penalty, bool bias)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            decltype(auto) inertia = context.articulated_inertia(body);
            const value_type rx = X.r.x;
            const value_type ry = X.r.y;
            const value_type rz = X.r.z;
            const value_type krx = penalty * rx;
            const value_type kry = penalty * ry;
            const value_type krz = penalty * rz;
            const value_type xx = krx * rx;
            const value_type yy = kry * ry;
            const value_type zz = krz * rz;
            const value_type xy = -(krx * ry);
            const value_type xz = -(krx * rz);
            const value_type yz = -(kry * rz);
            const value_type rot = set.is_point(contact) ? value_type(0) : penalty;

            inertia(0, 0) += yy + zz + rot;
            inertia(1, 1) += xx + zz + rot;
            inertia(2, 2) += xx + yy + rot;
            inertia(0, 1) += xy;
            inertia(1, 0) += xy;
            inertia(0, 2) += xz;
            inertia(2, 0) += xz;
            inertia(1, 2) += yz;
            inertia(2, 1) += yz;

            inertia(0, 4) -= krz;
            inertia(4, 0) -= krz;
            inertia(0, 5) += kry;
            inertia(5, 0) += kry;
            inertia(1, 3) += krz;
            inertia(3, 1) += krz;
            inertia(1, 5) -= krx;
            inertia(5, 1) -= krx;
            inertia(2, 3) -= kry;
            inertia(3, 2) -= kry;
            inertia(2, 4) += krx;
            inertia(4, 2) += krx;

            inertia(3, 3) += penalty;
            inertia(4, 4) += penalty;
            inertia(5, 5) += penalty;
            if constexpr (!std::is_lvalue_reference_v<decltype(inertia)>) {
                context.set_articulated_inertia(body, inertia);
            }
            if (bias) {
                context.articulated_bias(body) += X.apply_force_to_parent(
                    as_force(context.constraint_offset(contact) * penalty)
                    - context.constraint_force(contact));
            }
        }
    }

    // ABA's position-only factors of M + k J^T J.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD bool constraint_factorization(
        Context& context, typename Context::value_type penalty, const Exec& exec = { })
    {
        initialize_aba_position_only(context, exec);
        if (exec.is_leader()) {
            add_constraint_inertias(context, penalty, false);
        }
        exec.sync();
        if constexpr (Context::has_mimic) {
            initialize_mimic_clusters(context);
            return backward_aba_clustered<false>(context);
        } else {
            return backward_aba_position_only(context, exec);
        }
    }

    // The mass solve on the factors, with tangent_force() as the bodies' bias and the step buffer
    // as the residual and the result.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void constraint_mass_solve(Context& context, const Exec& exec = { })
    {
        if constexpr (Context::has_mimic) {
            solve_mass_clustered_from_aba_factors(context);
        } else {
            solve_mass_from_aba_factors(context, exec);
        }
    }

    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_residual(
        Context& context, int contact)
    {
        const auto& set = *context.contact_set;
        return constraint_projection(context, contact,
                   contact_placement(context, contact)
                       .apply_motion(context.contact_motion(set.body[contact])))
            + context.constraint_offset(contact);
    }

    // The refinements. The first solve, at the factors' mu (context.constraint_mu), left its
    // coordinates in x and in constraint_base_data, its bodies' accelerations in acceleration()
    // and contact_motion(), and its forces in constraint_base_force(). Each refinement solves for
    // the change of lambda_f since then, x = x_0 + (M + k J^T J)^-1 J^T (lambda_f - lambda_0), so
    // nothing accumulates across refinements. When a refinement does not shrink the residual by
    // settings.mu_stall, mu decreases by settings.mu_decrease (down to settings.mu_min) and
    // `resolve(penalty)` refactors and solves again at the current lambda_f. Ends with lambda_f
    // updated from the final residual, which makes the dynamics hold exactly for the returned x.
    template <class Context, class Settings, class Resolve, class Exec = SerialExec>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constraint_iterate(Context& context,
        const Settings& settings, typename Context::scalar_type* x, Resolve&& resolve,
        const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        using scalar_type = typename Context::scalar_type;
        const auto& set = *context.contact_set;
        const scalar_type tolerance = settings.tolerance * settings.tolerance;
        const scalar_type stall = settings.mu_stall * settings.mu_stall;
        ConstraintStatus<value_type> status { };
        value_type previous { };
        bool compare = false;
        for (int iteration = 0;; ++iteration) {
            const value_type penalty = value_type(scalar_type(1) / context.constraint_mu);
            value_type norm { };
            bool done = false;
            bool stall_stop = false;
            bool need_resolve = false;
            if (exec.is_leader()) {
                for (int contact = 0; contact < set.count; ++contact) {
                    const auto rho = constraint_residual(context, contact);
                    norm += motion_squared_norm(rho);
                    context.constraint_force(contact) += as_force(rho * (-penalty));
                }
                status.iterations = iteration;
                status.residual_squared = norm;
                done = iteration >= settings.max_iterations
                    || context.constraint_converged(norm, tolerance);
                if constexpr (stops_at_stall<Settings>::value) {
                    stall_stop = !done && compare
                        && context.constraint_stalled(
                            norm, previous, scalar_type(0.81), scalar_type(1e4) * tolerance);
                }
                need_resolve = !done && !stall_stop && compare
                    && context.constraint_mu > settings.mu_min
                    && context.constraint_stalled(norm, previous, stall, tolerance);
            }
            if (exec.any_true(done || stall_stop)) {
                return status;
            }
            if (exec.any_true(need_resolve)) {
                const scalar_type mu = context.constraint_mu * settings.mu_decrease;
                context.constraint_mu = mu > settings.mu_min ? mu : settings.mu_min;
                if (!resolve(value_type(scalar_type(1) / context.constraint_mu))) {
                    return failed_constraint_status<Context>();
                }
                compare = false;
                continue;
            }
            previous = norm;
            compare = true;
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                context.tangent_force(body) = SpatialForce<value_type> { };
            });
            exec.sync();
            if (exec.is_leader()) {
                for (int contact = 0; contact < set.count; ++contact) {
                    context.tangent_force(set.body[contact])
                        += contact_placement(context, contact)
                               .apply_force_to_parent(context.constraint_base_force(contact)
                                   - context.constraint_force(contact));
                }
            }
            context.constraint_step_begin(nullptr);
            exec.sync();
            constraint_mass_solve(context, exec);
            exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                context.contact_motion(body)
                    = context.acceleration(body) + context.tangent_acceleration(body);
            });
            if (exec.is_leader()) {
                context.constraint_step_from(x, context.constraint_base_data);
            }
            exec.sync();
        }
    }

    // The bases of the refinements: the forces they start from.
    template <class Context> ARTICULUS_HD void keep_constraint_base_forces(Context& context)
    {
        for (int contact = 0; contact < context.contact_set->count; ++contact) {
            context.constraint_base_force(contact) = context.constraint_force(contact);
        }
    }

    // lambda in the contacts' coordinates from lambda_f.
    template <class Context>
    ARTICULUS_HD void store_constraint_forces(
        Context& context, typename Context::scalar_type* lambda)
    {
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            store_contact_force(context, lambda, contact,
                constraint_force_to_coordinates(
                    context, contact, context.constraint_force(contact)));
        }
    }

    // The dynamics' solve at the current lambda_f with penalty k: ABA on M + k J^T J with the
    // contact wrenches X_f^T (lambda_f - k o_c), the base of the refinements.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD bool constraint_dynamics_solve(Context& context,
        const SpatialMotion<typename Context::value_type>& root,
        typename Context::value_type penalty, typename Context::scalar_type* a,
        const Exec& exec = { })
    {
        initialize_aba(context, exec);
        if (exec.is_leader()) {
            add_constraint_inertias(context, penalty, true);
        }
        exec.sync();
        bool succeeded;
        if constexpr (Context::has_mimic) {
            initialize_mimic_clusters(context);
            succeeded = backward_aba_clustered<true>(context);
            if (succeeded) {
                forward_aba_clustered(context, root);
            }
        } else {
            succeeded = backward_aba(context, exec);
            if (succeeded) {
                forward_aba(context, root, exec);
            }
        }
        if (exec.is_leader()) {
            context.finish_aba();
        }
        exec.sync();
        if (!succeeded) {
            return false;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            context.contact_motion(body) = context.acceleration(body);
        });
        if (exec.is_leader()) {
            context.constraint_copy(context.constraint_base_data, a);
            keep_constraint_base_forces(context);
        }
        exec.sync();
        return true;
    }

    // a and lambda of the constrained dynamics. The kinematics and the bodies' velocities are done.
    // With settings.warm_start the refinements start from the forces in `lambda`.
    template <class Context, class Settings, class Exec = SerialExec>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constrained_aba(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        typename Context::scalar_type* a, typename Context::scalar_type* lambda,
        const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        contact_world_transforms(context, exec);
        if (exec.is_leader()) {
            constraint_dynamics_offsets(context, root, settings);
            if (settings.warm_start) {
                load_constraint_forces(context, lambda);
            }
        }
        exec.sync();
        context.constraint_mu = settings.mu;
        if (!constraint_dynamics_solve(context, root, value_type(1 / settings.mu), a, exec)) {
            return failed_constraint_status<Context>();
        }
        const auto status = constraint_iterate(
            context, settings, a,
            [&](value_type penalty) {
                return constraint_dynamics_solve(context, root, penalty, a, exec);
            },
            exec);
        if (exec.is_leader()) {
            store_constraint_forces(context, lambda);
        }
        exec.sync();
        return status;
    }

    // The system's solve at the current lambda_f with penalty k, on its factors: the mass solve
    // of b1 with the contact wrenches X_f^T (lambda_f - k o_c), the base of the refinements.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void constraint_system_solve(Context& context,
        typename Context::value_type penalty, const typename Context::scalar_type* b1,
        typename Context::scalar_type* x, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            context.tangent_force(body) = SpatialForce<value_type> { };
        });
        exec.sync();
        if (exec.is_leader()) {
            for (int contact = 0; contact < set.count; ++contact) {
                context.tangent_force(set.body[contact])
                    += contact_placement(context, contact)
                           .apply_force_to_parent(
                               as_force(context.constraint_offset(contact) * penalty)
                               - context.constraint_force(contact));
            }
        }
        context.constraint_step_begin(b1);
        exec.sync();
        constraint_mass_solve(context, exec);
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            context.acceleration(body) = context.tangent_acceleration(body);
            context.contact_motion(body) = context.tangent_acceleration(body);
        });
        if (exec.is_leader()) {
            context.constraint_step_store(x);
            context.constraint_step_store(context.constraint_base_data);
            keep_constraint_base_forces(context);
        }
        exec.sync();
    }

    // x and y of K (x, y) = (b1, b2), K = [M -J_c^T; J_c 0], on the factors of
    // constraint_factorization or constrained_aba (context.constraint_mu), from the offsets
    // already in constraint_offset() and lambda_f = 0. b1 is read through constraint_step_begin
    // (null is zero) and must stay valid; y may be null.
    template <class Context, class Settings, class Exec = SerialExec>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constraint_solve_from_offsets(
        Context& context, const Settings& settings, const typename Context::scalar_type* b1,
        typename Context::scalar_type* x, typename Context::scalar_type* y, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        constraint_system_solve(context,
            value_type(typename Context::scalar_type(1) / context.constraint_mu), b1, x, exec);
        const auto status = constraint_iterate(
            context, settings, x,
            [&](value_type penalty) {
                const bool factored = constraint_factorization(context, penalty, exec);
                if (exec.is_leader()) {
                    context.finish_aba();
                }
                exec.sync();
                if (factored) {
                    constraint_system_solve(context, penalty, b1, x, exec);
                }
                return factored;
            },
            exec);
        if (y != nullptr && exec.is_leader()) {
            store_constraint_forces(context, y);
        }
        exec.sync();
        return status;
    }

    template <class Context, class Settings, class Exec = SerialExec>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constrained_solve(Context& context,
        const Settings& settings, const typename Context::scalar_type* b1,
        const typename Context::scalar_type* b2, typename Context::scalar_type* x,
        typename Context::scalar_type* y, const Exec& exec = { })
    {
        if (exec.is_leader()) {
            constraint_solve_offsets(context, b2);
        }
        exec.sync();
        return constraint_solve_from_offsets(context, settings, b1, x, y, exec);
    }

    // The direct solve's free dynamics: a without the contacts (plain ABA), and the contacts'
    // residual there in their coordinates, r. The kinematics and the bodies' velocities are done.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_free_dynamics(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        typename Context::scalar_type* r)
    {
        const auto& set = *context.contact_set;
        contact_world_transforms(context);
        constraint_dynamics_offsets(context, root, settings);
        if constexpr (Context::has_mimic) {
            aba_clustered(context, root);
        } else {
            aba(context, root);
        }
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_motion(body) = context.acceleration(body);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            store_contact_motion(context, r, contact,
                constraint_motion_to_coordinates(
                    context, contact, constraint_residual(context, contact)));
        }
    }

    // The direct solve's free terms by RNEA at a = 0 (the context's a_input is zero): h, RNEA's
    // torques (nv), and the contacts' residual there in their frames, r. The kinematics are done.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_rnea_free(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        typename Context::scalar_type* h, typename Context::scalar_type* r)
    {
        const auto& set = *context.contact_set;
        contact_world_transforms(context);
        context.tau_output = h;
        rnea(context, root);
        constraint_dynamics_offsets(context, root, settings);
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_motion(body) = context.acceleration(body);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            store_contact_motion(context, r, contact, constraint_residual(context, contact));
        }
    }

    // o_c of the impulses, (1 + e) P V_c, and lambda_f = 0. The bodies' velocities are done.
    template <class Context>
    ARTICULUS_HD void impulse_offsets(Context& context, typename Context::value_type restitution)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto V = contact_placement(context, contact)
                               .apply_motion(context.velocity(set.body[contact]));
            context.constraint_offset(contact)
                = constraint_projection(context, contact, V) * (value_type(1) + restitution);
            context.constraint_force(contact) = SpatialForce<value_type> { };
        }
    }

    // The direct solve's free residual of the impulses, (1 + e) J_c v in the contacts'
    // coordinates.
    template <class Context>
    ARTICULUS_HD void impulse_free_residual(Context& context,
        typename Context::value_type restitution, typename Context::scalar_type* r)
    {
        const auto& set = *context.contact_set;
        contact_world_transforms(context);
        impulse_offsets(context, restitution);
        for (int contact = 0; contact < set.count; ++contact) {
            store_contact_motion(context, r, contact,
                constraint_motion_to_coordinates(
                    context, contact, context.constraint_offset(contact)));
        }
    }

    // The velocity change dv and the impulses of an impact with restitution e:
    // M dv - J_c^T Lambda = 0, J_c dv = -(1 + e) J_c v. The bodies' velocities are done.
    template <class Context, class Settings, class Exec = SerialExec>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> impulse_dynamics(Context& context,
        const Settings& settings, typename Context::value_type restitution,
        typename Context::scalar_type* dv, typename Context::scalar_type* impulse,
        const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        contact_world_transforms(context, exec);
        context.constraint_mu = settings.mu;
        if (!constraint_factorization(context, value_type(1 / settings.mu), exec)) {
            if (exec.is_leader()) {
                context.finish_aba();
            }
            exec.sync();
            return failed_constraint_status<Context>();
        }
        if (exec.is_leader()) {
            context.finish_aba();
            impulse_offsets(context, restitution);
            if (settings.warm_start) {
                load_constraint_forces(context, impulse);
            }
        }
        exec.sync();
        return constraint_solve_from_offsets(context, settings, nullptr, dv, impulse, exec);
    }

} // namespace articulus::detail::algorithm_core
