#pragma once

#include <articulus/algorithm/detail/core/frame_support.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

namespace articulus::detail::algorithm_core
{

    // The poses, velocities and accelerations of some frames, with their JVPs and VJPs, all in the
    // local frame and without gravity (like forward_accelerations). A null array skips that
    // quantity. Only the frames' support matters: `support` lists the frames' parents and their
    // ancestors in ascending order (frame_support, below), and every pass walks only those bodies,
    // whose transforms compute_support_transforms must have populated.
    //
    // A pose's tangent is the frame's local twist, so it follows the recursion of a velocity with
    // v = dq and no dependence on q: t_i = X_i . t_parent + S_i . dq_i. Its adjoint is a reduction
    // from the frames to the root, q_bar_i += S_i^T . w_i, w_parent += X_i^T . w_i. The velocity
    // and acceleration parts reuse rnea_jvp's forward passes and rnea_vjp's reverse passes, seeded
    // at the frames rather than from the force recursion.

    // Pose of a frame in the world, composed along its support path.
    template <class Context> ARTICULUS_HD auto frame_world_pose(Context& context, int frame)
    {
        auto pose = context.frame_transform(frame).to_pose();
        for (int body = context.frame_parent(frame); body >= 0; body = context.parent(body)) {
            pose = context.xup(body).to_pose() * pose;
        }
        return pose;
    }

    template <class Context>
    ARTICULUS_HD void frame_kinematics(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, typename Context::scalar_type* pose,
        typename Context::scalar_type* velocity, typename Context::scalar_type* acceleration)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            if (velocity != nullptr || acceleration != nullptr) {
                forward_velocity_of_body(context, support[index]);
            }
            if (acceleration != nullptr) {
                forward_acceleration_of_body(
                    context, support[index], SpatialMotion<value_type> { });
            }
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            if (pose != nullptr) {
                context.store_frame_pose(pose, index, frame_world_pose(context, frame));
            }
            if (velocity != nullptr) {
                context.store_frame_motion(velocity, index,
                    context.frame_transform(frame).apply_motion(context.velocity(parent)));
            }
            if (acceleration != nullptr) {
                context.store_frame_motion(acceleration, index,
                    context.frame_transform(frame).apply_motion(context.acceleration(parent)));
            }
        }
    }

    // pose_tangent reads dq, velocity_tangent reads dq and dv, acceleration_tangent reads all of
    // dq, dv and da; a null da reads as zero. The pose tangents use tangent_force as motion
    // storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_jvp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, typename Context::scalar_type* pose_tangent,
        typename Context::scalar_type* velocity_tangent,
        typename Context::scalar_type* acceleration_tangent)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (velocity_tangent != nullptr || acceleration_tangent != nullptr) {
                forward_velocity_of_body(context, body);
                forward_velocity_jvp_of_body(context, body);
            }
            if (acceleration_tangent != nullptr) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
                forward_acceleration_jvp_of_body(context, body);
            }
            if (pose_tangent != nullptr) {
                const int parent = context.parent(body);
                SpatialMotion<value_type> twist = context.joint_motion_tangent(body);
                if (parent >= 0) {
                    const auto& above = context.tangent_force(parent);
                    twist += context.xup(body).apply_motion(
                        SpatialMotion<value_type> { above.torque, above.force });
                }
                context.tangent_force(body)
                    = SpatialForce<value_type> { twist.angular, twist.linear };
            }
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            if (pose_tangent != nullptr) {
                const auto& twist = context.tangent_force(parent);
                context.store_frame_motion(pose_tangent, index,
                    context.frame_transform(frame).apply_motion(
                        SpatialMotion<value_type> { twist.torque, twist.force }));
            }
            if (velocity_tangent != nullptr) {
                context.store_frame_motion(velocity_tangent, index,
                    context.frame_transform(frame).apply_motion(context.tangent_velocity(parent)));
            }
            if (acceleration_tangent != nullptr) {
                context.store_frame_motion(acceleration_tangent, index,
                    context.frame_transform(frame).apply_motion(
                        context.tangent_acceleration(parent)));
            }
        }
    }

    // The cotangents are (angular, linear) on each frame's local tangent. The q_bar, v_bar and
    // a_bar outputs must be zero-initialized. The pose cotangents use force_cotangent as storage.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_vjp(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, const typename Context::scalar_type* pose_bar,
        const typename Context::scalar_type* velocity_bar,
        const typename Context::scalar_type* acceleration_bar)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            context.velocity_cotangent(body) = SpatialForce<value_type> { };
            context.acceleration_cotangent(body) = SpatialForce<value_type> { };
            context.force_cotangent(body) = SpatialMotion<value_type> { };
            if (velocity_bar != nullptr || acceleration_bar != nullptr) {
                forward_velocity_of_body(context, body);
            }
            if (acceleration_bar != nullptr) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
            }
        }
        for (int index = 0; index < frame_count; ++index) {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            const auto transform = context.frame_transform(frame);
            if (pose_bar != nullptr) {
                const auto seed
                    = transform.apply_force_to_parent(context.load_frame_force(pose_bar, index));
                context.force_cotangent(parent)
                    += SpatialMotion<value_type> { seed.torque, seed.force };
            }
            if (velocity_bar != nullptr) {
                context.velocity_cotangent(parent) += transform.apply_force_to_parent(
                    context.load_frame_force(velocity_bar, index));
            }
            if (acceleration_bar != nullptr) {
                context.acceleration_cotangent(parent) += transform.apply_force_to_parent(
                    context.load_frame_force(acceleration_bar, index));
            }
        }
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            if (acceleration_bar != nullptr) {
                reverse_forward_acceleration_of_body(context, body);
            }
            if (velocity_bar != nullptr || acceleration_bar != nullptr) {
                reverse_forward_velocity_of_body(context, body);
            }
            if (pose_bar != nullptr) {
                const auto& stored = context.force_cotangent(body);
                const SpatialForce<value_type> cotangent { stored.angular, stored.linear };
                const int vjp_dimension = context.vjp_dimension(body);
                for (int column = 0; column < vjp_dimension; ++column) {
                    context.accumulate_q_bar(body, column,
                        motion_force_dot(context.joint_subspace(body, column), cotangent));
                }
                const int parent = context.parent(body);
                if (parent >= 0) {
                    const auto pushed = context.xup(body).apply_force_to_parent(cotangent);
                    context.force_cotangent(parent)
                        += SpatialMotion<value_type> { pushed.torque, pushed.force };
                }
            }
        }
    }

    // The local Jacobian of a frame or a body with its tangent and cotangent, one chain from the
    // target to the root. Column k is J_k = X_f<-b S_k, with b the joint's body and X_f<-t the
    // target's transform from its parent body t, the identity for a body. S_k is constant in b, so
    // J_k depends only on the joints strictly below b, through the twist xi of the frame relative
    // to b:
    //
    //   dJ_k = -[xi, J_k],  xi = sum over joints j strictly below b of J_j dq_j
    //
    // The adjoint of that gathers, going down the chain, each column's own contribution
    // -(J_k x* W_k), and q_bar_j is the inner product of J_j with what is gathered above it. A
    // mimic joint's column adds to its source's with the multiplier. Arrays are written through
    // add_frame_motion and load_frame_force with the coordinate as the index.

    struct JacobianFrameTarget
    {
        int frame;

        template <class View> int parent_body(const View& model) const
        {
            return model.frames[frame].parent_body;
        }

        template <class Context> ARTICULUS_HD auto transform(Context& context) const
        {
            return SpatialTransform<typename Context::value_type>(context.frame_transform(frame));
        }
    };

    struct JacobianBodyTarget
    {
        int body;

        template <class View> int parent_body(const View&) const { return body; }

        template <class Context> ARTICULUS_HD auto transform(Context&) const
        {
            return SpatialTransform<typename Context::value_type>::identity();
        }
    };

    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_columns(Context& context, const Target& target,
        const int* support, int support_count, typename Context::scalar_type* jacobian,
        typename Context::scalar_type* jacobian_tangent)
    {
        using value_type = typename Context::value_type;
        auto transform = target.transform(context);
        SpatialMotion<value_type> xi { };
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const int coordinate = context.jacobian_coordinate(body, column);
                const value_type weight = context.jacobian_weight(body);
                const auto J = transform.apply_motion(context.joint_subspace(body, column));
                if (jacobian != nullptr) {
                    context.add_frame_motion(jacobian, coordinate, J * weight);
                }
                if (jacobian_tangent != nullptr) {
                    context.add_frame_motion(
                        jacobian_tangent, coordinate, cross_motion(J, xi) * weight);
                }
            }
            if (jacobian_tangent != nullptr) {
                xi += transform.apply_motion(context.joint_motion_tangent(body));
            }
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
    }

    // The per-chain scratch: minv_world_transform(body) holds X_f<-body while going up. q_bar must
    // be zero-initialized.
    template <class Context, class Target>
    ARTICULUS_HD void target_jacobian_vjp(Context& context, const Target& target,
        const int* support, int support_count, const typename Context::scalar_type* jacobian_bar)
    {
        using value_type = typename Context::value_type;
        auto transform = target.transform(context);
        for (int index = support_count - 1; index >= 0; --index) {
            const int body = support[index];
            context.minv_world_transform(body) = transform;
            transform = decltype(transform)::compose(transform, context.xup(body));
        }
        SpatialForce<value_type> above { };
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            const auto& to_frame = context.minv_world_transform(body);
            const int dimension = context.vjp_dimension(body);
            SpatialForce<value_type> own { };
            for (int column = 0; column < dimension; ++column) {
                const auto J = to_frame.apply_motion(context.joint_subspace(body, column));
                context.accumulate_q_bar(body, column, motion_force_dot(J, above));
                const value_type weight = context.jacobian_weight(body);
                auto cotangent = context.load_frame_force(
                    jacobian_bar, context.jacobian_coordinate(body, column));
                cotangent.torque = cotangent.torque * weight;
                cotangent.force = cotangent.force * weight;
                const auto contribution = cross_force(J, cotangent);
                own.torque -= contribution.torque;
                own.force -= contribution.force;
            }
            above += own;
        }
    }

} // namespace articulus::detail::algorithm_core
