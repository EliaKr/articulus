#pragma once

#include <articulus/algorithm/detail/core/frame_support.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/spatial/reference.hpp>

namespace articulus::detail::algorithm_core
{

    // The poses, velocities and accelerations of some frames, the motions in the local frame (or in
    // `reference`, see express_motion) and without gravity (like forward_accelerations); the
    // tangents and cotangents of the local ones are in
    // core/frame_kinematics_jvp.hpp and core/frame_kinematics_vjp.hpp. A null array skips that
    // quantity. Only the frames' support matters: `support` lists the frames' parents and their
    // ancestors in ascending order (frame_support), and every pass walks only those bodies, whose
    // transforms compute_support_transforms must have populated.

    // Pose of a frame in the world, composed along its support path.
    template <class Context> ARTICULUS_HD auto frame_world_pose(Context& context, int frame)
    {
        auto pose = context.frame_transform(frame).to_pose();
        for (int body = context.frame_parent(frame); body >= 0; body = context.parent(body)) {
            pose = context.xup(body).to_pose() * pose;
        }
        return pose;
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void frame_kinematics(Context& context, const int* frames, int frame_count,
        const int* support, int support_count, typename Context::scalar_type* pose,
        typename Context::scalar_type* velocity, typename Context::scalar_type* acceleration,
        ReferenceFrame reference = ReferenceFrame::Local, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        if constexpr (Exec::is_serial) {
            for (int index = 0; index < support_count; ++index) {
                if (velocity != nullptr || acceleration != nullptr) {
                    forward_velocity_of_body(context, support[index]);
                }
                if (acceleration != nullptr) {
                    forward_acceleration_of_body(
                        context, support[index], SpatialMotion<value_type> { });
                }
            }
        } else {
            if (velocity != nullptr || acceleration != nullptr) {
                exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    forward_velocity_of_body(context, body);
                    if (acceleration != nullptr) {
                        forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
                    }
                });
            }
        }
        exec.par_for(frame_count, [&](int index) ARTICULUS_HOST_LAMBDA_INLINE {
            const int frame = frames[index];
            const int parent = context.frame_parent(frame);
            const bool local = reference == ReferenceFrame::Local;
            if (pose == nullptr && local) {
                if (velocity != nullptr) {
                    context.store_frame_motion(velocity, index,
                        context.frame_transform(frame).apply_motion(context.velocity(parent)));
                }
                if (acceleration != nullptr) {
                    context.store_frame_motion(acceleration, index,
                        context.frame_transform(frame).apply_motion(context.acceleration(parent)));
                }
                return;
            }
            const auto world = frame_world_pose(context, frame);
            if (pose != nullptr) {
                context.store_frame_pose(pose, index, world);
            }
            if (velocity != nullptr) {
                context.store_frame_motion(velocity, index,
                    express_motion(
                        context.frame_transform(frame).apply_motion(context.velocity(parent)),
                        world, reference));
            }
            if (acceleration != nullptr) {
                context.store_frame_motion(acceleration, index,
                    express_motion(
                        context.frame_transform(frame).apply_motion(context.acceleration(parent)),
                        world, reference));
            }
        });
        exec.sync();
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

} // namespace articulus::detail::algorithm_core
