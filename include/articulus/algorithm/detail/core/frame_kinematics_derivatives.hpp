#pragma once

#include <articulus/algorithm/detail/core/frame_kinematics.hpp>

namespace articulus::detail::algorithm_core
{

    // Forward pass on `support` for frame_kinematics_derivatives: computes body velocities and
    // (when `need_accel` is true) gravity-free body accelerations once for all frames.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_derivatives_forward(
        Context& context, const int* support, int support_count, bool need_vel, bool need_accel)
    {
        using value_type = typename Context::value_type;
        for (int index = 0; index < support_count; ++index) {
            const int body = support[index];
            if (need_vel) {
                forward_velocity_of_body(context, body);
            }
            if (need_accel) {
                forward_acceleration_of_body(context, body, SpatialMotion<value_type> { });
            }
        }
    }

    // Store optional primal frame velocities and gravity-free accelerations (`frame_blocks =
    // frame_count` on batched contexts).
    template <class Context>
    ARTICULUS_HD void frame_kinematics_derivatives_primals(Context& context, const int* frames,
        int frame_count, typename Context::scalar_type* velocity,
        typename Context::scalar_type* acceleration,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (velocity == nullptr && acceleration == nullptr) {
            return;
        }
        using value_type = typename Context::value_type;
        const bool expressed = reference != ReferenceFrame::Local;
        for (int f = 0; f < frame_count; ++f) {
            const int frame = frames[f];
            const int b = context.frame_parent(frame);
            const auto frame_xf = context.frame_transform(frame);
            SE3<value_type> world { };
            if (expressed) {
                world = frame_world_pose(context, frame);
            }
            if (velocity != nullptr) {
                const auto v_local = frame_xf.apply_motion(context.velocity(b));
                context.store_frame_motion(
                    velocity, f, expressed ? express_motion(v_local, world, reference) : v_local);
            }
            if (acceleration != nullptr) {
                const auto a_local = frame_xf.apply_motion(context.acceleration(b));
                context.store_frame_motion(acceleration, f,
                    expressed ? express_motion(a_local, world, reference) : a_local);
            }
        }
    }

    // Closed-form single-walk dense derivatives of frame spatial velocity and (optionally)
    // gravity-free spatial acceleration for `frame_count` frames, expressed in `reference`.
    //
    // Output matrices (`dv_dq`, `dv_dv`, `da_dq`, `da_dv`, `da_da`) must be zeroed on entry and
    // use the same column-major `(frame_count * nv, 6)` layout as `frames_jacobian_columns`
    // (`frame_blocks = frame_count * nv` on batched contexts). Any output pointer may be nullptr.
    template <class Context>
    ARTICULUS_HD void frame_kinematics_derivatives_columns(Context& context, const int* frames,
        int frame_count, int nv, typename Context::scalar_type* dv_dq,
        typename Context::scalar_type* dv_dv, typename Context::scalar_type* da_dq,
        typename Context::scalar_type* da_dv, typename Context::scalar_type* da_da,
        ReferenceFrame reference = ReferenceFrame::Local)
    {
        if (dv_dq == nullptr && dv_dv == nullptr && da_dq == nullptr && da_dv == nullptr
            && da_da == nullptr) {
            return;
        }
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;

        const bool need_accel = (da_dq != nullptr) || (da_dv != nullptr) || (da_da != nullptr);
        const bool expressed = reference != ReferenceFrame::Local;

        for (int f = 0; f < frame_count; ++f) {
            const int frame = frames[f];
            const int b = context.frame_parent(frame);
            const auto frame_xf = context.frame_transform(frame);
            const motion Vb = context.velocity(b);
            const motion v_local = frame_xf.apply_motion(Vb);
            const motion a_local
                = need_accel ? frame_xf.apply_motion(context.acceleration(b)) : motion { };
            SE3<value_type> world { };
            if (expressed) {
                world = frame_world_pose(context, frame);
            }

            const int column_offset = f * nv;
            SpatialTransform<value_type> X = SpatialTransform<value_type>::identity();
            for (int j = b; j >= 0; j = context.parent(j)) {
                const int parent = context.parent(j);
                const auto Xp = SpatialTransform<value_type>::compose(X, context.xup(j));
                const motion V_lambda
                    = parent >= 0 ? Xp.apply_motion(context.velocity(parent)) : motion { };
                const motion A_lambda = (need_accel && parent >= 0)
                    ? Xp.apply_motion(context.acceleration(parent))
                    : motion { };
                const motion V_k = X.apply_motion(context.velocity(j));
                const int dimension = context.vjp_dimension(j);
                const value_type weight = context.jacobian_weight(j);
                for (int column = 0; column < dimension; ++column) {
                    const int coordinate = column_offset + context.jacobian_coordinate(j, column);
                    const motion S = X.apply_motion(context.joint_subspace(j, column));
                    const motion S_f = frame_xf.apply_motion(S);
                    const motion VxS = cross_motion(V_lambda, S);

                    if (dv_dq != nullptr) {
                        const motion dVq_local = frame_xf.apply_motion(VxS);
                        const motion out = expressed
                            ? express_motion_tangent(v_local, dVq_local, S_f, world, reference)
                            : dVq_local;
                        context.add_frame_motion(dv_dq, coordinate, out * weight);
                    }
                    if (dv_dv != nullptr || da_da != nullptr) {
                        const motion out = expressed ? express_motion(S_f, world, reference) : S_f;
                        const motion weighted = out * weight;
                        if (dv_dv != nullptr) {
                            context.add_frame_motion(dv_dv, coordinate, weighted);
                        }
                        if (da_da != nullptr) {
                            context.add_frame_motion(da_da, coordinate, weighted);
                        }
                    }
                    if (da_dq != nullptr) {
                        const motion dAq_body
                            = cross_motion(A_lambda, S) + cross_motion(VxS, Vb - V_lambda);
                        const motion dAq_local = frame_xf.apply_motion(dAq_body);
                        const motion out = expressed
                            ? express_motion_tangent(a_local, dAq_local, S_f, world, reference)
                            : dAq_local;
                        context.add_frame_motion(da_dq, coordinate, out * weight);
                    }
                    if (da_dv != nullptr) {
                        const motion dAv_body = VxS + cross_motion(S, Vb - V_k);
                        const motion dAv_local = frame_xf.apply_motion(dAv_body);
                        const motion out
                            = expressed ? express_motion(dAv_local, world, reference) : dAv_local;
                        context.add_frame_motion(da_dv, coordinate, out * weight);
                    }
                }
                X = Xp;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
