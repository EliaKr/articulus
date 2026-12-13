#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/batch.hpp>
#include <articulus/simd/manifold.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace articulus::simd::detail
{

    template <class T, int Width, bool HasMimic = false, bool WorkerScratch = false>
    struct KinematicsContext;

    template <class T, int Width> using SimdPack = Pack<T, Width>;

    template <class T, int Width> Mat3<SimdPack<T, Width>> pack_matrix(const Mat3<T>& matrix)
    {
        Mat3<SimdPack<T, Width>> result;
        for (int entry = 0; entry < 9; ++entry) {
            result.v[entry] = SimdPack<T, Width>(matrix.v[entry]);
        }
        return result;
    }

    template <class T, int Width> SE3<SimdPack<T, Width>> pack_pose(const SE3<T>& pose)
    {
        using P = SimdPack<T, Width>;
        return { SO3<P>(pack_matrix<T, Width>(pose.rotation.matrix())),
            { P(pose.translation.x), P(pose.translation.y), P(pose.translation.z) } };
    }

    template <class T, int Width>
    PackedVec3<T, Width> pack_axis(const Vec3<T>& axis, SimdPack<T, Width> angle)
    {
        using P = SimdPack<T, Width>;
        return { P(axis.x) * angle, P(axis.y) * angle, P(axis.z) * angle };
    }

    // Every joint's pose(q) formula lives once, as a template on the value type (model/joint.hpp),
    // shared between the scalar (P = T) and SIMD (P = Pack<T, Width>) backends; see
    // simd::sin/cos/sincos (simd/pack.hpp) for how the SO3::from_unit_axis_angle/Mat3::rotation_z
    // formulas it calls resolve to the Pack-specialized (SLEEF, when available) trig for P.
    // The two quaternion joints are the exception: their pose() is not templated (see the
    // comment on SO3Joint::pose, model/joint.hpp), so they still get their SIMD-specific,
    // per-lane-select quaternion normalization here instead.
    template <class T, int Width, class Joint>
    SE3<SimdPack<T, Width>> packed_joint_pose(const Joint& joint, const SimdPack<T, Width>* q)
    {
        using P = SimdPack<T, Width>;
        if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
            (void)joint;
            return { SO3<P>(packed_quaternion_matrix(
                         PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] })),
                Vec3<P> { } };
        } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
            (void)joint;
            return { SO3<P>(packed_quaternion_matrix(
                         PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] })),
                Vec3<P> { q[4], q[5], q[6] } };
        } else {
            return joint.pose(q);
        }
    }

    // Xtree composed with the joint's pose (the body's Xup). Rotations about an
    // exact coordinate axis skip the general axis-angle rotation and most of the
    // 3x3 product; see AxisKind. All lanes share the model, so the choice of path
    // is uniform across lanes.
    template <class T, int Width, class Joint>
    SpatialTransform<SimdPack<T, Width>> packed_joint_xup(const Joint& joint,
        const SpatialTransform<SimdPack<T, Width>>& Xtree, const SimdPack<T, Width>* q)
    {
        using P = SimdPack<T, Width>;
        if constexpr (std::is_same_v<Joint, RevoluteJoint<T>>
            || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
            if (joint.axis_kind != AxisKind::Generic) {
                P sine;
                P cosine;
                math::sincos(q[0], sine, cosine);
                switch (joint.axis_kind) {
                case AxisKind::X:
                    return SpatialTransform<P>::template compose_axis_rotation<AxisKind::X>(
                        Xtree, P(joint.axis.x) * sine, cosine);
                case AxisKind::Y:
                    return SpatialTransform<P>::template compose_axis_rotation<AxisKind::Y>(
                        Xtree, P(joint.axis.y) * sine, cosine);
                default:
                    return SpatialTransform<P>::template compose_axis_rotation<AxisKind::Z>(
                        Xtree, P(joint.axis.z) * sine, cosine);
                }
            }
        }
        return SpatialTransform<P>::compose_joint(Xtree, packed_joint_pose<T, Width>(joint, q));
    }

    // The packed Xup of `body` on `xtree`, at its own coordinates or (for a mimic body) the implied
    // one. The common URDF joints skip the out-of-line std::visit call.
    template <bool HasMimic, class T, int Width>
    ARTICULUS_FORCEINLINE SpatialTransform<SimdPack<T, Width>> packed_joint_transform(
        const Model<T>& model, const T* q, const SpatialTransform<SimdPack<T, Width>>& xtree,
        int body)
    {
        const int qi = model.q_index()[body];
        SimdPack<T, Width> joint_q[7] { };
        bool mimic_body = false;
        if constexpr (HasMimic) {
            const int source = model.mimic_source()[body];
            if (source >= 0) {
                mimic_body = true;
                joint_q[0] = SimdPack<T, Width>(model.mimic_multiplier()[body])
                        * load_pack_coordinate<T, Width>(q, model.q_index()[source])
                    + SimdPack<T, Width>(model.mimic_offset()[body]);
            }
        }
        if (qi >= 0 && !mimic_body) {
            for (int coordinate = 0; coordinate < model.joint_models()[body].nq(); ++coordinate) {
                joint_q[coordinate] = load_pack_coordinate<T, Width>(q, qi + coordinate);
            }
        }

        const auto& joint_model = model.joint_models()[body];
        if (std::holds_alternative<RevoluteJoint<T>>(joint_model.model)) {
            return packed_joint_xup<T, Width>(
                std::get<RevoluteJoint<T>>(joint_model.model), xtree, joint_q);
        }
        if (std::holds_alternative<ContinuousRotationJoint<T>>(joint_model.model)) {
            return packed_joint_xup<T, Width>(
                std::get<ContinuousRotationJoint<T>>(joint_model.model), xtree, joint_q);
        }
        if (std::holds_alternative<PrismaticJoint<T>>(joint_model.model)) {
            return packed_joint_xup<T, Width>(
                std::get<PrismaticJoint<T>>(joint_model.model), xtree, joint_q);
        }
        return std::visit(
            [&](const auto& joint) { return packed_joint_xup<T, Width>(joint, xtree, joint_q); },
            joint_model.model);
    }

    template <class T, int Width>
    SE3<T> unpack_pose(const SE3<SimdPack<T, Width>>& packed, int lane)
    {
        Mat3<T> rotation;
        const Mat3<SimdPack<T, Width>>& packed_rotation = packed.rotation.matrix();
        for (int entry = 0; entry < 9; ++entry) {
            rotation.v[entry] = packed_rotation.v[entry].lane(lane);
        }
        return { SO3<T>(rotation),
            { packed.translation.x.lane(lane), packed.translation.y.lane(lane),
                packed.translation.z.lane(lane) } };
    }

    template <bool HasMimic, class T, int Width>
    void compute_kinematics_path_impl(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, int body)
    {
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                workspace.batch_size(), workspace.pack_block_end(worker) };
            KinematicsContext<T, Width, HasMimic> context { model, workspace,
                block.input(q, model.nq()), packed_robot };
            block.attach(context);
            articulus::detail::algorithm_core::forward_kinematics_path(context, body);
        });
    }

    template <class T, int Width>
    void compute_kinematics_path(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, int body)
    {
        if (model.num_mimic_joints() > 0) {
            compute_kinematics_path_impl<true>(model, workspace, q, body);
        } else {
            compute_kinematics_path_impl<false>(model, workspace, q, body);
        }
    }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
    template <class T, int Width>
    void validate_workspace(const Model<T>& model, const Workspace<T, Width>& workspace)
    {
        if (&model != &workspace.model()) {
            throw std::invalid_argument("SIMD workspace belongs to a different model");
        }
    }

    template <class T, int Width>
    void validate_fk_buffers(
        const Model<T>& model, const Workspace<T, Width>& workspace, const T* q)
    {
        validate_workspace(model, workspace);
        articulus::detail::require_buffer(
            q, static_cast<std::size_t>(model.nq()) * workspace.batch_size(), "q input");
    }
#endif

} // namespace articulus::simd::detail
