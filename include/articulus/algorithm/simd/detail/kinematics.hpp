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

    template <class T, int Width, bool HasMimic = false> struct KinematicsContext;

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

    template <class T, int Width>
    SO3<SimdPack<T, Width>> pack_axis_angle(const Vec3<T>& axis, SimdPack<T, Width> angle)
    {
        using P = SimdPack<T, Width>;
        const P x(axis.x);
        const P y(axis.y);
        const P z(axis.z);
        P sine;
        P cosine;
        math::sincos(angle, sine, cosine);
        const P one_minus_cosine = P(T(1)) - cosine;
        return SO3<P>(Mat3<P> {
            cosine + x * x * one_minus_cosine,
            x * y * one_minus_cosine - z * sine,
            x * z * one_minus_cosine + y * sine,
            y * x * one_minus_cosine + z * sine,
            cosine + y * y * one_minus_cosine,
            y * z * one_minus_cosine - x * sine,
            z * x * one_minus_cosine - y * sine,
            z * y * one_minus_cosine + x * sine,
            cosine + z * z * one_minus_cosine,
        });
    }

    template <class T, int Width> SO3<SimdPack<T, Width>> pack_rotation_z(SimdPack<T, Width> angle)
    {
        using P = SimdPack<T, Width>;
        P sine;
        P cosine;
        math::sincos(angle, sine, cosine);
        return SO3<P>(
            Mat3<P> { cosine, -sine, P(T(0)), sine, cosine, P(T(0)), P(T(0)), P(T(0)), P(T(1)) });
    }

    template <class T, int Width, class Joint>
    SE3<SimdPack<T, Width>> packed_joint_pose(const Joint& joint, const SimdPack<T, Width>* q)
    {
        using P = SimdPack<T, Width>;
        using PackedVec3 = Vec3<P>;

        if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
            (void)joint;
            (void)q;
            return SE3<P>::identity();
        } else if constexpr (std::is_same_v<Joint, RevoluteJoint<T>>
            || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
            return { pack_axis_angle<T, Width>(joint.axis, q[0]), PackedVec3 { } };
        } else if constexpr (std::is_same_v<Joint, PrismaticJoint<T>>) {
            return { SO3<P>::identity(),
                PackedVec3 {
                    P(joint.axis.x) * q[0], P(joint.axis.y) * q[0], P(joint.axis.z) * q[0] } };
        } else if constexpr (std::is_same_v<Joint, Translation3Joint<T>>) {
            return { SO3<P>::identity(), PackedVec3 { q[0], q[1], q[2] } };
        } else if constexpr (std::is_same_v<Joint, ScrewJoint<T>>) {
            return { pack_axis_angle<T, Width>(joint.axis, q[0]),
                PackedVec3 { P(joint.axis.x) * (P(joint.pitch) * q[0]),
                    P(joint.axis.y) * (P(joint.pitch) * q[0]),
                    P(joint.axis.z) * (P(joint.pitch) * q[0]) } };
        } else if constexpr (std::is_same_v<Joint, CylindricalJoint<T>>) {
            return { pack_axis_angle<T, Width>(joint.axis, q[0]),
                PackedVec3 {
                    P(joint.axis.x) * q[1], P(joint.axis.y) * q[1], P(joint.axis.z) * q[1] } };
        } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>) {
            return { pack_rotation_z<T, Width>(q[0]), PackedVec3 { } };
        } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
            return { SO3<P>(packed_quaternion_matrix(
                         PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] })),
                PackedVec3 { } };
        } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
            const Mat3<P> basis = pack_matrix<T, Width>(joint.basis);
            const Mat3<P> canonical_rotation = pack_rotation_z<T, Width>(q[0]).matrix();
            return { SO3<P>(basis * canonical_rotation * basis.transpose()),
                basis * PackedVec3 { q[1], q[2], P(T(0)) } };
        } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
            return { SO3<P>(packed_quaternion_matrix(
                         PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] })),
                PackedVec3 { q[4], q[5], q[6] } };
        } else {
            static_assert(std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD FK joint");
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
        return SpatialTransform<P>::compose(Xtree, packed_joint_pose<T, Width>(joint, q));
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
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            KinematicsContext<T, Width, HasMimic> context { model, workspace, q, packed_robot };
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
