#pragma once

#include <articulus/batch/simd/batch.hpp>
#include <articulus/simd/manifold.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace articulus::simd
{
    namespace detail
    {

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
            return SO3<P>(
                packed_quaternion_matrix(packed_quaternion_exp(pack_axis<T, Width>(axis, angle))));
        }

        template <class T, int Width>
        SO3<SimdPack<T, Width>> pack_rotation_z(SimdPack<T, Width> angle)
        {
            using P = SimdPack<T, Width>;
            P sine;
            P cosine;
            math::sincos(angle, sine, cosine);
            return SO3<P>(Mat3<P> {
                cosine, -sine, P(T(0)), sine, cosine, P(T(0)), P(T(0)), P(T(0)), P(T(1)) });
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
                return { SO3<P>(packed_quaternion_matrix(packed_quaternion_normalized(
                             PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] }))),
                    PackedVec3 { } };
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const Mat3<P> basis = pack_matrix<T, Width>(joint.basis);
                const Mat3<P> canonical_rotation = pack_rotation_z<T, Width>(q[2]).matrix();
                return { SO3<P>(basis * canonical_rotation * basis.transpose()),
                    basis * PackedVec3 { q[0], q[1], P(T(0)) } };
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                return { SO3<P>(packed_quaternion_matrix(packed_quaternion_normalized(
                             PackedQuaternion<T, Width> { q[3], q[4], q[5], q[6] }))),
                    PackedVec3 { q[0], q[1], q[2] } };
            } else {
                static_assert(std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD FK joint");
            }
        }

        template <class T, int Width>
        SimdPack<T, Width> load_coordinate(
            const T* source, int coordinate, int batch_size, int base)
        {
            std::array<T, Width> values { };
            for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                values[static_cast<std::size_t>(lane)]
                    = source[static_cast<std::size_t>(coordinate) * batch_size + base + lane];
            }
            return SimdPack<T, Width>::load(values.data());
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
            if (workspace.batch_size() > 0 && model.nq() > 0 && q == nullptr) {
                throw std::invalid_argument("SIMD FK q buffer is null");
            }
        }

        template <class T, int Width>
        void compute_dynamics_kinematics(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q)
        {
            const int batch_size = workspace.batch_size();
            const int packed_batch_size = workspace.packed_batch_size();
            for (int packed_robot = 0; packed_robot < packed_batch_size; ++packed_robot) {
                const int base = packed_robot * Width;
                for (int body = 0; body < model.num_bodies(); ++body) {
                    const int qi = model.q_index()[body];
                    Pack<T, Width> joint_q[7] { };
                    if (qi >= 0) {
                        for (int coordinate = 0; coordinate < model.joint_models()[body].nq();
                            ++coordinate) {
                            joint_q[coordinate]
                                = load_coordinate<T, Width>(q, qi + coordinate, batch_size, base);
                        }
                    }
                    const auto joint_pose = std::visit(
                        [&](const auto& joint) {
                            return packed_joint_pose<T, Width>(joint, joint_q);
                        },
                        model.joint_models()[body].model);
                    const std::size_t index
                        = static_cast<std::size_t>(body) * packed_batch_size + packed_robot;
                    workspace.Xup_data()[index] = SpatialTransform<Pack<T, Width>>::compose(
                        workspace.Xtree_transform_data()[body], joint_pose);
                }
            }
        }

    } // namespace detail

    // Compute body poses for every robot in the batch. Scalar outputs use
    // body-major, robot-fastest storage: output[body * batch_size + robot].
    template <class T, int Width = native_width_v<T>>
    void forward_kinematics(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, SE3<T>* output = nullptr)
    {
        detail::validate_fk_buffers(model, workspace, q);
        const int batch_size = workspace.batch_size();
        const int packed_batch_size = workspace.packed_batch_size();
        for (int packed_robot = 0; packed_robot < packed_batch_size; ++packed_robot) {
            const int base = packed_robot * Width;
            for (int body = 0; body < model.num_bodies(); ++body) {
                const int qi = model.q_index()[body];
                Pack<T, Width> joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models()[body].nq();
                        ++coordinate) {
                        joint_q[coordinate] = detail::load_coordinate<T, Width>(
                            q, qi + coordinate, batch_size, base);
                    }
                }

                const auto joint_pose = std::visit(
                    [&](const auto& joint) {
                        return detail::packed_joint_pose<T, Width>(joint, joint_q);
                    },
                    model.joint_models()[body].model);
                const SE3<Pack<T, Width>> local = workspace.Xtree_data()[body] * joint_pose;
                const std::size_t index
                    = static_cast<std::size_t>(body) * packed_batch_size + packed_robot;
                workspace.Xup_data()[index] = SpatialTransform<Pack<T, Width>>::from_pose(local);
                const int parent = model.parent()[body];
                workspace.pose_data()[index] = parent >= 0
                    ? workspace.pose_data()[static_cast<std::size_t>(parent) * packed_batch_size
                          + packed_robot]
                        * local
                    : local;

                if (output != nullptr) {
                    for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                        output[static_cast<std::size_t>(body) * batch_size + base + lane]
                            = detail::unpack_pose(workspace.pose_data()[index], lane);
                    }
                }
            }
        }
    }

    // Update only registered frame poses from body poses already computed in
    // the same workspace. Scalar outputs use frame-major, robot-fastest
    // storage: output[frame * batch_size + robot].
    template <class T, int Width = native_width_v<T>>
    void update_frames(
        const Model<T>& model, Workspace<T, Width>& workspace, SE3<T>* output = nullptr)
    {
        detail::validate_workspace(model, workspace);
        const int batch_size = workspace.batch_size();
        const int packed_batch_size = workspace.packed_batch_size();
        for (int packed_robot = 0; packed_robot < packed_batch_size; ++packed_robot) {
            const int base = packed_robot * Width;
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                const FrameModelView<T>& descriptor = model.frames()[frame];
                const std::size_t frame_index
                    = static_cast<std::size_t>(frame) * packed_batch_size + packed_robot;
                const std::size_t body_index
                    = static_cast<std::size_t>(descriptor.parent_body) * packed_batch_size
                    + packed_robot;
                workspace.frame_pose_data()[frame_index]
                    = workspace.pose_data()[body_index] * workspace.frame_transform_data()[frame];
                if (output != nullptr) {
                    for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                        output[static_cast<std::size_t>(frame) * batch_size + base + lane]
                            = detail::unpack_pose(workspace.frame_pose_data()[frame_index], lane);
                    }
                }
            }
        }
    }

    // Compute body and frame poses using the same SIMD workspace.
    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_kinematics(model, workspace, q, body_output);
        update_frames(model, workspace, frame_output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_kinematics(const Model<T>& model, Batch<T, Width>& batch, SE3<T>* output = nullptr)
    {
        forward_kinematics(model, batch.workspace(), batch.q_data(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void update_frames(const Model<T>& model, Batch<T, Width>& batch, SE3<T>* output = nullptr)
    {
        update_frames(model, batch.workspace(), output);
    }

    template <class T, int Width = native_width_v<T>>
    void forward_frame_kinematics(const Model<T>& model, Batch<T, Width>& batch,
        SE3<T>* body_output = nullptr, SE3<T>* frame_output = nullptr)
    {
        forward_frame_kinematics(
            model, batch.workspace(), batch.q_data(), body_output, frame_output);
    }

} // namespace articulus::simd
