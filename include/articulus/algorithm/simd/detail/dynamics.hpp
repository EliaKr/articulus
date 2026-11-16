#pragma once

#include <articulus/algorithm/detail/core/frame_support.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>
#include <articulus/algorithm/simd/detail/kinematics_context.hpp>
#include <articulus/algorithm/simd/detail/output_tile.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace articulus::simd::detail
{

    // One job per pack: its transforms, then job(packed_robot, worker), which runs a
    // DynamicsPassContext with slot = worker. Doing both in one job, on one block of scratch per
    // worker, keeps everything between them in cache and wakes the thread pool once per call.
    template <bool HasMimic, class T, int Width, class Job>
    void for_each_dynamics_pack(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, Job&& job)
    {
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            KinematicsContext<T, Width, HasMimic, true> context { model, workspace, q, packed_robot,
                worker };
            articulus::detail::algorithm_core::compute_transforms(context);
            job(packed_robot, worker);
        });
    }

    // for_each_dynamics_pack with the large outputs written through a tile (OutputTile): the job
    // writes tile.output(i), with the tile attached to its context.
    template <bool HasMimic, class T, int Width, std::size_t N, class Job>
    void for_each_dynamics_tile(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const std::array<TileOutput<T>, N>& outputs, Job&& job)
    {
        for_each_output_tile(
            workspace, outputs, [&](int packed_robot, int worker, const OutputTile<T, N>& tile) {
                KinematicsContext<T, Width, HasMimic, true> context { model, workspace, q,
                    packed_robot, worker };
                articulus::detail::algorithm_core::compute_transforms(context);
                job(packed_robot, worker, tile);
            });
    }

    // for_each_dynamics_pack on a PackBlock of the worker: the job reads and writes the pack
    // through it, whichever layout the caller's arrays have.
    template <bool HasMimic, ArrayLayout Layout, class T, int Width, class Job>
    void for_each_block_pack(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, Job&& job)
    {
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            PackBlock<T, Width, Layout> block { workspace.pack_block(worker), packed_robot * Width,
                workspace.batch_size() };
            KinematicsContext<T, Width, HasMimic, true> context { model, workspace,
                block.input(q, model.nq()), packed_robot, worker };
            block.attach(context);
            articulus::detail::algorithm_core::compute_transforms(context);
            job(packed_robot, worker, block);
        });
    }

    // for_each_block_pack with the large outputs written through a tile (OutputTile), as
    // for_each_dynamics_tile; robot-major outputs are not tiled (pass them as null and write the
    // caller's array).
    template <bool HasMimic, ArrayLayout Layout, class T, int Width, std::size_t N, class Job>
    void for_each_block_tile(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const std::array<TileOutput<T>, N>& outputs, Job&& job)
    {
        for_each_output_tile(
            workspace, outputs, [&](int packed_robot, int worker, const OutputTile<T, N>& tile) {
                PackBlock<T, Width, Layout> block { workspace.pack_block(worker),
                    packed_robot * Width, workspace.batch_size() };
                KinematicsContext<T, Width, HasMimic, true> context { model, workspace,
                    block.input(q, model.nq()), packed_robot, worker };
                block.attach(context);
                articulus::detail::algorithm_core::compute_transforms(context);
                job(packed_robot, worker, block, tile);
            });
    }

    // for_each_block_pack with the transforms of `support` only (algorithm_core::frame_support).
    template <bool HasMimic, ArrayLayout Layout, class T, int Width, class Job>
    void for_each_support_pack(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const int* support, int support_count, Job&& job)
    {
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            PackBlock<T, Width, Layout> block { workspace.pack_block(worker), packed_robot * Width,
                workspace.batch_size() };
            KinematicsContext<T, Width, HasMimic, true> context { model, workspace,
                block.input(q, model.nq()), packed_robot, worker };
            block.attach(context);
            articulus::detail::algorithm_core::compute_support_transforms(
                context, support, support_count);
            job(packed_robot, worker, block);
        });
    }

    template <class T, int Width, class Joint>
    SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const Joint& joint, const Pack<T, Width>* velocity)
    {
        using P = Pack<T, Width>;
        using V = Vec3<P>;
        if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
            (void)joint;
            (void)velocity;
            return { };
        } else if constexpr (std::is_same_v<Joint, RevoluteJoint<T>>
            || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                V { } };
        } else if constexpr (std::is_same_v<Joint, PrismaticJoint<T>>) {
            return { V { },
                { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                    P(joint.axis.z) * velocity[0] } };
        } else if constexpr (std::is_same_v<Joint, Translation3Joint<T>>) {
            return { V { }, { velocity[0], velocity[1], velocity[2] } };
        } else if constexpr (std::is_same_v<Joint, ScrewJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                { P(joint.axis.x) * (P(joint.pitch) * velocity[0]),
                    P(joint.axis.y) * (P(joint.pitch) * velocity[0]),
                    P(joint.axis.z) * (P(joint.pitch) * velocity[0]) } };
        } else if constexpr (std::is_same_v<Joint, CylindricalJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                { P(joint.axis.x) * velocity[1], P(joint.axis.y) * velocity[1],
                    P(joint.axis.z) * velocity[1] } };
        } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>) {
            return { { P(T(0)), P(T(0)), velocity[0] }, V { } };
        } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
            return { { velocity[0], velocity[1], velocity[2] }, V { } };
        } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
            const Mat3<P> basis = pack_matrix<T, Width>(joint.basis);
            return { basis * V { P(T(0)), P(T(0)), velocity[0] },
                basis * V { velocity[1], velocity[2], P(T(0)) } };
        } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
            return { { velocity[0], velocity[1], velocity[2] },
                { velocity[3], velocity[4], velocity[5] } };
        } else {
            static_assert(std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD joint motion");
        }
    }

    template <class T, int Width>
    SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const JointModelView<T>& joint, const Pack<T, Width>* velocity)
    {
        return std::visit(
            [&](const auto& value) { return packed_joint_motion<T, Width>(value, velocity); },
            joint.model);
    }

    template <class T, int Width>
    ARTICULUS_FORCEINLINE SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const SpatialMotion<Pack<T, Width>>* subspaces, const Pack<T, Width>* velocity,
        int dimension);

    template <class T, int Width>
    SpatialForce<Pack<T, Width>> load_external_force(
        const T* source, int body, int batch_size, int base);

    template <class T, int Width>
    SpatialMotion<Pack<T, Width>> packed_joint_subspace(const JointModelView<T>& joint, int column)
    {
        Pack<T, Width> velocity[6] { };
        if (column >= 0 && column < 6) {
            velocity[column] = Pack<T, Width>(T(1));
        }
        return packed_joint_motion<T, Width>(joint, velocity);
    }

    template <class T, int Width>
    ARTICULUS_FORCEINLINE SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const SpatialMotion<Pack<T, Width>>* subspaces, const Pack<T, Width>* velocity,
        int dimension)
    {
        SpatialMotion<Pack<T, Width>> result;
        for (int column = 0; column < dimension; ++column) {
            result += subspaces[column] * velocity[column];
        }
        return result;
    }

    template <class T, int Width>
    SpatialForce<Pack<T, Width>> load_external_force(
        const T* source, int body, int batch_size, int base)
    {
        const int first_component = body * 6;
        return { { load_coordinate<T, Width>(source, first_component, batch_size, base),
                     load_coordinate<T, Width>(source, first_component + 1, batch_size, base),
                     load_coordinate<T, Width>(source, first_component + 2, batch_size, base) },
            { load_coordinate<T, Width>(source, first_component + 3, batch_size, base),
                load_coordinate<T, Width>(source, first_component + 4, batch_size, base),
                load_coordinate<T, Width>(source, first_component + 5, batch_size, base) } };
    }

    template <class T, int Width> Pack<T, Width> packed_abs(Pack<T, Width> value)
    {
        return select(value < Pack<T, Width>(T(0)), -value, value);
    }

    template <class T, int Width> bool any_mask(const Mask<T, Width>& mask)
    {
        for (int lane = 0; lane < Width; ++lane) {
            if (mask[lane]) {
                return true;
            }
        }
        return false;
    }

    // Factor a small SPD joint-space matrix lane-wise. Each SIMD lane is an
    // independent robot, so a lane whose pivot is not clearly positive is only
    // recorded in `failed`; the factorization carries on (the bad lane simply
    // fills with NaN/inf) so the healthy lanes finish. A pivot must exceed both
    // the model's per-body subtree tolerance and 128 eps times the largest
    // entry of its own block.
    template <class T, int Width>
    void factor_joint_matrix(const Pack<T, Width>& subtree, const Pack<T, Width>* matrix,
        int dimension, Pack<T, Width>* factor, Mask<T, Width>& failed)
    {
        using P = Pack<T, Width>;
        P scale(T(0));
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                scale = select(packed_abs(matrix[row * 6 + column]) > scale,
                    packed_abs(matrix[row * 6 + column]), scale);
            }
        }

        const P relative = P(math::constants<T>::epsilon * T(128)) * scale;
        const P tolerance = select(relative > subtree, relative, subtree);
        articulus::detail::cholesky_factor(
            matrix, dimension, factor, [](P value) { return math::sqrt(value); },
            [tolerance, &failed](P value) {
                if (any_not_greater(value, tolerance)) {
                    failed = failed || !(value > tolerance);
                }
                return true;
            });
    }

} // namespace articulus::simd::detail
