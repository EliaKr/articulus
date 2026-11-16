#pragma once

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/simd/detail/output_tile.hpp>
#include <articulus/algorithm/simd/detail/packed_io.hpp>
#include <articulus/batch/simd/batch.hpp>
#include <articulus/simd/manifold.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace articulus::simd
{
    namespace detail
    {

        template <class T, class Joint>
        inline constexpr bool is_euclidean_joint_v
            = std::is_same_v<Joint, RevoluteJoint<T>> || std::is_same_v<Joint, PrismaticJoint<T>>
            || std::is_same_v<Joint, Translation3Joint<T>> || std::is_same_v<Joint, ScrewJoint<T>>
            || std::is_same_v<Joint, CylindricalJoint<T>>;

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        template <class T, int Width>
        void validate_buffers(const Workspace<T, Width>& workspace, const T* q, const T* v,
            T* q_output, bool requires_velocity)
        {
            const std::size_t batch_size = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.model().nq()) * batch_size, "q input");
            articulus::detail::require_buffer(q_output,
                static_cast<std::size_t>(workspace.model().nq()) * batch_size, "q output");
            if (requires_velocity) {
                articulus::detail::require_buffer(
                    v, static_cast<std::size_t>(workspace.model().nv()) * batch_size, "v input");
            }
        }

        template <class T, int Width>
        void validate_input_buffers(const Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, T* output, std::size_t output_count)
        {
            const std::size_t batch_size = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t q_count
                = static_cast<std::size_t>(workspace.model().nq()) * batch_size;
            articulus::detail::require_buffer(q_from, q_count, "q_from input");
            articulus::detail::require_buffer(q_to, q_count, "q_to input");
            articulus::detail::require_buffer(output, output_count, "configuration output");
        }

        // `pointer` holds `dimension` values per robot of the workspace's batch.
        template <class T, int Width>
        void require_robot_arrays(
            const Workspace<T, Width>& workspace, const T* pointer, int dimension, const char* name)
        {
            articulus::detail::require_buffer(pointer,
                static_cast<std::size_t>(dimension)
                    * static_cast<std::size_t>(workspace.batch_size()),
                name);
        }

        template <class T, int Width>
        void validate_model_workspace(const Model<T>& model, const Workspace<T, Width>& workspace)
        {
            if (&model != &workspace.model()) {
                throw std::invalid_argument("SIMD workspace belongs to a different model");
            }
        }
#endif

        // Joint coordinates are loaded and stored through the partial-pack-safe
        // helpers, so a trailing partial pack runs through the same packed
        // kernels without any scalar fallback or allocation.
        template <class T, int Width>
        void load_joint(const T* source, int coordinate, int batch_size, int base,
            Pack<T, Width>* destination, int count)
        {
            for (int i = 0; i < count; ++i) {
                destination[i]
                    = load_coordinate<T, Width>(source, coordinate + i, batch_size, base);
            }
        }

        template <class T, int Width>
        void store_joint(T* destination, int coordinate, int batch_size, int base,
            const Pack<T, Width>* source, int count)
        {
            for (int i = 0; i < count; ++i) {
                store_coordinate<T, Width>(
                    source[i], destination, coordinate + i, batch_size, base);
            }
        }

        template <class T, int Width, class Joint>
        void integrate_joint(const Joint& joint, const Pack<T, Width>* q, const Pack<T, Width>* v,
            Pack<T, Width> dt, Pack<T, Width>* q_next)
        {
            using P = Pack<T, Width>;
            if constexpr (is_euclidean_joint_v<T, Joint>) {
                for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                    q_next[coordinate] = q[coordinate] + v[coordinate] * dt;
                }
            } else if constexpr (std::is_same_v<Joint, ContinuousRotationJoint<T>>
                || std::is_same_v<Joint, SO2Joint<T>>) {
                q_next[0] = packed_so2_log(q[0] + v[0] * dt);
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const PackedQuaternion<T, Width> current = packed_quaternion_normalized(
                    PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] });
                const PackedQuaternion<T, Width> increment = packed_quaternion_exp(
                    PackedVec3<T, Width> { v[0] * dt, v[1] * dt, v[2] * dt });
                const PackedQuaternion<T, Width> next = current * increment;
                q_next[0] = next.w;
                q_next[1] = next.x;
                q_next[2] = next.y;
                q_next[3] = next.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const P angle_increment = v[0] * dt;
                const PackedVec2<T, Width> local_translation = packed_se2_exp_translation(
                    angle_increment, PackedVec2<T, Width> { v[1] * dt, v[2] * dt });
                P sine;
                P cosine;
                math::sincos(q[0], sine, cosine);
                q_next[0] = packed_so2_log(q[0] + angle_increment);
                q_next[1] = q[1] + cosine * local_translation.x - sine * local_translation.y;
                q_next[2] = q[2] + sine * local_translation.x + cosine * local_translation.y;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const PackedQuaternion<T, Width> current = packed_quaternion_normalized(
                    PackedQuaternion<T, Width> { q[0], q[1], q[2], q[3] });
                const PackedVec3<T, Width> angular { v[0] * dt, v[1] * dt, v[2] * dt };
                const PackedVec3<T, Width> local_translation { v[3] * dt, v[4] * dt, v[5] * dt };
                const PackedVec3<T, Width> translated
                    = packed_so3_left_jacobian_apply(angular, local_translation);
                const Mat3<P> rotation = packed_quaternion_matrix(current);
                const PackedVec3<T, Width> world_translation = rotation * translated;
                const PackedQuaternion<T, Width> next = current * packed_quaternion_exp(angular);
                q_next[0] = next.w;
                q_next[1] = next.x;
                q_next[2] = next.y;
                q_next[3] = next.z;
                q_next[4] = q[4] + world_translation.x;
                q_next[5] = q[5] + world_translation.y;
                q_next[6] = q[6] + world_translation.z;
            } else {
                static_assert(
                    std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD joint configuration");
                (void)joint;
                (void)q;
                (void)v;
                (void)dt;
                (void)q_next;
            }
        }

        template <class T, int Width, class Joint>
        void difference_joint(const Joint& joint, const Pack<T, Width>* q_from,
            const Pack<T, Width>* q_to, Pack<T, Width>* tangent)
        {
            using P = Pack<T, Width>;
            if constexpr (is_euclidean_joint_v<T, Joint>) {
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    tangent[coordinate] = q_to[coordinate] - q_from[coordinate];
                }
            } else if constexpr (std::is_same_v<Joint, ContinuousRotationJoint<T>>
                || std::is_same_v<Joint, SO2Joint<T>>) {
                tangent[0] = packed_so2_log(q_to[0] - q_from[0]);
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const PackedQuaternion<T, Width> from { q_from[0], q_from[1], q_from[2],
                    q_from[3] };
                const PackedQuaternion<T, Width> to { q_to[0], q_to[1], q_to[2], q_to[3] };
                const PackedVec3<T, Width> value
                    = packed_quaternion_log_vector(from.conjugate() * to);
                tangent[0] = value.x;
                tangent[1] = value.y;
                tangent[2] = value.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                const P angle = packed_so2_log(q_to[0] - q_from[0]);
                P sine;
                P cosine;
                math::sincos(q_from[0], sine, cosine);
                const P delta_x = q_to[1] - q_from[1];
                const P delta_y = q_to[2] - q_from[2];
                const PackedVec2<T, Width> relative_translation { cosine * delta_x + sine * delta_y,
                    -sine * delta_x + cosine * delta_y };
                const Twist3<P> value = packed_se2_log(angle, relative_translation);
                tangent[0] = value.angular;
                tangent[1] = value.linear.x;
                tangent[2] = value.linear.y;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const PackedQuaternion<T, Width> from { q_from[0], q_from[1], q_from[2],
                    q_from[3] };
                const PackedQuaternion<T, Width> to { q_to[0], q_to[1], q_to[2], q_to[3] };
                const PackedQuaternion<T, Width> from_normalized
                    = packed_quaternion_normalized(from);
                const Mat3<P> from_rotation = packed_quaternion_matrix(from_normalized);
                const PackedVec3<T, Width> delta_translation { q_to[4] - q_from[4],
                    q_to[5] - q_from[5], q_to[6] - q_from[6] };
                const PackedVec3<T, Width> relative_translation
                    = from_rotation.transpose() * delta_translation;
                const Twist6<P> value
                    = packed_se3_log(packed_quaternion_matrix(from_normalized.conjugate() * to),
                        relative_translation);
                tangent[0] = value.angular.x;
                tangent[1] = value.angular.y;
                tangent[2] = value.angular.z;
                tangent[3] = value.linear.x;
                tangent[4] = value.linear.y;
                tangent[5] = value.linear.z;
            } else {
                static_assert(
                    std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD joint difference");
                (void)joint;
                (void)q_from;
                (void)q_to;
                (void)tangent;
            }
        }

        // One robot's row of a (robots, dimension) array for the strided per-robot kernels of
        // algorithm_core (configuration_derivatives.hpp): its first coordinate (null stays null)
        // and the distance between coordinates.
        template <ArrayLayout Layout, class P>
        P* robot_row(P* array, int robot, int dimension, int batch_size)
        {
            if (array == nullptr) {
                return nullptr;
            }
            if constexpr (Layout == ArrayLayout::robot_major) {
                return array + static_cast<std::size_t>(robot) * dimension;
            } else {
                (void)dimension;
                (void)batch_size;
                return array + robot;
            }
        }

        template <ArrayLayout Layout> std::size_t robot_stride(int batch_size)
        {
            return Layout == ArrayLayout::robot_major ? 1 : static_cast<std::size_t>(batch_size);
        }

        // Whether rows batch_size apart alias in the cache: a multiple of 4 KiB apart, a robot's
        // coordinates share a few cache sets and evict each other.
        template <class T> bool aliased_rows(int batch_size)
        {
            return static_cast<std::size_t>(batch_size) * sizeof(T) % 4096 == 0;
        }

        // One pack of the configuration functions: its robots' arrays, the caller's own or, when
        // the caller's rows alias in the cache, staged in the worker's PackBlock (rows Width
        // apart). row(array, lane, dimension) is a robot's first coordinate in an input()/output()
        // array (null stays null), `stride` the distance between its coordinates; store() copies a
        // staged output to the caller's.
        template <ArrayLayout Layout, class T, int Width> struct ConfigurationRows
        {
            PackBlock<T, Width, Layout> block;
            bool staged;
            std::size_t stride;

            const T* input(const T* array, int dimension)
            {
                return staged ? block.input(array, dimension) : array;
            }

            T* output(T* array, int dimension)
            {
                return staged && array != nullptr ? block.output(dimension) : array;
            }

            void store(const T* rows, T* array, int dimension) const
            {
                if (staged && array != nullptr) {
                    block.store(rows, array, dimension);
                }
            }

            template <class P> P* row(P* array, int lane, int dimension) const
            {
                if (array == nullptr) {
                    return nullptr;
                }
                return staged
                    ? array + lane
                    : robot_row<Layout>(array, block.base + lane, dimension, block.batch_size);
            }
        };

        // `function(rows, lanes)` for every pack: the configuration functions run each of its
        // `lanes` robots through the scalar per-joint maps, in either layout.
        template <ArrayLayout Layout, class T, int Width, class Function>
        void for_each_configuration_pack(Workspace<T, Width>& workspace, Function&& function)
        {
            const int batch_size = workspace.batch_size();
            const bool staged
                = Layout == ArrayLayout::coordinate_major && aliased_rows<T>(batch_size);
            const std::size_t stride
                = staged ? static_cast<std::size_t>(Width) : robot_stride<Layout>(batch_size);
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    ConfigurationRows<Layout, T, Width> rows {
                        { workspace.pack_block(worker), packed_robot * Width, batch_size }, staged,
                        stride
                    };
                    const int remaining = batch_size - packed_robot * Width;
                    function(rows, remaining < Width ? remaining : Width);
                });
        }

        // for_each_configuration_pack with the large outputs written through a tile (OutputTile):
        // `function(block, lanes, tile)`, the block for the pack's inputs.
        template <class T, int Width, std::size_t N, class Function>
        void for_each_configuration_tile(Workspace<T, Width>& workspace,
            const std::array<TileOutput<T>, N>& outputs, Function&& function)
        {
            const int batch_size = workspace.batch_size();
            for_each_output_tile(workspace, outputs,
                [&](int packed_robot, int worker, const OutputTile<T, N>& tile) {
                    PackBlock<T, Width, ArrayLayout::coordinate_major> block {
                        workspace.pack_block(worker), packed_robot * Width, batch_size
                    };
                    const int remaining = batch_size - packed_robot * Width;
                    function(block, remaining < Width ? remaining : Width, tile);
                });
        }

        // `function(robot)` for every robot, a pack of them per job: the configuration
        // derivatives run each robot through the scalar per-joint maps, in either layout.
        template <class T, int Width, class Function>
        void for_each_configuration_robot(Workspace<T, Width>& workspace, Function&& function)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int first = packed_robot * Width;
                const int last = first + Width < batch_size ? first + Width : batch_size;
                for (int robot = first; robot < last; ++robot) {
                    function(robot);
                }
            });
        }

        template <class T, int Width, class Joint>
        void initialize_joint(const Joint& joint, const T* lower, const T* upper, bool use_neutral,
            Pack<T, Width>* output);

        template <class T, class Joint>
        T neutral_scalar(const Joint& joint, const T* lower, const T* upper)
        {
            T value[7] { };
            joint.neutral_configuration(value);
            if (joint.nq() == 1) {
                const T unbounded = std::numeric_limits<T>::max();
                const bool has_lower = lower[0] != -unbounded;
                const bool has_upper = upper[0] != unbounded;
                if (has_lower && has_upper) {
                    value[0] = lower[0] * T(0.5) + upper[0] * T(0.5);
                } else if ((!has_lower || lower[0] <= T(0)) && (!has_upper || T(0) <= upper[0])) {
                    value[0] = T(0);
                } else {
                    value[0] = has_lower ? lower[0] : upper[0];
                }
            }
            return value[0];
        }

        template <class T, int Width, class Joint>
        void initialize_joint(const Joint& joint, const T* lower, const T* upper, bool use_neutral,
            Pack<T, Width>* output)
        {
            if constexpr (is_euclidean_joint_v<T, Joint>) {
                if (use_neutral && joint.nq() == 1) {
                    output[0] = Pack<T, Width>(neutral_scalar(joint, lower, upper));
                } else {
                    for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                        output[coordinate] = Pack<T, Width>(T(0));
                    }
                }
            } else {
                std::array<std::array<T, Width>, 7> values { };
                for (int lane = 0; lane < Width; ++lane) {
                    T value[7] { };
                    joint.neutral_configuration(value);
                    if (use_neutral && joint.nq() == 1) {
                        const T unbounded = std::numeric_limits<T>::max();
                        const bool has_lower = lower[0] != -unbounded;
                        const bool has_upper = upper[0] != unbounded;
                        if (has_lower && has_upper) {
                            value[0] = lower[0] * T(0.5) + upper[0] * T(0.5);
                        } else if ((!has_lower || lower[0] <= T(0))
                            && (!has_upper || T(0) <= upper[0])) {
                            value[0] = T(0);
                        } else {
                            value[0] = has_lower ? lower[0] : upper[0];
                        }
                    }
                    for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                        values[static_cast<std::size_t>(coordinate)][static_cast<std::size_t>(lane)]
                            = value[coordinate];
                    }
                }
                for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                    output[coordinate] = Pack<T, Width>::load(values[coordinate].data());
                }
            }
        }

    } // namespace detail

} // namespace articulus::simd
