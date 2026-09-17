#pragma once

#include <articulus/algorithm/configuration.hpp>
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

        template <class T, int Width>
        void validate_model_workspace(const Model<T>& model, const Workspace<T, Width>& workspace)
        {
            if (&model != &workspace.model()) {
                throw std::invalid_argument("SIMD workspace belongs to a different model");
            }
        }
        #endif

        template <class T, int Width>
        void load_joint(const T* source, int coordinate, int batch_size, int base,
            Pack<T, Width>* destination, int count)
        {
            for (int i = 0; i < count; ++i) {
                destination[i] = Pack<T, Width>::load(
                    source + static_cast<std::size_t>(coordinate + i) * batch_size + base);
            }
        }

        template <class T, int Width>
        void store_joint(T* destination, int coordinate, int batch_size, int base,
            const Pack<T, Width>* source, int count)
        {
            for (int i = 0; i < count; ++i) {
                source[i].store(
                    destination + static_cast<std::size_t>(coordinate + i) * batch_size + base);
            }
        }

        template <class T, int Width>
        void store_lanes(T* destination, int coordinate, int batch_size, int base,
            const std::array<T, Width>& source)
        {
            Pack<T, Width>::load(source.data())
                .store(destination + static_cast<std::size_t>(coordinate) * batch_size + base);
        }

        template <class T, int Width, class Joint>
        void integrate_joint(const Joint& joint, const Pack<T, Width>* q, const Pack<T, Width>* v,
            T dt, Pack<T, Width>* q_next)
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
                math::sincos(q[2], sine, cosine);
                q_next[0] = q[0] + cosine * local_translation.x - sine * local_translation.y;
                q_next[1] = q[1] + sine * local_translation.x + cosine * local_translation.y;
                q_next[2] = packed_so2_log(q[2] + angle_increment);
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
                const P angle = packed_so2_log(q_to[2] - q_from[2]);
                P sine;
                P cosine;
                math::sincos(q_from[2], sine, cosine);
                const P delta_x = q_to[0] - q_from[0];
                const P delta_y = q_to[1] - q_from[1];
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

        template <class T>
        void copy_scalar_configuration(
            const T* source, int batch_size, int environment, int count, T* destination)
        {
            for (int coordinate = 0; coordinate < count; ++coordinate) {
                destination[coordinate]
                    = source[static_cast<std::size_t>(coordinate) * batch_size + environment];
            }
        }

        template <class T>
        void scatter_scalar_configuration(
            const T* source, int batch_size, int environment, int count, T* destination)
        {
            for (int coordinate = 0; coordinate < count; ++coordinate) {
                destination[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = source[coordinate];
            }
        }

    } // namespace detail

    template <class T, int Width = native_width_v<T>>
    void integrate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        T dt, T* q_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_finite(dt, "integration timestep");
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, v, q_next, true);
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                using P = Pack<T, Width>;
                P joint_q[7] { };
                P joint_v[6] { };
                P joint_q_next[7] { };
                const auto& joint = model.joint_models()[i];
                detail::load_joint(q, qi, batch_size, base, joint_q, joint.nq());
                detail::load_joint(v, model.v_index()[i], batch_size, base, joint_v, joint.nv());
                std::visit(
                    [&](const auto& value) {
                        detail::integrate_joint(value, joint_q, joint_v, dt, joint_q_next);
                    },
                    joint.model);
                detail::store_joint(q_next, qi, batch_size, base, joint_q_next, joint.nq());
            }
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            std::vector<T> v_lane(static_cast<std::size_t>(model.nv()));
            std::vector<T> next_lane(static_cast<std::size_t>(model.nq()));
            detail::copy_scalar_configuration(
                q, batch_size, environment, model.nq(), q_lane.data());
            detail::copy_scalar_configuration(
                v, batch_size, environment, model.nv(), v_lane.data());
            articulus::integrate(model, q_lane.data(), v_lane.data(), dt, next_lane.data());
            detail::scatter_scalar_configuration(
                next_lane.data(), batch_size, environment, model.nq(), q_next);
        }
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>>
    void difference(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from, const T* q_to, T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(workspace, q_from, q_to, v,
            static_cast<std::size_t>(model.nv()) * workspace.batch_size());
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                using P = Pack<T, Width>;
                P from[7] { };
                P to[7] { };
                P tangent[6] { };
                const auto& joint = model.joint_models()[i];
                detail::load_joint(q_from, qi, batch_size, base, from, joint.nq());
                detail::load_joint(q_to, qi, batch_size, base, to, joint.nq());
                std::visit(
                    [&](const auto& value) { detail::difference_joint(value, from, to, tangent); },
                    joint.model);
                detail::store_joint(v, model.v_index()[i], batch_size, base, tangent, joint.nv());
            }
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> from(static_cast<std::size_t>(model.nq()));
            std::vector<T> to(static_cast<std::size_t>(model.nq()));
            std::vector<T> tangent(static_cast<std::size_t>(model.nv()));
            detail::copy_scalar_configuration(
                q_from, batch_size, environment, model.nq(), from.data());
            detail::copy_scalar_configuration(q_to, batch_size, environment, model.nq(), to.data());
            articulus::difference(model, from.data(), to.data(), tangent.data());
            detail::scatter_scalar_configuration(
                tangent.data(), batch_size, environment, model.nv(), v);
        }
    }

    template <class T, int Width = native_width_v<T>>
    void interpolate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T alpha, T* q_interpolated)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_finite(alpha, "interpolation parameter");
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(workspace, q_from, q_to, q_interpolated,
            static_cast<std::size_t>(model.nq()) * workspace.batch_size());
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                using P = Pack<T, Width>;
                P from[7] { };
                P to[7] { };
                P tangent[6] { };
                P interpolated[7] { };
                const auto& joint = model.joint_models()[i];
                detail::load_joint(q_from, qi, batch_size, base, from, joint.nq());
                detail::load_joint(q_to, qi, batch_size, base, to, joint.nq());
                std::visit(
                    [&](const auto& value) {
                        detail::difference_joint(value, from, to, tangent);
                        detail::integrate_joint(value, from, tangent, alpha, interpolated);
                    },
                    joint.model);
                detail::store_joint(q_interpolated, qi, batch_size, base, interpolated, joint.nq());
            }
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> from(static_cast<std::size_t>(model.nq()));
            std::vector<T> to(static_cast<std::size_t>(model.nq()));
            std::vector<T> output(static_cast<std::size_t>(model.nq()));
            detail::copy_scalar_configuration(
                q_from, batch_size, environment, model.nq(), from.data());
            detail::copy_scalar_configuration(q_to, batch_size, environment, model.nq(), to.data());
            articulus::interpolate(model, from.data(), to.data(), alpha, output.data());
            detail::scatter_scalar_configuration(
                output.data(), batch_size, environment, model.nq(), q_interpolated);
        }
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>>
    void distance(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T* output)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(
            workspace, q_from, q_to, output, static_cast<std::size_t>(workspace.batch_size()));
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            using P = Pack<T, Width>;
            P squared_distance(T(0));
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                P from[7] { };
                P to[7] { };
                P tangent[6] { };
                const auto& joint = model.joint_models()[i];
                detail::load_joint(q_from, qi, batch_size, base, from, joint.nq());
                detail::load_joint(q_to, qi, batch_size, base, to, joint.nq());
                std::visit(
                    [&](const auto& value) {
                        detail::difference_joint(value, from, to, tangent);
                        for (int coordinate = 0; coordinate < value.nv(); ++coordinate) {
                            squared_distance += tangent[coordinate] * tangent[coordinate];
                        }
                    },
                    joint.model);
            }
            math::sqrt(squared_distance).store(output + base);
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> from(static_cast<std::size_t>(model.nq()));
            std::vector<T> to(static_cast<std::size_t>(model.nq()));
            detail::copy_scalar_configuration(
                q_from, batch_size, environment, model.nq(), from.data());
            detail::copy_scalar_configuration(q_to, batch_size, environment, model.nq(), to.data());
            output[environment] = articulus::distance(model, from.data(), to.data());
        }
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, Workspace<T, Width>& workspace, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                using P = Pack<T, Width>;
                P output[7] { };
                const auto& joint = model.joint_models()[i];
                std::visit(
                    [&](const auto& value) {
                        detail::initialize_joint(value, static_cast<const T*>(nullptr),
                            static_cast<const T*>(nullptr), false, output);
                    },
                    joint.model);
                detail::store_joint(q, qi, batch_size, base, output, joint.nq());
            }
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> output(static_cast<std::size_t>(model.nq()));
            articulus::zero(model, output.data());
            detail::scatter_scalar_configuration(
                output.data(), batch_size, environment, model.nq(), q);
        }
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, Workspace<T, Width>& workspace, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
#endif
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int i = 0; i < model.num_bodies(); ++i) {
                const int qi = model.q_index()[i];
                if (qi < 0) {
                    continue;
                }
                using P = Pack<T, Width>;
                P output[7] { };
                const auto& joint = model.joint_models()[i];
                std::visit(
                    [&](const auto& value) {
                        detail::initialize_joint(value, model.lower_q_limits().data() + qi,
                            model.upper_q_limits().data() + qi, true, output);
                    },
                    joint.model);
                detail::store_joint(q, qi, batch_size, base, output, joint.nq());
            }
        });
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> output(static_cast<std::size_t>(model.nq()));
            articulus::neutral(model, output.data());
            detail::scatter_scalar_configuration(
                output.data(), batch_size, environment, model.nq(), q);
        }
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, Workspace<T, Width>& workspace,
        Generator& generator, T* q, T unbounded_range = T(1))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        articulus::detail::require_buffer(
            q, static_cast<std::size_t>(model.nq()) * workspace.batch_size(), "q output");
        articulus::detail::require_finite_positive(unbounded_range, "unbounded random range");
#endif
        for (int environment = 0; environment < workspace.batch_size(); ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, generator, q_lane.data(), unbounded_range);
            detail::scatter_scalar_configuration(
                q_lane.data(), workspace.batch_size(), environment, model.nq(), q);
        }
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>>
    void is_configuration_valid(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        std::uint8_t* output, T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        articulus::detail::require_buffer(
            q, static_cast<std::size_t>(model.nq()) * workspace.batch_size(), "q input");
        articulus::detail::require_buffer(output, static_cast<std::size_t>(workspace.batch_size()),
            "configuration validity output");
        articulus::detail::require_finite_nonnegative(
            tolerance, "configuration validity tolerance");
#endif
        const int first_tail = workspace.batch_size() - workspace.batch_size() % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int lane = 0; lane < Width; ++lane) {
                const int environment = base + lane;
                std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
                detail::copy_scalar_configuration(
                    q, workspace.batch_size(), environment, model.nq(), q_lane.data());
                output[environment]
                    = articulus::is_configuration_valid(model, q_lane.data(), tolerance) ? 1 : 0;
            }
        });
        for (int environment = first_tail; environment < workspace.batch_size(); ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            detail::copy_scalar_configuration(
                q, workspace.batch_size(), environment, model.nq(), q_lane.data());
            output[environment]
                = articulus::is_configuration_valid(model, q_lane.data(), tolerance) ? 1 : 0;
        }
    }

    template <class T, int Width = native_width_v<T>>
    void integrate(
        const Model<T>& model, Batch<T, Width>& batch, const T* q, const T* v, T dt, T* q_next)
    {
        integrate(model, batch.workspace(), q, v, dt, q_next);
    }

    template <class T, int Width = native_width_v<T>>
    void integrate(const Model<T>& model, Batch<T, Width>& batch, T dt)
    {
        integrate(model, batch.workspace(), batch.q_data(), batch.v_data(), dt, batch.q_data());
    }

    template <class T, int Width = native_width_v<T>>
    void interpolate(const Model<T>& model, Batch<T, Width>& batch, const T* q_from, const T* q_to,
        T alpha, T* q_interpolated)
    {
        interpolate(model, batch.workspace(), q_from, q_to, alpha, q_interpolated);
    }

    template <class T, int Width = native_width_v<T>>
    void difference(
        const Model<T>& model, Batch<T, Width>& batch, const T* q_from, const T* q_to, T* v)
    {
        difference(model, batch.workspace(), q_from, q_to, v);
    }

    template <class T, int Width = native_width_v<T>>
    void distance(
        const Model<T>& model, Batch<T, Width>& batch, const T* q_from, const T* q_to, T* output)
    {
        distance(model, batch.workspace(), q_from, q_to, output);
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, Batch<T, Width>& batch, T* q)
    {
        zero(model, batch.workspace(), q);
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, Batch<T, Width>& batch)
    {
        zero(model, batch.workspace(), batch.q_data());
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, Batch<T, Width>& batch, T* q)
    {
        neutral(model, batch.workspace(), q);
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, Batch<T, Width>& batch)
    {
        neutral(model, batch.workspace(), batch.q_data());
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, Batch<T, Width>& batch, Generator& generator,
        T* q, T unbounded_range = T(1))
    {
        random_configuration(model, batch.workspace(), generator, q, unbounded_range);
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, Batch<T, Width>& batch, Generator& generator,
        T unbounded_range = T(1))
    {
        random_configuration(model, batch.workspace(), generator, batch.q_data(), unbounded_range);
    }

    template <class T, int Width = native_width_v<T>>
    void is_configuration_valid(const Model<T>& model, Batch<T, Width>& batch, const T* q,
        std::uint8_t* output, T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
        is_configuration_valid(model, batch.workspace(), q, output, tolerance);
    }

    template <class T, int Width = native_width_v<T>>
    void integrate(
        const Model<T>& model, BatchView<T, Width>& batch, const T* q, const T* v, T dt, T* q_next)
    {
        integrate(model, batch.workspace(), q, v, dt, q_next);
    }

    template <class T, int Width = native_width_v<T>>
    void integrate(const Model<T>& model, BatchView<T, Width>& batch, T dt)
    {
        integrate(model, batch.workspace(), batch.q_data(), batch.v_data(), dt, batch.q_data());
    }

    template <class T, int Width = native_width_v<T>>
    void interpolate(const Model<T>& model, BatchView<T, Width>& batch, const T* q_from,
        const T* q_to, T alpha, T* q_interpolated)
    {
        interpolate(model, batch.workspace(), q_from, q_to, alpha, q_interpolated);
    }

    template <class T, int Width = native_width_v<T>>
    void difference(
        const Model<T>& model, BatchView<T, Width>& batch, const T* q_from, const T* q_to, T* v)
    {
        difference(model, batch.workspace(), q_from, q_to, v);
    }

    template <class T, int Width = native_width_v<T>>
    void distance(const Model<T>& model, BatchView<T, Width>& batch, const T* q_from, const T* q_to,
        T* output)
    {
        distance(model, batch.workspace(), q_from, q_to, output);
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, BatchView<T, Width>& batch, T* q)
    {
        zero(model, batch.workspace(), q);
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, BatchView<T, Width>& batch)
    {
        zero(model, batch.workspace(), batch.q_data());
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, BatchView<T, Width>& batch, T* q)
    {
        neutral(model, batch.workspace(), q);
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, BatchView<T, Width>& batch)
    {
        neutral(model, batch.workspace(), batch.q_data());
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, BatchView<T, Width>& batch,
        Generator& generator, T* q, T unbounded_range = T(1))
    {
        random_configuration(model, batch.workspace(), generator, q, unbounded_range);
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, BatchView<T, Width>& batch,
        Generator& generator, T unbounded_range = T(1))
    {
        random_configuration(model, batch.workspace(), generator, batch.q_data(), unbounded_range);
    }

    template <class T, int Width = native_width_v<T>>
    void is_configuration_valid(const Model<T>& model, BatchView<T, Width>& batch, const T* q,
        std::uint8_t* output, T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
        is_configuration_valid(model, batch.workspace(), q, output, tolerance);
    }

} // namespace articulus::simd
