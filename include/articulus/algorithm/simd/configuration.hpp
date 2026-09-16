#pragma once

#include <articulus/algorithm/configuration.hpp>
#include <articulus/batch/simd/workspace.hpp>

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

        template <class T, int Width>
        void validate_buffers(const Workspace<T, Width>& workspace, const T* q, const T* v,
            T* q_output, bool requires_velocity)
        {
            if (workspace.batch_size() > 0 && workspace.model().nq() > 0
                && (q == nullptr || q_output == nullptr)) {
                throw std::invalid_argument("SIMD configuration q buffer is null");
            }
            if (requires_velocity && workspace.batch_size() > 0 && workspace.model().nv() > 0
                && v == nullptr) {
                throw std::invalid_argument("SIMD configuration v buffer is null");
            }
        }

        template <class T, int Width>
        void validate_input_buffers(
            const Workspace<T, Width>& workspace, const T* q_from, const T* q_to, T* output)
        {
            if (workspace.batch_size() > 0 && workspace.model().nq() > 0
                && (q_from == nullptr || q_to == nullptr)) {
                throw std::invalid_argument("SIMD configuration q buffer is null");
            }
            if (workspace.batch_size() > 0 && output == nullptr) {
                throw std::invalid_argument("SIMD configuration output buffer is null");
            }
        }

        template <class T, int Width>
        void validate_model_workspace(const Model<T>& model, const Workspace<T, Width>& workspace)
        {
            if (&model != &workspace.model()) {
                throw std::invalid_argument("SIMD workspace belongs to a different model");
            }
        }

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
            if constexpr (is_euclidean_joint_v<T, Joint>) {
                for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                    q_next[coordinate] = q[coordinate] + v[coordinate] * dt;
                }
            } else {
                std::array<std::array<T, Width>, 7> output { };
                for (int lane = 0; lane < Width; ++lane) {
                    T q_lane[7] { };
                    T v_lane[6] { };
                    T next_lane[7] { };
                    for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                        q_lane[coordinate] = q[coordinate].lane(lane);
                    }
                    for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                        v_lane[coordinate] = v[coordinate].lane(lane);
                    }
                    joint.integrate(q_lane, v_lane, dt, next_lane);
                    for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                        output[static_cast<std::size_t>(coordinate)][static_cast<std::size_t>(lane)]
                            = next_lane[coordinate];
                    }
                }
                for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                    q_next[coordinate] = Pack<T, Width>::load(output[coordinate].data());
                }
            }
        }

        template <class T, int Width, class Joint>
        void difference_joint(const Joint& joint, const Pack<T, Width>* q_from,
            const Pack<T, Width>* q_to, Pack<T, Width>* tangent)
        {
            if constexpr (is_euclidean_joint_v<T, Joint>) {
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    tangent[coordinate] = q_to[coordinate] - q_from[coordinate];
                }
            } else {
                std::array<std::array<T, Width>, 6> output { };
                for (int lane = 0; lane < Width; ++lane) {
                    T from_lane[7] { };
                    T to_lane[7] { };
                    T tangent_lane[6] { };
                    for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                        from_lane[coordinate] = q_from[coordinate].lane(lane);
                        to_lane[coordinate] = q_to[coordinate].lane(lane);
                    }
                    joint.difference(from_lane, to_lane, tangent_lane);
                    for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                        output[static_cast<std::size_t>(coordinate)][static_cast<std::size_t>(lane)]
                            = tangent_lane[coordinate];
                    }
                }
                for (int coordinate = 0; coordinate < joint.nv(); ++coordinate) {
                    tangent[coordinate] = Pack<T, Width>::load(output[coordinate].data());
                }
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
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, v, q_next, true);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
        }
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
    }

    template <class T, int Width = native_width_v<T>>
    void difference(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from, const T* q_to, T* v)
    {
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(workspace, q_from, q_to, v);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
        }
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
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(workspace, q_from, q_to, q_interpolated);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
                        if constexpr (detail::is_euclidean_joint_v<T,
                                          std::decay_t<decltype(value)>>) {
                            for (int coordinate = 0; coordinate < value.nq(); ++coordinate) {
                                interpolated[coordinate] = from[coordinate]
                                    + (to[coordinate] - from[coordinate]) * alpha;
                            }
                        } else {
                            std::array<std::array<T, Width>, 7> output { };
                            for (int lane = 0; lane < Width; ++lane) {
                                T from_lane[7] { };
                                T to_lane[7] { };
                                T output_lane[7] { };
                                T tangent_lane[6] { };
                                for (int coordinate = 0; coordinate < value.nq(); ++coordinate) {
                                    from_lane[coordinate] = from[coordinate].lane(lane);
                                    to_lane[coordinate] = to[coordinate].lane(lane);
                                }
                                value.difference(from_lane, to_lane, tangent_lane);
                                value.integrate(from_lane, tangent_lane, alpha, output_lane);
                                for (int coordinate = 0; coordinate < value.nq(); ++coordinate) {
                                    output[static_cast<std::size_t>(coordinate)]
                                          [static_cast<std::size_t>(lane)]
                                        = output_lane[coordinate];
                                }
                            }
                            for (int coordinate = 0; coordinate < value.nq(); ++coordinate) {
                                interpolated[coordinate]
                                    = Pack<T, Width>::load(output[coordinate].data());
                            }
                        }
                    },
                    joint.model);
                detail::store_joint(q_interpolated, qi, batch_size, base, interpolated, joint.nq());
            }
        }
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
    }

    template <class T, int Width = native_width_v<T>>
    void distance(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T* output)
    {
        detail::validate_model_workspace(model, workspace);
        detail::validate_input_buffers(workspace, q_from, q_to, output);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
        }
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
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
        }
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> output(static_cast<std::size_t>(model.nq()));
            articulus::zero(model, output.data());
            detail::scatter_scalar_configuration(
                output.data(), batch_size, environment, model.nq(), q);
        }
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, Workspace<T, Width>& workspace, T* q)
    {
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        for (int base = 0; base < first_tail; base += Width) {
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
        }
        for (int environment = first_tail; environment < batch_size; ++environment) {
            std::vector<T> output(static_cast<std::size_t>(model.nq()));
            articulus::neutral(model, output.data());
            detail::scatter_scalar_configuration(
                output.data(), batch_size, environment, model.nq(), q);
        }
    }

    template <class T, int Width = native_width_v<T>, class Generator>
    void random_configuration(const Model<T>& model, Workspace<T, Width>& workspace,
        Generator& generator, T* q, T unbounded_range = T(1))
    {
        if (workspace.batch_size() > 0 && model.nq() > 0 && q == nullptr) {
            throw std::invalid_argument("SIMD random configuration q buffer is null");
        }
        for (int environment = 0; environment < workspace.batch_size(); ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, generator, q_lane.data(), unbounded_range);
            detail::scatter_scalar_configuration(
                q_lane.data(), workspace.batch_size(), environment, model.nq(), q);
        }
    }

    template <class T, int Width = native_width_v<T>>
    void is_configuration_valid(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        std::uint8_t* output, T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
        if (workspace.batch_size() > 0 && model.nq() > 0 && q == nullptr) {
            throw std::invalid_argument("SIMD validity q buffer is null");
        }
        if (workspace.batch_size() > 0 && output == nullptr) {
            throw std::invalid_argument("SIMD validity output buffer is null");
        }
        for (int environment = 0; environment < workspace.batch_size(); ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            detail::copy_scalar_configuration(
                q, workspace.batch_size(), environment, model.nq(), q_lane.data());
            output[environment]
                = articulus::is_configuration_valid(model, q_lane.data(), tolerance) ? 1 : 0;
        }
    }

} // namespace articulus::simd
