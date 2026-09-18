#pragma once

#include <articulus/detail/validation.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/model/model.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace articulus
{

    namespace detail
    {

        template <class T> bool has_lower_configuration_limit(T value)
        {
            return value != -std::numeric_limits<T>::max();
        }

        template <class T> bool has_upper_configuration_limit(T value)
        {
            return value != std::numeric_limits<T>::max();
        }

        template <class T, class Generator>
        T sample_coordinate(T lower, T upper, T unbounded_range, Generator& generator)
        {
            const bool has_lower = has_lower_configuration_limit(lower);
            const bool has_upper = has_upper_configuration_limit(upper);
            const T sampled_lower
                = has_lower ? lower : (has_upper ? upper - unbounded_range : -unbounded_range);
            const T sampled_upper
                = has_upper ? upper : (has_lower ? lower + unbounded_range : unbounded_range);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!(sampled_lower <= sampled_upper)) {
                throw std::invalid_argument("Articulus configuration limits are invalid");
            }
#endif
            return std::uniform_real_distribution<T>(sampled_lower, sampled_upper)(generator);
        }

        template <class T, class Generator>
        T sample_principal_angle(T lower, T upper, Generator& generator)
        {
            T sampled_lower = -math::constants<T>::pi;
            T sampled_upper = math::constants<T>::pi;
            if (has_lower_configuration_limit(lower)) {
                sampled_lower = std::max(sampled_lower, lower);
            }
            if (has_upper_configuration_limit(upper)) {
                sampled_upper = std::min(sampled_upper, upper);
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!(sampled_lower <= sampled_upper)) {
                throw std::invalid_argument(
                    "Articulus angular configuration limits do not intersect [-pi, pi]");
            }
#endif
            return std::uniform_real_distribution<T>(sampled_lower, sampled_upper)(generator);
        }

        template <class T, class Generator> Quaternion<T> random_quaternion(Generator& generator)
        {
            std::normal_distribution<T> normal(T(0), T(1));
            const Quaternion<T> result { normal(generator), normal(generator), normal(generator),
                normal(generator) };
            return result.normalized();
        }

        template <class T, class Generator, class Joint>
        void random_joint_configuration(const Joint& joint, const T* lower, const T* upper,
            T unbounded_range, T* q, Generator& generator)
        {
            if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
                return;
            } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>
                || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
                q[0] = sample_principal_angle(lower[0], upper[0], generator);
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const Quaternion<T> rotation = random_quaternion<T>(generator);
                q[0] = rotation.w;
                q[1] = rotation.x;
                q[2] = rotation.y;
                q[3] = rotation.z;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                q[0] = sample_coordinate(lower[0], upper[0], unbounded_range, generator);
                q[1] = sample_coordinate(lower[1], upper[1], unbounded_range, generator);
                q[2] = sample_principal_angle(lower[2], upper[2], generator);
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const Quaternion<T> rotation = random_quaternion<T>(generator);
                q[0] = rotation.w;
                q[1] = rotation.x;
                q[2] = rotation.y;
                q[3] = rotation.z;
                for (int coordinate = 0; coordinate < 3; ++coordinate) {
                    q[coordinate + 4] = sample_coordinate(
                        lower[coordinate + 4], upper[coordinate + 4], unbounded_range, generator);
                }
            } else {
                for (int coordinate = 0; coordinate < joint.nq(); ++coordinate) {
                    q[coordinate] = sample_coordinate(
                        lower[coordinate], upper[coordinate], unbounded_range, generator);
                }
            }
        }

        template <class T, class Joint>
        bool is_joint_configuration_valid(const Joint&, const T* q, T tolerance)
        {
            if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
                return true;
            } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>
                || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
                return q[0] >= -math::constants<T>::pi - tolerance
                    && q[0] <= math::constants<T>::pi + tolerance;
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const T squared_norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                return std::abs(squared_norm - T(1)) <= tolerance;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                return q[2] >= -math::constants<T>::pi - tolerance
                    && q[2] <= math::constants<T>::pi + tolerance;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const T squared_norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                return std::abs(squared_norm - T(1)) <= tolerance;
            } else {
                return true;
            }
        }

    } // namespace detail

    // Integrate every joint configuration by a tangent-space increment. The
    // tangent and configuration arrays use the model's concatenated v and q
    // layouts, respectively.
    template <class T>
    ARTICULUS_HD void integrate(const ModelView<T>& model, const T* q, const T* v, T dt, T* q_next)
    {
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                model.joint_models[i].integrate(q + qi, v + model.v_index[i], dt, q_next + qi);
            }
        }
    }

    template <class T>
    void integrate(const Model<T>& model, const T* q, const T* v, T dt, T* q_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(dt, "integration timestep");
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(q_next, static_cast<std::size_t>(model.nq()), "q output");
#endif
        integrate(model.view(), q, v, dt, q_next);
    }

    // Interpolate along the manifold geodesic from q_from to q_to. Values of
    // alpha outside [0, 1] intentionally provide manifold extrapolation.
    template <class T>
    ARTICULUS_HD void interpolate(
        const ModelView<T>& model, const T* q_from, const T* q_to, T alpha, T* q_interpolated)
    {
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                T tangent[6] { };
                model.joint_models[i].difference(q_from + qi, q_to + qi, tangent);
                model.joint_models[i].integrate(q_from + qi, tangent, alpha, q_interpolated + qi);
            }
        }
    }

    template <class T>
    void interpolate(
        const Model<T>& model, const T* q_from, const T* q_to, T alpha, T* q_interpolated)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(alpha, "interpolation parameter");
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(q_interpolated, static_cast<std::size_t>(model.nq()), "q output");
#endif
        interpolate(model.view(), q_from, q_to, alpha, q_interpolated);
    }

    // Compute the tangent taking q_from to q_to for every joint.
    template <class T>
    ARTICULUS_HD void difference(const ModelView<T>& model, const T* q_from, const T* q_to, T* v)
    {
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                model.joint_models[i].difference(q_from + qi, q_to + qi, v + model.v_index[i]);
            }
        }
    }

    template <class T> void difference(const Model<T>& model, const T* q_from, const T* q_to, T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v output");
#endif
        difference(model.view(), q_from, q_to, v);
    }

    // Return the norm of the concatenated tangent-space difference.
    template <class T>
    ARTICULUS_HD T distance(const ModelView<T>& model, const T* q_from, const T* q_to)
    {
        T squared_distance { };
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                T tangent[6] { };
                model.joint_models[i].difference(q_from + qi, q_to + qi, tangent);
                for (int coordinate = 0; coordinate < model.joint_models[i].nv(); ++coordinate) {
                    squared_distance += tangent[coordinate] * tangent[coordinate];
                }
            }
        }
        return math::sqrt(squared_distance);
    }

    template <class T> T distance(const Model<T>& model, const T* q_from, const T* q_to)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
#endif
        return distance(model.view(), q_from, q_to);
    }

    // Initialize every joint at an admissible neutral configuration. Finite
    // scalar position limits take precedence and use their midpoint; joints
    // without position limits use their identity/zero element.
    template <class T> ARTICULUS_HD void neutral(const ModelView<T>& model, T* q)
    {
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                model.joint_models[i].neutral_configuration(q + qi);
                if (model.joint_models[i].nq() == 1) {
                    const T unbounded = std::numeric_limits<T>::max();
                    const T lower = model.lower_q_limits[qi];
                    const T upper = model.upper_q_limits[qi];
                    const bool has_lower = lower != -unbounded;
                    const bool has_upper = upper != unbounded;
                    if (has_lower && has_upper) {
                        q[qi] = lower * T(0.5) + upper * T(0.5);
                    } else if ((!has_lower || lower <= T(0)) && (!has_upper || T(0) <= upper)) {
                        q[qi] = T(0);
                    } else {
                        q[qi] = has_lower ? lower : upper;
                    }
                }
            }
        }
    }

    template <class T> void neutral(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        neutral(model.view(), q);
    }

    // Initialize every joint at its zero state. This ignores configuration
    // limits; finite scalar limits are handled by neutral() instead. Group
    // joints use their identity representation because an all-zero quaternion
    // or group coordinate tuple would not be a valid configuration.
    template <class T> ARTICULUS_HD void zero(const ModelView<T>& model, T* q)
    {
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                model.joint_models[i].neutral_configuration(q + qi);
            }
        }
    }

    template <class T> void zero(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        zero(model.view(), q);
    }

    // Sample a valid configuration. Finite scalar limits are honored. Since
    // an unbounded Euclidean coordinate has no uniform distribution, its
    // fallback interval is [-unbounded_range, unbounded_range], shifted when
    // only one finite limit is present. SO(2)-valued coordinates are sampled
    // from their principal interval, and SO(3) orientations uniformly from
    // unit quaternions.
    template <class T, class Generator>
    void random_configuration(
        const ModelView<T>& model, Generator& generator, T* q, T unbounded_range = T(1))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (model.nq > 0 && q == nullptr) {
            throw std::invalid_argument("Articulus random configuration requires an output");
        }
        if (!(unbounded_range > T(0)) || !std::isfinite(unbounded_range)) {
            throw std::invalid_argument("Articulus unbounded random range must be positive");
        }
#endif
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi >= 0) {
                const T* lower = model.lower_q_limits + qi;
                const T* upper = model.upper_q_limits + qi;
                std::visit(
                    [&](const auto& joint) {
                        detail::random_joint_configuration(
                            joint, lower, upper, unbounded_range, q + qi, generator);
                    },
                    model.joint_models[i].model);
            }
        }
    }

    template <class T, class Generator>
    void random_configuration(
        const Model<T>& model, Generator& generator, T* q, T unbounded_range = T(1))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        random_configuration(model.view(), generator, q, unbounded_range);
    }

    // Check scalar limits, quaternion normalization, and principal-angle
    // storage. The tolerance is absolute and applies to both limits and
    // manifold normalization.
    template <class T>
    bool is_configuration_valid(const ModelView<T>& model, const T* q,
        T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
        if (model.nq > 0 && q == nullptr) {
            return false;
        }
        if (!(tolerance >= T(0)) || !std::isfinite(tolerance)) {
            return false;
        }
        for (int i = 0; i < model.njoints; ++i) {
            const int qi = model.q_index[i];
            if (qi < 0) {
                continue;
            }
            const int dimension = model.joint_models[i].nq();
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                const T value = q[qi + coordinate];
                if (!std::isfinite(value)) {
                    return false;
                }
                if (value < model.lower_q_limits[qi + coordinate] - tolerance
                    || value > model.upper_q_limits[qi + coordinate] + tolerance) {
                    return false;
                }
            }
            if (!std::visit(
                    [&](const auto& joint) {
                        return detail::is_joint_configuration_valid(joint, q + qi, tolerance);
                    },
                    model.joint_models[i].model)) {
                return false;
            }
        }
        return true;
    }

    template <class T>
    bool is_configuration_valid(
        const Model<T>& model, const T* q, T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_finite_nonnegative(tolerance, "configuration validity tolerance");
#endif
        return is_configuration_valid(model.view(), q, tolerance);
    }

} // namespace articulus
