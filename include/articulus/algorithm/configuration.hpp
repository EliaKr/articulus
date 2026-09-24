#pragma once

/**
 * @file configuration.hpp
 * @brief Whole-model manifold configuration operations.
 *
 * These functions operate directly on the model's concatenated `q` and `v`
 * arrays and do not require a workspace. Group joints use the right/local
 * increment convention; Euclidean joints use addition.
 */

#include <articulus/algorithm/detail/configuration_context.hpp>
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
                q[0] = sample_principal_angle(lower[0], upper[0], generator);
                q[1] = sample_coordinate(lower[1], upper[1], unbounded_range, generator);
                q[2] = sample_coordinate(lower[2], upper[2], unbounded_range, generator);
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

        // Largest number of configuration coordinates in one joint (SE(3)).
        inline constexpr int max_joint_nq = 7;

        // Sample every joint in model order and pass each joint's coordinates to
        // `emit(q_index, values, count)`. Drawing joint by joint keeps the
        // generator's stream identical however the caller stores the result, so
        // the scalar and batched samplers produce the same configurations.
        template <class T, class Generator, class Emit>
        void sample_random_configuration(
            const ModelView<T>& model, Generator& generator, T unbounded_range, Emit&& emit)
        {
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi >= 0) {
                    T values[max_joint_nq] { };
                    const T* lower = model.lower_q_limits + qi;
                    const T* upper = model.upper_q_limits + qi;
                    std::visit(
                        [&](const auto& joint) {
                            random_joint_configuration(
                                joint, lower, upper, unbounded_range, values, generator);
                        },
                        model.joint_models[i].model);
                    emit(qi, values, model.joint_models[i].nq());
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
                return q[0] >= -math::constants<T>::pi - tolerance
                    && q[0] <= math::constants<T>::pi + tolerance;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const T squared_norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                return std::abs(squared_norm - T(1)) <= tolerance;
            } else {
                return true;
            }
        }

        // Validity check for a configuration whose coordinate `c` is stored at
        // `q[c * stride]`. Stride 1 is an ordinary contiguous configuration; a
        // batch stored coordinate-major passes its batch size (with `q` offset to
        // the robot). Each joint is gathered into a small stack array, so no
        // storage is allocated for either layout.
        template <class T>
        bool is_configuration_valid_strided(
            const ModelView<T>& model, const T* q, std::size_t stride, T tolerance)
        {
            if (!(tolerance >= T(0)) || !std::isfinite(tolerance)) {
                return false;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int dimension = model.joint_models[i].nq();
                T joint_q[max_joint_nq] { };
                for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                    const T value = q[static_cast<std::size_t>(qi + coordinate) * stride];
                    if (!std::isfinite(value)) {
                        return false;
                    }
                    if (value < model.lower_q_limits[qi + coordinate] - tolerance
                        || value > model.upper_q_limits[qi + coordinate] + tolerance) {
                        return false;
                    }
                    joint_q[coordinate] = value;
                }
                if (!std::visit(
                        [&](const auto& joint) {
                            return is_joint_configuration_valid(joint, joint_q, tolerance);
                        },
                        model.joint_models[i].model)) {
                    return false;
                }
            }
            return true;
        }

    } // namespace detail

    /**
     * @brief Integrate every joint by \f$v\,dt\f$ in its tangent space.
     *
     * Group-valued joints use \f$q_{\mathrm{next}}=q\,\exp(v\,dt)\f$ and the arrays use
     * the model's concatenated `q` and `v` layouts.
     */
    template <class T>
    ARTICULUS_HD void integrate(const ModelView<T>& model, const T* q, const T* v, T dt, T* q_next)
    {
        detail::ConfigurationContext<T> context { model, q, v, nullptr, nullptr, q_next, nullptr };
        detail::algorithm_core::integrate_configuration(context, dt);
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

    /**
     * @brief Interpolate along the manifold geodesic from `q_from` to `q_to`.
     *
     * Values of `alpha` outside `[0, 1]` intentionally extrapolate.
     */
    template <class T>
    ARTICULUS_HD void interpolate(
        const ModelView<T>& model, const T* q_from, const T* q_to, T alpha, T* q_interpolated)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to,
            q_interpolated, nullptr };
        detail::algorithm_core::interpolate_configuration(context, alpha);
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

    /** @brief Return the shortest/local tangent taking `q_from` to `q_to`. */
    template <class T>
    ARTICULUS_HD void difference(const ModelView<T>& model, const T* q_from, const T* q_to, T* v)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to, nullptr,
            v };
        detail::algorithm_core::difference_configuration(context);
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

    /** @brief Return the norm of the concatenated manifold difference. */
    template <class T>
    ARTICULUS_HD T distance(const ModelView<T>& model, const T* q_from, const T* q_to)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to, nullptr,
            nullptr };
        return detail::algorithm_core::distance_configuration(context);
    }

    template <class T> T distance(const Model<T>& model, const T* q_from, const T* q_to)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
#endif
        return distance(model.view(), q_from, q_to);
    }

    /**
     * @brief Initialize an admissible neutral configuration.
     *
     * Finite scalar position limits use their midpoint; unbounded joints use
     * their identity/zero element.
     */
    template <class T> ARTICULUS_HD void neutral(const ModelView<T>& model, T* q)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, nullptr, nullptr, q,
            nullptr };
        detail::algorithm_core::neutral_configuration(context);
    }

    template <class T> void neutral(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        neutral(model.view(), q);
    }

    /**
     * @brief Initialize the zero/identity state, ignoring position limits.
     *
     * Group joints use their valid identity representation rather than an
     * all-zero quaternion or group tuple.
     */
    template <class T> ARTICULUS_HD void zero(const ModelView<T>& model, T* q)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, nullptr, nullptr, q,
            nullptr };
        detail::algorithm_core::zero_configuration(context);
    }

    template <class T> void zero(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        zero(model.view(), q);
    }

    /**
     * @brief Sample a valid configuration using a caller-supplied generator.
     *
     * Finite scalar limits are honored. Unbounded Euclidean coordinates use a
     * finite fallback interval controlled by `unbounded_range`; SO(2) angles
     * use their principal interval and SO(3) orientations use unit quaternions.
     */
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
        detail::sample_random_configuration(
            model, generator, unbounded_range, [&](int qi, const T* values, int count) {
                for (int coordinate = 0; coordinate < count; ++coordinate) {
                    q[qi + coordinate] = values[coordinate];
                }
            });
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

    /**
     * @brief Check finite values, scalar limits, and manifold representation.
     *
     * `tolerance` is absolute and applies to limits and manifold checks.
     */
    template <class T>
    bool is_configuration_valid(const ModelView<T>& model, const T* q,
        T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
        if (model.nq > 0 && q == nullptr) {
            return false;
        }
        return detail::is_configuration_valid_strided(model, q, 1, tolerance);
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
