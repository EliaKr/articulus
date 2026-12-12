#pragma once

// clang-format off
/**
 * @file configuration.hpp
 * @brief Whole-model manifold configuration operations.
 *
 * These functions operate directly on the model's concatenated `q` and `v`
 * arrays and do not require a workspace. Group joints use the right/local
 * increment convention; Euclidean joints use addition.
 *
 * @details
 * A configuration @f$q@f$ lives on a product manifold (one factor per joint) and a
 * velocity, acceleration, or tangent step @f$v@f$ lives in the matching tangent space, so
 * `nq` and `nv` differ whenever a joint stores a redundant representation:
 *
 * | joint | `q` block | tangent block | @f$(n_q,n_v)@f$ |
 * | --- | --- | --- | --- |
 * | revolute, prismatic, screw | scalar | scalar | (1, 1) |
 * | continuous / SO(2) | principal angle | scalar rate | (1, 1) |
 * | SO(3) | unit quaternion @f$(w,x,y,z)@f$ | angular 3-vector | (4, 3) |
 * | SE(2) | @f$(\theta,x,y)@f$ | (angular, linear @f$x,y@f$) | (3, 3) |
 * | SE(3) | @f$(w,x,y,z,t_x,t_y,t_z)@f$ | (angular, linear) | (7, 6) |
 *
 * @math
 * With the right increment @f$q\oplus\delta=q\,\mathrm{Exp}(\delta)@f$ and its inverse
 * @f$q_2\ominus q_1=\log(q_1^{-1}q_2)@f$, every operation is a group identity:
 * @f[
 *   \mathrm{integrate}(q,v,dt)=q\oplus(v\,dt),\quad
 *   \mathrm{difference}(q_1,q_2)=q_1^{-1}q_2\text{'s log},\quad
 *   \mathrm{interpolate}(q_0,q_1,\alpha)=q_0\oplus\bigl(\alpha\,(q_1\ominus q_0)\bigr).
 * @f]
 * Useful invariants for tests: @f$\mathrm{integrate}(q,0)=q@f$,
 * @f$\mathrm{difference}(q,q)=0@f$,
 * @f$\mathrm{integrate}(q,\mathrm{difference}(q,q'))=q'@f$.
 *
 * @hint
 * Never add configuration arrays or subtract quaternion coefficients; use these
 * functions so finite differences, controllers, and optimizers stay on the manifold.
 *
 * @guide{math,Section "The rotation and rigid-motion manifolds"}
 */
// clang-format on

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
            if (!(sampled_lower <= sampled_upper)) {
                const bool has_lower = has_lower_configuration_limit(lower);
                const bool has_upper = has_upper_configuration_limit(upper);
                const T two_pi = T(2) * math::constants<T>::pi;
                const T lo
                    = has_lower ? lower : (has_upper ? upper - two_pi : -math::constants<T>::pi);
                const T hi
                    = has_upper ? upper : (has_lower ? lower + two_pi : math::constants<T>::pi);
                if (!(lo <= hi)) {
                    throw std::invalid_argument(
                        "Articulus angular configuration limits are invalid");
                }
                return SO2<T>::exp(std::uniform_real_distribution<T>(lo, hi)(generator)).log();
            }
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

        // Validity check for one contiguous configuration (a robot-major batch passes
        // each robot's row). Each joint is gathered into a small stack array, so no
        // storage is allocated.
        template <class T>
        bool configuration_valid(const ModelView<T>& model, const T* q, T tolerance)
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
                    const T value = q[qi + coordinate];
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

    // clang-format off
    /**
     * @brief Integrate every joint by @f$v\,dt@f$ in its tangent space.
     *
     * @param model Articulated model.
     * @param q Current configuration, length `nq`.
     * @param v Tangent velocity, length `nv`.
     * @param dt Time step (finite).
     * @param q_next Output configuration, length `nq` (may alias `q`).
     *
     * Group-valued joints use @f$q_{\mathrm{next}}=q\,\exp(v\,dt)@f$ and the arrays use
     * the model's concatenated `q` and `v` layouts.
     *
     * @math
     * Euclidean: @f$q+v\,dt@f$. SO(2)/continuous: @f$\mathrm{wrap}(\theta+\omega\,dt)@f$ to
     * the principal interval. SO(3): the quaternion product @f$q\,\mathrm{Exp}_q(\omega\,dt)@f$,
     * with @f$\mathrm{Exp}_q(\phi)=(\cos\tfrac\theta2,\ \tfrac{\sin(\theta/2)}{\theta}\phi)@f$.
     * SE(3): @f$(R,p)\bigl(\mathrm{Exp}(\omega dt),\,J_l(\omega dt)\,\nu\,dt\bigr)@f$, so a
     * body-frame linear velocity sweeps an arc while the body rotates.
     *
     * @impl Per-joint dispatch (no workspace, no ambient vector); small-angle branches use Taylor
     * series and the half-angle identities to avoid cancellation. The quaternion sign of `q`
     * is preserved (the update is continuous in `dt`).
     * @complexity @f$O(N_b)@f$.
     * @hint This is the operation to use for a simulator's semi-implicit Euler step:
     * `v += a * dt; integrate(q, v, dt, q)`.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void integrate(const ModelView<T>& model, const T* q, const T* v, T dt, T* q_next)
    {
        detail::ConfigurationContext<T> context { model, q, v, nullptr, nullptr, q_next, nullptr };
        detail::algorithm_core::integrate_configuration(context, dt);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `integrate(model.view(), ...)`.
     */
    // clang-format on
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

    // clang-format off
    /**
     * @brief Interpolate along the manifold geodesic from `q_from` to `q_to`.
     *
     * Values of `alpha` outside `[0, 1]` intentionally extrapolate.
     *
     * @math @f$q(\alpha)=q_0\oplus\bigl(\alpha\,(q_1\ominus q_0)\bigr)@f$, the constant-speed
     * geodesic of the right-invariant metric; for Euclidean joints this is the affine
     * interpolation @f$(1-\alpha)q_0+\alpha q_1@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void interpolate(
        const ModelView<T>& model, const T* q_from, const T* q_to, T alpha, T* q_interpolated)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to,
            q_interpolated, nullptr };
        detail::algorithm_core::interpolate_configuration(context, alpha);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `interpolate(model.view(), ...)`.
     */
    // clang-format on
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

    // clang-format off
    /**
     * @brief Return the shortest/local tangent taking `q_from` to `q_to`.
     *
     * @math @f$\delta=\log\bigl(q_{\mathrm{from}}^{-1}q_{\mathrm{to}}\bigr)@f$ per joint: subtraction
     * for Euclidean joints, the principal angle for SO(2), the quaternion logarithm
     * @f$2\,\mathrm{atan2}(\|r\|,w)\,r/\|r\|@f$ (sign chosen so the angle is in @f$[0,\pi]@f$) for
     * SO(3), and @f$(\phi,\,J_l(\phi)^{-1}p)@f$ for SE(3).
     * @hint Near a rotation of @f$\pi@f$ the shortest tangent is not unique and jumps; this is
     * inherent to the manifold, not a numerical defect.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void difference(const ModelView<T>& model, const T* q_from, const T* q_to, T* v)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to, nullptr,
            v };
        detail::algorithm_core::difference_configuration(context);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `difference(model.view(), ...)`.
     */
    // clang-format on
    template <class T> void difference(const Model<T>& model, const T* q_from, const T* q_to, T* v)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v output");
#endif
        difference(model.view(), q_from, q_to, v);
    }

    // clang-format off
    /**
     * @brief Return the norm of the concatenated manifold difference.
     *
     * @math @f$d(q_1,q_2)=\|q_1\ominus q_2\|_2@f$ over the concatenated tangent vector (symmetric for
     * this metric).
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD T distance(const ModelView<T>& model, const T* q_from, const T* q_to)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, q_from, q_to, nullptr,
            nullptr };
        return detail::algorithm_core::distance_configuration(context);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `distance(model.view(), ...)`.
     */
    // clang-format on
    template <class T> T distance(const Model<T>& model, const T* q_from, const T* q_to)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
#endif
        return distance(model.view(), q_from, q_to);
    }

    // clang-format off
    /**
     * @brief Initialize an admissible neutral configuration.
     *
     * Finite scalar position limits use their midpoint; unbounded joints use
     * their identity/zero element.
     *
     * @math For a scalar joint with limits @f$[l,u]@f$: @f$(l+u)/2@f$ if both are finite; @f$0@f$ if
     * zero is allowed; otherwise the nearest finite endpoint.
     * @hint "Neutral" is **not** a standing pose: for a robot with wide limits (a humanoid's
     * hip) the midpoint can be far from the zero posture. Build named poses explicitly.
     */
    // clang-format on
    template <class T> ARTICULUS_HD void neutral(const ModelView<T>& model, T* q)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, nullptr, nullptr, q,
            nullptr };
        detail::algorithm_core::neutral_configuration(context);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `neutral(model.view(), ...)`.
     */
    // clang-format on
    template <class T> void neutral(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        neutral(model.view(), q);
    }

    // clang-format off
    /**
     * @brief Initialize the zero/identity state, ignoring position limits.
     *
     * Group joints use their valid identity representation rather than an
     * all-zero quaternion or group tuple.
     *
     * @math Scalar joints: @f$0@f$; SO(3)/SE(3): quaternion @f$(1,0,0,0)@f$ and zero translation;
     * SE(2): @f$(0,0,0)@f$.
     */
    // clang-format on
    template <class T> ARTICULUS_HD void zero(const ModelView<T>& model, T* q)
    {
        detail::ConfigurationContext<T> context { model, nullptr, nullptr, nullptr, nullptr, q,
            nullptr };
        detail::algorithm_core::zero_configuration(context);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `zero(model.view(), ...)`.
     */
    // clang-format on
    template <class T> void zero(const Model<T>& model, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        zero(model.view(), q);
    }

    // clang-format off
    /**
     * @brief Sample a valid configuration using a caller-supplied generator.
     *
     * @param model Articulated model.
     * @param generator A `std::uniform_random_bit_generator` (e.g. `std::mt19937_64`).
     * @param q Output configuration, length `nq`.
     * @param unbounded_range Half-width of the fallback interval for unbounded Euclidean coordinates.
     *
     * Finite scalar limits are honored. Unbounded Euclidean coordinates use a
     * finite fallback interval controlled by `unbounded_range`; SO(2) angles
     * use their principal interval and SO(3) orientations use unit quaternions.
     *
     * @math Bounded scalars are uniform on @f$[l,u]@f$; unbounded ones uniform on
     * @f$[-r,r]@f$; SO(3) orientations are uniform on the group (a normalized 4-vector of
     * independent normals). The sequence depends only on the generator state, and the batched
     * samplers use the same stream so scalar and SIMD results agree.
     */
    // clang-format on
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

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `random_configuration(model.view(), ...)`.
     */
    // clang-format on
    template <class T, class Generator>
    void random_configuration(
        const Model<T>& model, Generator& generator, T* q, T unbounded_range = T(1))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q output");
#endif
        random_configuration(model.view(), generator, q, unbounded_range);
    }

    // clang-format off
    /**
     * @brief Check finite values, scalar limits, and manifold representation.
     *
     * `tolerance` is absolute and applies to limits and manifold checks.
     *
     * @math Requires all entries finite, each scalar limit satisfied within `tolerance`, principal
     * angles in @f$[-\pi,\pi]@f$, and quaternions of unit norm within `tolerance`.
     * Unlike the algorithms, this predicate always runs (it is not gated by the validation macro).
     */
    // clang-format on
    template <class T>
    bool is_configuration_valid(const ModelView<T>& model, const T* q,
        T tolerance = T(10) * math::constants<T>::sqrt_epsilon)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_nonnegative(tolerance, "configuration validity tolerance");
#endif
        if (model.nq > 0 && q == nullptr) {
            return false;
        }
        return detail::configuration_valid(model, q, tolerance);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `is_configuration_valid(model.view(), ...)`.
     */
    // clang-format on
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
