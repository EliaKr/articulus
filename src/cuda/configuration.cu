#include <articulus/algorithm/cuda/configuration.hpp>
#include <articulus/algorithm/cuda/configuration_derivatives.hpp>
#include <articulus/algorithm/cuda/configuration_jvp.hpp>
#include <articulus/algorithm/cuda/configuration_vjp.hpp>
#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>

#include "detail/configuration_context.hpp"
#include "detail/launch.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace articulus::cuda
{
    namespace detail
    {

        // Reaches the Batch's private launch caches.
        template <class T> struct ConfigurationAccess
        {
            static int& threads(Batch<T>& batch, int operation)
            {
                return articulus::cuda::detail::BatchAccess::
                    automatic_configuration_derivative_threads_(batch)[operation];
            }
        };

    } // namespace detail

    namespace
    {

        // Only this file's entry points take caller-owned device pointers (q, v,
        // q_next, ...) as separate arguments alongside Batch; every other CUDA entry
        // point (aba.cu, rnea.cu, crba.cu, kinematics.cu, jacobian.cu,
        // center_of_mass.cu, jacobian_time_derivative.cu, derivatives.cu) only ever
        // reads/writes Batch's own internally-allocated storage, which is valid by
        // construction, so there is no caller pointer there to check. That's why the
        // null-checks below are local to this file rather than a gap in the others.
        //
        // Gated by ARTICULUS_ENABLE_RUNTIME_VALIDATION like the rest of the library:
        // off (the default for a release build) this compiles away to nothing, trusting
        // the caller for speed; on, it turns a null/undersized device pointer into a
        // clear exception instead of an out-of-bounds device read/write.
        template <class T>
        void require_device_buffer(const T* pointer, std::size_t count, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (count != 0 && pointer == nullptr) {
                throw std::invalid_argument(std::string("CUDA ") + name + " buffer is null");
            }
#else
            (void)pointer;
            (void)count;
            (void)name;
#endif
        }

        // Coordinates coordinate .. coordinate + n - 1 of robot `environment`'s row of
        // a robot-major configuration array with `nq` values per robot.
        template <class T>
        __device__ void load_configuration(
            const T* source, int coordinate, int nq, int environment, T* destination, int n)
        {
            const T* row = source + static_cast<std::size_t>(environment) * nq + coordinate;
            for (int i = 0; i < n; ++i) {
                destination[i] = row[i];
            }
        }

        template <class T>
        __device__ void store_configuration(
            T* destination, int coordinate, int nq, int environment, const T* source, int n)
        {
            T* row = destination + static_cast<std::size_t>(environment) * nq + coordinate;
            for (int i = 0; i < n; ++i) {
                row[i] = source[i];
            }
        }

        __device__ unsigned long long next_random(unsigned long long& state)
        {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            return state * 2685821657736338717ULL;
        }

        template <class T> __device__ T uniform_random(unsigned long long& state)
        {
            // Use the high bits, which are the best-quality bits for this
            // generator, and map the result into [0, 1).
            constexpr T scale = static_cast<T>(1.0 / 9007199254740992.0);
            return static_cast<T>(next_random(state) >> 11) * scale;
        }

        template <class T> __device__ bool has_lower_configuration_limit(T value)
        {
            return value != -std::numeric_limits<T>::max();
        }

        template <class T> __device__ bool has_upper_configuration_limit(T value)
        {
            return value != std::numeric_limits<T>::max();
        }

        template <class T>
        __device__ T random_coordinate(
            T lower, T upper, T unbounded_range, unsigned long long& state)
        {
            const bool has_lower = has_lower_configuration_limit(lower);
            const bool has_upper = has_upper_configuration_limit(upper);
            const T sampled_lower
                = has_lower ? lower : (has_upper ? upper - unbounded_range : -unbounded_range);
            const T sampled_upper
                = has_upper ? upper : (has_lower ? lower + unbounded_range : unbounded_range);
            return sampled_lower + (sampled_upper - sampled_lower) * uniform_random<T>(state);
        }

        template <class T>
        __device__ T random_principal_angle(T lower, T upper, unsigned long long& state)
        {
            T sampled_lower = -math::constants<T>::pi;
            T sampled_upper = math::constants<T>::pi;
            if (has_lower_configuration_limit(lower)) {
                sampled_lower = sampled_lower > lower ? sampled_lower : lower;
            }
            if (has_upper_configuration_limit(upper)) {
                sampled_upper = sampled_upper < upper ? sampled_upper : upper;
            }
            return sampled_lower + (sampled_upper - sampled_lower) * uniform_random<T>(state);
        }

        template <class T> __device__ void random_quaternion(T* q, unsigned long long& state)
        {
            const T u1 = uniform_random<T>(state);
            const T u2 = uniform_random<T>(state);
            const T u3 = uniform_random<T>(state);
            const T two_pi = T(2) * math::constants<T>::pi;
            const T first_angle = two_pi * u2;
            const T second_angle = two_pi * u3;
            const T first_radius = math::sqrt(T(1) - u1);
            const T second_radius = math::sqrt(u1);
            q[0] = second_radius * math::cos(second_angle);
            q[1] = first_radius * math::sin(first_angle);
            q[2] = first_radius * math::cos(first_angle);
            q[3] = second_radius * math::sin(second_angle);
        }

        template <class T, class Joint>
        __device__ void random_joint_configuration(const Joint&, const T* lower, const T* upper,
            T unbounded_range, unsigned long long& state, T* q)
        {
            if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
                return;
            } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>
                || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
                q[0] = random_principal_angle(lower[0], upper[0], state);
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                random_quaternion(q, state);
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                q[0] = random_principal_angle(lower[0], upper[0], state);
                q[1] = random_coordinate(lower[1], upper[1], unbounded_range, state);
                q[2] = random_coordinate(lower[2], upper[2], unbounded_range, state);
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                random_quaternion(q, state);
                for (int coordinate = 0; coordinate < 3; ++coordinate) {
                    q[coordinate + 4] = random_coordinate(
                        lower[coordinate + 4], upper[coordinate + 4], unbounded_range, state);
                }
            } else {
                for (int coordinate = 0; coordinate < Joint { }.nq(); ++coordinate) {
                    q[coordinate] = random_coordinate(
                        lower[coordinate], upper[coordinate], unbounded_range, state);
                }
            }
        }

        template <class T, class Joint>
        __device__ bool joint_configuration_is_valid(const Joint&, const T* q, T tolerance)
        {
            if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
                return true;
            } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>
                || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
                return q[0] >= -math::constants<T>::pi - tolerance
                    && q[0] <= math::constants<T>::pi + tolerance;
            } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
                const T squared_norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                const T error = squared_norm - T(1);
                return error >= -tolerance && error <= tolerance;
            } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
                return q[0] >= -math::constants<T>::pi - tolerance
                    && q[0] <= math::constants<T>::pi + tolerance;
            } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
                const T squared_norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                const T error = squared_norm - T(1);
                return error >= -tolerance && error <= tolerance;
            } else {
                return true;
            }
        }

        template <class T>
        __global__ void integrate_kernel(
            ModelView<T> model, int batch_size, const T* q, const T* v, T dt, T* q_next)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, q, v, nullptr,
                nullptr, q_next, nullptr };
            articulus::detail::algorithm_core::integrate_configuration(context, dt);
        }

        template <class T>
        __global__ void interpolate_kernel(const ModelView<T> model, int batch_size,
            const T* q_from, const T* q_to, T alpha, T* q_interpolated)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, nullptr,
                nullptr, q_from, q_to, q_interpolated, nullptr };
            articulus::detail::algorithm_core::interpolate_configuration(context, alpha);
        }

        template <class T>
        __global__ void difference_kernel(
            ModelView<T> model, int batch_size, const T* q_from, const T* q_to, T* v)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, nullptr,
                nullptr, q_from, q_to, nullptr, v };
            articulus::detail::algorithm_core::difference_configuration(context);
        }

        template <class T>
        __global__ void distance_kernel(
            ModelView<T> model, int batch_size, const T* q_from, const T* q_to, T* distance)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, nullptr,
                nullptr, q_from, q_to, nullptr, nullptr };
            distance[environment]
                = articulus::detail::algorithm_core::distance_configuration(context);
        }

        template <class T> __global__ void zero_kernel(ModelView<T> model, int batch_size, T* q)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, nullptr,
                nullptr, nullptr, nullptr, q, nullptr };
            articulus::detail::algorithm_core::zero_configuration(context);
        }

        template <class T> __global__ void neutral_kernel(ModelView<T> model, int batch_size, T* q)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            detail::ConfigurationContext<T> context { model, batch_size, environment, nullptr,
                nullptr, nullptr, nullptr, q, nullptr };
            articulus::detail::algorithm_core::neutral_configuration(context);
        }

        template <class T>
        __global__ void random_configuration_kernel(
            ModelView<T> model, int batch_size, std::uint64_t seed, T unbounded_range, T* q)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            unsigned long long state = static_cast<unsigned long long>(seed)
                ^ (0x9E3779B97F4A7C15ULL
                    + static_cast<unsigned long long>(environment) * 0xBF58476D1CE4E5B9ULL);
            if (state == 0) {
                state = 0x94D049BB133111EBULL;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T joint_q[7] { };
                std::visit(
                    [&](const auto& joint) {
                        random_joint_configuration(joint, model.lower_q_limits + qi,
                            model.upper_q_limits + qi, unbounded_range, state, joint_q);
                    },
                    model.joint_models[i].model);
                store_configuration(q, qi, model.nq, environment, joint_q, nq);
            }
        }

        template <class T>
        __global__ void configuration_validity_kernel(
            ModelView<T> model, int batch_size, const T* q, T tolerance, std::uint8_t* output)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            bool valid = true;
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T joint_q[7] { };
                load_configuration(q, qi, model.nq, environment, joint_q, nq);
                for (int coordinate = 0; coordinate < nq; ++coordinate) {
                    const T value = joint_q[coordinate];
                    if (!isfinite(value)
                        || value < model.lower_q_limits[qi + coordinate] - tolerance
                        || value > model.upper_q_limits[qi + coordinate] + tolerance) {
                        valid = false;
                    }
                }
                std::visit(
                    [&](const auto& joint) {
                        valid = valid && joint_configuration_is_valid(joint, joint_q, tolerance);
                    },
                    model.joint_models[i].model);
            }
            output[environment] = valid ? 1 : 0;
        }

        enum ConfigurationDerivativeKernel
        {
            integrate_jvp_kernel_index,
            integrate_vjp_kernel_index,
            integrate_derivatives_kernel_index,
            difference_jvp_kernel_index,
            difference_vjp_kernel_index,
            difference_derivatives_kernel_index,
            interpolate_jvp_kernel_index,
            interpolate_vjp_kernel_index,
            interpolate_derivatives_kernel_index,
        };

        // Robot `robot`'s row of a robot-major array with `dimension` values per robot
        // (null stays null), which the per-robot maps read contiguously.
        template <class P> __device__ P* robot_entry(P* array, int robot, int dimension)
        {
            return array == nullptr ? nullptr : array + static_cast<std::size_t>(robot) * dimension;
        }

        template <class T>
        __global__ void integrate_jvp_kernel(ModelView<T> model, int batch_size, const T* q,
            const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::integrate_jvp(model, robot_entry(q, robot, model.nq),
                robot_entry(v, robot, model.nv), dt, robot_entry(dq, robot, model.nv),
                robot_entry(dv, robot, model.nv), robot_entry(q_next, robot, model.nq),
                robot_entry(dq_next, robot, model.nv));
        }

        template <class T>
        __global__ void integrate_vjp_kernel(ModelView<T> model, int batch_size, const T* v, T dt,
            const T* q_next_bar, T* q_bar, T* v_bar)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::integrate_vjp(model, robot_entry(v, robot, model.nv),
                dt, robot_entry(q_next_bar, robot, model.nv), robot_entry(q_bar, robot, model.nv),
                robot_entry(v_bar, robot, model.nv));
        }

        template <class T>
        __global__ void integrate_derivatives_kernel(
            ModelView<T> model, int batch_size, const T* v, T dt, T* dq_next_dq, T* dq_next_dv)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::integrate_derivatives(model,
                robot_entry(v, robot, model.nv), dt,
                robot_entry(dq_next_dq, robot, model.nv * model.nv),
                robot_entry(dq_next_dv, robot, model.nv * model.nv));
        }

        template <class T>
        __global__ void difference_jvp_kernel(ModelView<T> model, int batch_size, const T* q_from,
            const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::difference_jvp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq),
                robot_entry(dq_from, robot, model.nv), robot_entry(dq_to, robot, model.nv),
                robot_entry(v, robot, model.nv), robot_entry(dv, robot, model.nv));
        }

        template <class T>
        __global__ void difference_vjp_kernel(ModelView<T> model, int batch_size, const T* q_from,
            const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::difference_vjp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq),
                robot_entry(v_bar, robot, model.nv), robot_entry(q_from_bar, robot, model.nv),
                robot_entry(q_to_bar, robot, model.nv));
        }

        template <class T>
        __global__ void difference_derivatives_kernel(ModelView<T> model, int batch_size,
            const T* q_from, const T* q_to, T* dv_dq_from, T* dv_dq_to)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::difference_derivatives(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq),
                robot_entry(dv_dq_from, robot, model.nv * model.nv),
                robot_entry(dv_dq_to, robot, model.nv * model.nv));
        }

        template <class T>
        __global__ void interpolate_jvp_kernel(ModelView<T> model, int batch_size, const T* q_from,
            const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::interpolate_jvp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq), alpha,
                robot_entry(dq_from, robot, model.nv), robot_entry(dq_to, robot, model.nv), dalpha,
                robot_entry(q, robot, model.nq), robot_entry(dq, robot, model.nv));
        }

        template <class T>
        __global__ void integrate_jvp_group_kernel(ModelView<T> model, int batch_size, int count,
            const T* q, const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= batch_size * count) {
                return;
            }
            const int robot = row / count;
            const int tangent = row % count;
            articulus::detail::algorithm_core::integrate_jvp(model, robot_entry(q, robot, model.nq),
                robot_entry(v, robot, model.nv), dt, robot_entry(dq, row, model.nv),
                robot_entry(dv, row, model.nv),
                tangent == 0 ? robot_entry(q_next, robot, model.nq) : static_cast<T*>(nullptr),
                robot_entry(dq_next, row, model.nv));
        }

        template <class T>
        __global__ void difference_jvp_group_kernel(ModelView<T> model, int batch_size, int count,
            const T* q_from, const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= batch_size * count) {
                return;
            }
            const int robot = row / count;
            const int tangent = row % count;
            articulus::detail::algorithm_core::difference_jvp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq),
                robot_entry(dq_from, row, model.nv), robot_entry(dq_to, row, model.nv),
                tangent == 0 ? robot_entry(v, robot, model.nv) : static_cast<T*>(nullptr),
                robot_entry(dv, row, model.nv));
        }

        template <class T>
        __global__ void interpolate_jvp_group_kernel(ModelView<T> model, int batch_size, int count,
            const T* q_from, const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha,
            T* q, T* dq)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= batch_size * count) {
                return;
            }
            const int robot = row / count;
            const int tangent = row % count;
            articulus::detail::algorithm_core::interpolate_jvp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq), alpha,
                robot_entry(dq_from, row, model.nv), robot_entry(dq_to, row, model.nv), dalpha,
                tangent == 0 ? robot_entry(q, robot, model.nq) : static_cast<T*>(nullptr),
                robot_entry(dq, row, model.nv));
        }

        template <class T>
        __global__ void interpolate_vjp_kernel(ModelView<T> model, int batch_size, const T* q_from,
            const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::interpolate_vjp(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq), alpha,
                robot_entry(q_bar, robot, model.nv), robot_entry(q_from_bar, robot, model.nv),
                robot_entry(q_to_bar, robot, model.nv), robot_entry(alpha_bar, robot, 1));
        }

        template <class T>
        __global__ void interpolate_derivatives_kernel(ModelView<T> model, int batch_size,
            const T* q_from, const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            articulus::detail::algorithm_core::interpolate_derivatives(model,
                robot_entry(q_from, robot, model.nq), robot_entry(q_to, robot, model.nq), alpha,
                robot_entry(dq_dq_from, robot, model.nv * model.nv),
                robot_entry(dq_dq_to, robot, model.nv * model.nv),
                robot_entry(dq_dalpha, robot, model.nv));
        }

        // Launches a configuration derivative kernel on the batch, with its cached
        // block size.
        template <class T, class Kernel, class... Args>
        void launch_configuration_derivative(Batch<T>& batch, Kernel kernel, int operation,
            cudaStream_t stream, const char* error_message, Args&&... args)
        {
            if (batch.batch_size() == 0) {
                return;
            }
            detail::launch_kernel(batch, kernel,
                detail::ConfigurationAccess<T>::threads(batch, operation), stream, error_message,
                std::forward<Args>(args)...);
        }

    } // namespace

    template <class T>
    void integrate(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        T* q_next, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite(dt, "integration timestep");
        require_device_buffer(q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q input");
        require_device_buffer(v, static_cast<std::size_t>(view.nv) * batch.batch_size(), "v input");
        require_device_buffer(
            q_next, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, integrate_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_integrate_threads_(batch),
            stream, "integrate kernel launch", view, batch.batch_size(), q, v, dt, q_next);
    }

    template <class T>
    void interpolate(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from, const T* q_to,
        T alpha, T* q_interpolated, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite(alpha, "interpolation parameter");
        require_device_buffer(
            q_from, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_from input");
        require_device_buffer(
            q_to, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_to input");
        require_device_buffer(q_interpolated,
            static_cast<std::size_t>(view.nq) * batch.batch_size(), "interpolation output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, interpolate_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_interpolate_threads_(
                batch),
            stream, "interpolate kernel launch", view, batch.batch_size(), q_from, q_to, alpha,
            q_interpolated);
    }

    template <class T>
    void difference(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from, const T* q_to,
        T* v, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        require_device_buffer(
            q_from, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_from input");
        require_device_buffer(
            q_to, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_to input");
        require_device_buffer(
            v, static_cast<std::size_t>(view.nv) * batch.batch_size(), "difference output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, difference_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_difference_threads_(
                batch),
            stream, "difference kernel launch", view, batch.batch_size(), q_from, q_to, v);
    }

    template <class T>
    void distance(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from, const T* q_to,
        T* output, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        require_device_buffer(
            q_from, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_from input");
        require_device_buffer(
            q_to, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q_to input");
        require_device_buffer(
            output, static_cast<std::size_t>(batch.batch_size()), "distance output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, distance_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_distance_threads_(batch),
            stream, "distance kernel launch", view, batch.batch_size(), q_from, q_to, output);
    }

    template <class T>
    void zero(const DeviceModel<T>& model, Batch<T>& batch, T* q, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        require_device_buffer(
            q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, zero_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_zero_threads_(batch),
            stream, "zero configuration kernel launch", view, batch.batch_size(), q);
    }

    template <class T>
    void neutral(const DeviceModel<T>& model, Batch<T>& batch, T* q, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        require_device_buffer(
            q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, neutral_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_neutral_threads_(batch),
            stream, "neutral configuration kernel launch", view, batch.batch_size(), q);
    }

    template <class T>
    void random_configuration(const DeviceModel<T>& model, Batch<T>& batch, std::uint64_t seed,
        T* q, T unbounded_range, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite_positive(unbounded_range, "unbounded random range");
        require_device_buffer(
            q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, random_configuration_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_random_threads_(batch),
            stream, "random configuration kernel launch", view, batch.batch_size(), seed,
            unbounded_range, q);
    }

    template <class T>
    void is_configuration_valid(const DeviceModel<T>& model, Batch<T>& batch, const T* q,
        T tolerance, std::uint8_t* output, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite_nonnegative(
            tolerance, "configuration validity tolerance");
        require_device_buffer(q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q input");
        require_device_buffer(
            output, static_cast<std::size_t>(batch.batch_size()), "configuration validity output");
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        detail::launch_kernel(batch, configuration_validity_kernel<T>,
            articulus::cuda::detail::BatchAccess::automatic_configuration_valid_threads_(batch),
            stream, "configuration validity kernel launch", view, batch.batch_size(), q, tolerance,
            output);
    }

    template <class T>
    void integrate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const T* dq, const T* dv, T* q_next, T* dq_next, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite(dt, "integration timestep");
        if (q_next != nullptr) {
            require_device_buffer(q, nq, "q input");
        }
        require_device_buffer(v, nv, "v input");
        require_device_buffer(dq_next, nv, "dq output");
#else
        (void)nq;
        (void)nv;
#endif
        launch_configuration_derivative(batch, integrate_jvp_kernel<T>, integrate_jvp_kernel_index,
            stream, "integrate tangent kernel launch", view, batch.batch_size(), q, v, dt, dq, dv,
            q_next, dq_next);
    }

    template <class T>
    void integrate_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const T* q_next_bar, T* q_bar, T* v_bar, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        articulus::detail::require_finite(dt, "integration timestep");
        require_device_buffer(q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q input");
        require_device_buffer(v, nv, "v input");
        require_device_buffer(q_bar, nv, "q_bar output");
        require_device_buffer(v_bar, nv, "v_bar output");
#else
        (void)q;
#endif
        launch_configuration_derivative(batch, integrate_vjp_kernel<T>, integrate_vjp_kernel_index,
            stream, "integrate cotangent kernel launch", view, batch.batch_size(), v, dt,
            q_next_bar, q_bar, v_bar);
    }

    template <class T>
    void integrate_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v,
        T dt, T* dq_next_dq, T* dq_next_dv, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t dense = static_cast<std::size_t>(view.nv) * view.nv * batch.batch_size();
        batch.validate_model(model);
        articulus::detail::require_finite(dt, "integration timestep");
        require_device_buffer(q, static_cast<std::size_t>(view.nq) * batch.batch_size(), "q input");
        require_device_buffer(v, static_cast<std::size_t>(view.nv) * batch.batch_size(), "v input");
        require_device_buffer(dq_next_dq, dense, "dq_next_dq output");
        require_device_buffer(dq_next_dv, dense, "dq_next_dv output");
#else
        (void)q;
#endif
        launch_configuration_derivative(batch, integrate_derivatives_kernel<T>,
            integrate_derivatives_kernel_index, stream, "integrate derivatives kernel launch", view,
            batch.batch_size(), v, dt, dq_next_dq, dq_next_dv);
    }

    template <class T>
    void difference_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
        batch.validate_model(model);
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dv, nv, "dv output");
#endif
        launch_configuration_derivative(batch, difference_jvp_kernel<T>,
            difference_jvp_kernel_index, stream, "difference tangent kernel launch", view,
            batch.batch_size(), q_from, q_to, dq_from, dq_to, v, dv);
    }

    template <class T>
    void difference_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
        batch.validate_model(model);
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(q_from_bar, nv, "q_from_bar output");
        require_device_buffer(q_to_bar, nv, "q_to_bar output");
#endif
        launch_configuration_derivative(batch, difference_vjp_kernel<T>,
            difference_vjp_kernel_index, stream, "difference cotangent kernel launch", view,
            batch.batch_size(), q_from, q_to, v_bar, q_from_bar, q_to_bar);
    }

    template <class T>
    void difference_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T* dv_dq_from, T* dv_dq_to, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t dense = static_cast<std::size_t>(view.nv) * view.nv * batch.batch_size();
        batch.validate_model(model);
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dv_dq_from, dense, "dv_dq_from output");
        require_device_buffer(dv_dq_to, dense, "dv_dq_to output");
#endif
        launch_configuration_derivative(batch, difference_derivatives_kernel<T>,
            difference_derivatives_kernel_index, stream, "difference derivatives kernel launch",
            view, batch.batch_size(), q_from, q_to, dv_dq_from, dv_dq_to);
    }

    template <class T>
    void interpolate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq,
        cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
        batch.validate_model(model);
        articulus::detail::require_finite(alpha, "interpolation parameter");
        articulus::detail::require_finite(dalpha, "interpolation parameter tangent");
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dq, nv, "dq output");
#endif
        launch_configuration_derivative(batch, interpolate_jvp_kernel<T>,
            interpolate_jvp_kernel_index, stream, "interpolate tangent kernel launch", view,
            batch.batch_size(), q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq);
    }

    template <class T>
    void interpolate_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar,
        cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t nv = static_cast<std::size_t>(view.nv) * batch.batch_size();
        batch.validate_model(model);
        articulus::detail::require_finite(alpha, "interpolation parameter");
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(q_from_bar, nv, "q_from_bar output");
        require_device_buffer(q_to_bar, nv, "q_to_bar output");
        require_device_buffer(
            alpha_bar, static_cast<std::size_t>(batch.batch_size()), "alpha_bar output");
#endif
        launch_configuration_derivative(batch, interpolate_vjp_kernel<T>,
            interpolate_vjp_kernel_index, stream, "interpolate cotangent kernel launch", view,
            batch.batch_size(), q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, alpha_bar);
    }

    template <class T>
    void interpolate_derivatives(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha, cudaStream_t stream)
    {
        const ModelView<T> view = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * batch.batch_size();
        const std::size_t dense = static_cast<std::size_t>(view.nv) * view.nv * batch.batch_size();
        batch.validate_model(model);
        articulus::detail::require_finite(alpha, "interpolation parameter");
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dq_dq_from, dense, "dq_dq_from output");
        require_device_buffer(dq_dq_to, dense, "dq_dq_to output");
        require_device_buffer(
            dq_dalpha, static_cast<std::size_t>(view.nv) * batch.batch_size(), "dq_dalpha output");
#endif
        launch_configuration_derivative(batch, interpolate_derivatives_kernel<T>,
            interpolate_derivatives_kernel_index, stream, "interpolate derivatives kernel launch",
            view, batch.batch_size(), q_from, q_to, alpha, dq_dq_from, dq_dq_to, dq_dalpha);
    }

    template <class T>
    void integrate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q, const T* v, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* dq_next, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "integrate_jvp");
        const ModelView<T> view = model.view();
        const int robots = batch.batch_size();
        const int count = tangents.count;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * robots;
        const std::size_t nv = static_cast<std::size_t>(view.nv) * robots;
        batch.validate_model(model);
        articulus::detail::require_finite(dt, "integration timestep");
        if (q_next != nullptr) {
            require_device_buffer(q, nq, "q input");
        }
        require_device_buffer(v, nv, "v input");
        require_device_buffer(dq_next, nv * static_cast<std::size_t>(count), "dq output");
#endif
        if (robots == 0) {
            return;
        }
        constexpr int block = 128;
        const int total = robots * count;
        const unsigned blocks = static_cast<unsigned>((total + block - 1) / block);
        integrate_jvp_group_kernel<T><<<blocks, block, 0, stream>>>(
            view, robots, count, q, v, dt, tangents.dq, tangents.dv, q_next, dq_next);
        detail::check(cudaGetLastError(), "integrate tangent group kernel launch");
    }

    template <class T>
    void difference_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, const TangentGroup<T>& tangents, T* v, T* dv, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "difference_jvp");
        const ModelView<T> view = model.view();
        const int robots = batch.batch_size();
        const int count = tangents.count;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * robots;
        const std::size_t nv = static_cast<std::size_t>(view.nv) * robots;
        batch.validate_model(model);
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dv, nv * static_cast<std::size_t>(count), "dv output");
#endif
        if (robots == 0) {
            return;
        }
        constexpr int block = 128;
        const int total = robots * count;
        const unsigned blocks = static_cast<unsigned>((total + block - 1) / block);
        difference_jvp_group_kernel<T><<<blocks, block, 0, stream>>>(
            view, robots, count, q_from, q_to, tangents.dq_from, tangents.dq_to, v, dv);
        detail::check(cudaGetLastError(), "difference tangent group kernel launch");
    }

    template <class T>
    void interpolate_jvp(const DeviceModel<T>& model, Batch<T>& batch, const T* q_from,
        const T* q_to, T alpha, const TangentGroup<T>& tangents, T* q, T* dq, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "interpolate_jvp");
        const ModelView<T> view = model.view();
        const int robots = batch.batch_size();
        const int count = tangents.count;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t nq = static_cast<std::size_t>(view.nq) * robots;
        const std::size_t nv = static_cast<std::size_t>(view.nv) * robots;
        batch.validate_model(model);
        articulus::detail::require_finite(alpha, "interpolation parameter");
        articulus::detail::require_finite(tangents.dalpha, "interpolation parameter tangent");
        require_device_buffer(q_from, nq, "q_from input");
        require_device_buffer(q_to, nq, "q_to input");
        require_device_buffer(dq, nv * static_cast<std::size_t>(count), "dq output");
#endif
        if (robots == 0) {
            return;
        }
        constexpr int block = 128;
        const int total = robots * count;
        const unsigned blocks = static_cast<unsigned>((total + block - 1) / block);
        interpolate_jvp_group_kernel<T><<<blocks, block, 0, stream>>>(view, robots, count, q_from,
            q_to, alpha, tangents.dq_from, tangents.dq_to, tangents.dalpha, q, dq);
        detail::check(cudaGetLastError(), "interpolate tangent group kernel launch");
    }

    template void integrate<float>(const DeviceModel<float>&, Batch<float>&, const float*,
        const float*, float, float*, cudaStream_t);
    template void integrate<double>(const DeviceModel<double>&, Batch<double>&, const double*,
        const double*, double, double*, cudaStream_t);
    template void interpolate<float>(const DeviceModel<float>&, Batch<float>&, const float*,
        const float*, float, float*, cudaStream_t);
    template void interpolate<double>(const DeviceModel<double>&, Batch<double>&, const double*,
        const double*, double, double*, cudaStream_t);
    template void difference<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    template void difference<double>(const DeviceModel<double>&, Batch<double>&, const double*,
        const double*, double*, cudaStream_t);
    template void distance<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    template void distance<double>(const DeviceModel<double>&, Batch<double>&, const double*,
        const double*, double*, cudaStream_t);
    template void zero<float>(const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void zero<double>(const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void neutral<float>(const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void neutral<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void random_configuration<float>(
        const DeviceModel<float>&, Batch<float>&, std::uint64_t, float*, float, cudaStream_t);
    template void random_configuration<double>(
        const DeviceModel<double>&, Batch<double>&, std::uint64_t, double*, double, cudaStream_t);
    template void is_configuration_valid<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float, std::uint8_t*, cudaStream_t);
    template void is_configuration_valid<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, double, std::uint8_t*, cudaStream_t);

#define ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_INSTANTIATE(T)                                    \
    template void integrate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T,        \
        const T*, const T*, T*, T*, cudaStream_t);                                                 \
    template void integrate_vjp<T>(                                                                \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, const T*, T*, T*, cudaStream_t);  \
    template void integrate_derivatives<T>(                                                        \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, T*, cudaStream_t);            \
    template void difference_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,          \
        const T*, const T*, T*, T*, cudaStream_t);                                                 \
    template void difference_vjp<T>(                                                               \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, const T*, T*, T*, cudaStream_t);     \
    template void difference_derivatives<T>(                                                       \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T*, T*, cudaStream_t);               \
    template void interpolate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T,      \
        const T*, const T*, T, T*, T*, cudaStream_t);                                              \
    template void interpolate_vjp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T,      \
        const T*, T*, T*, T*, cudaStream_t);                                                       \
    template void interpolate_derivatives<T>(                                                      \
        const DeviceModel<T>&, Batch<T>&, const T*, const T*, T, T*, T*, T*, cudaStream_t);        \
    template void integrate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T,        \
        const TangentGroup<T>&, T*, T*, cudaStream_t);                                             \
    template void difference_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*,          \
        const TangentGroup<T>&, T*, T*, cudaStream_t);                                             \
    template void interpolate_jvp<T>(const DeviceModel<T>&, Batch<T>&, const T*, const T*, T,      \
        const TangentGroup<T>&, T*, T*, cudaStream_t);
    ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_INSTANTIATE(float)
    ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_INSTANTIATE(double)
#undef ARTICULUS_CUDA_CONFIGURATION_DERIVATIVES_INSTANTIATE

} // namespace articulus::cuda
