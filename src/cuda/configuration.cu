#include <articulus/algorithm/cuda/configuration.hpp>

#include "detail/launch.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace articulus::cuda
{
    namespace
    {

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

        template <class T>
        __device__ void load_configuration(
            const T* source, int coordinate, int batch_size, int environment, T* destination, int n)
        {
            for (int i = 0; i < n; ++i) {
                destination[i] = source[(coordinate + i) * batch_size + environment];
            }
        }

        template <class T>
        __device__ void store_configuration(
            T* destination, int coordinate, int batch_size, int environment, const T* source, int n)
        {
            for (int i = 0; i < n; ++i) {
                destination[(coordinate + i) * batch_size + environment] = source[i];
            }
        }

        template <class T>
        __device__ void store_tangent(
            T* destination, int coordinate, int batch_size, int environment, const T* source, int n)
        {
            for (int i = 0; i < n; ++i) {
                destination[(coordinate + i) * batch_size + environment] = source[i];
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
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T joint_q[7] { };
                T joint_v[6] { };
                T joint_q_next[7] { };
                load_configuration(q, qi, batch_size, environment, joint_q, nq);
                load_configuration(
                    v, model.v_index[i], batch_size, environment, joint_v, model.joint_nv[i]);
                model.joint_models[i].integrate(joint_q, joint_v, dt, joint_q_next);
                store_configuration(q_next, qi, batch_size, environment, joint_q_next, nq);
            }
        }

        template <class T>
        __global__ void interpolate_kernel(const ModelView<T> model, int batch_size,
            const T* q_from, const T* q_to, T alpha, T* q_interpolated)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T from[7] { };
                T to[7] { };
                T tangent[6] { };
                T interpolated[7] { };
                load_configuration(q_from, qi, batch_size, environment, from, nq);
                load_configuration(q_to, qi, batch_size, environment, to, nq);
                model.joint_models[i].difference(from, to, tangent);
                model.joint_models[i].integrate(from, tangent, alpha, interpolated);
                store_configuration(q_interpolated, qi, batch_size, environment, interpolated, nq);
            }
        }

        template <class T>
        __global__ void difference_kernel(
            ModelView<T> model, int batch_size, const T* q_from, const T* q_to, T* v)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                const int nv = model.joint_nv[i];
                T from[7] { };
                T to[7] { };
                T tangent[6] { };
                load_configuration(q_from, qi, batch_size, environment, from, nq);
                load_configuration(q_to, qi, batch_size, environment, to, nq);
                model.joint_models[i].difference(from, to, tangent);
                store_tangent(v, model.v_index[i], batch_size, environment, tangent, nv);
            }
        }

        template <class T>
        __global__ void distance_kernel(
            ModelView<T> model, int batch_size, const T* q_from, const T* q_to, T* distance)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            T squared_distance { };
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                const int nv = model.joint_nv[i];
                T from[7] { };
                T to[7] { };
                T tangent[6] { };
                load_configuration(q_from, qi, batch_size, environment, from, nq);
                load_configuration(q_to, qi, batch_size, environment, to, nq);
                model.joint_models[i].difference(from, to, tangent);
                for (int coordinate = 0; coordinate < nv; ++coordinate) {
                    squared_distance += tangent[coordinate] * tangent[coordinate];
                }
            }
            distance[environment] = math::sqrt(squared_distance);
        }

        template <class T> __global__ void zero_kernel(ModelView<T> model, int batch_size, T* q)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T joint_q[7] { };
                model.joint_models[i].neutral_configuration(joint_q);
                store_configuration(q, qi, batch_size, environment, joint_q, nq);
            }
        }

        template <class T> __global__ void neutral_kernel(ModelView<T> model, int batch_size, T* q)
        {
            const int environment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (environment >= batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                if (qi < 0) {
                    continue;
                }
                const int nq = model.joint_nq[i];
                T joint_q[7] { };
                model.joint_models[i].neutral_configuration(joint_q);
                if (nq == 1) {
                    const T unbounded = std::numeric_limits<T>::max();
                    const T lower = model.lower_q_limits[qi];
                    const T upper = model.upper_q_limits[qi];
                    const bool has_lower = lower != -unbounded;
                    const bool has_upper = upper != unbounded;
                    if (has_lower && has_upper) {
                        joint_q[0] = lower * T(0.5) + upper * T(0.5);
                    } else if ((!has_lower || lower <= T(0)) && (!has_upper || T(0) <= upper)) {
                        joint_q[0] = T(0);
                    } else {
                        joint_q[0] = has_lower ? lower : upper;
                    }
                }
                store_configuration(q, qi, batch_size, environment, joint_q, nq);
            }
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
                store_configuration(q, qi, batch_size, environment, joint_q, nq);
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
                load_configuration(q, qi, batch_size, environment, joint_q, nq);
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

        template <class T, class Kernel>
        int configuration_block_size(Batch<T>& batch, int& cached, Kernel kernel)
        {
            int block_size = batch.launch_config().threads_per_block;
            if (block_size == LaunchConfig::automatic) {
                if (cached == 0) {
                    cached = detail::automatic_threads_per_block(kernel, batch.batch_size());
                }
                block_size = cached;
            }
            return block_size;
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_integrate_threads_, integrate_kernel<T>);
        integrate_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0,
            stream>>>(view, batch.batch_size(), q, v, dt, q_next);
        detail::check(cudaGetLastError(), "integrate kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_interpolate_threads_, interpolate_kernel<T>);
        interpolate_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0,
            stream>>>(view, batch.batch_size(), q_from, q_to, alpha, q_interpolated);
        detail::check(cudaGetLastError(), "interpolate kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_difference_threads_, difference_kernel<T>);
        difference_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0,
            stream>>>(view, batch.batch_size(), q_from, q_to, v);
        detail::check(cudaGetLastError(), "difference kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_distance_threads_, distance_kernel<T>);
        distance_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0,
            stream>>>(view, batch.batch_size(), q_from, q_to, output);
        detail::check(cudaGetLastError(), "distance kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_zero_threads_, zero_kernel<T>);
        zero_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0, stream>>>(
            view, batch.batch_size(), q);
        detail::check(cudaGetLastError(), "zero configuration kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_neutral_threads_, neutral_kernel<T>);
        neutral_kernel<<<detail::blocks_for(batch.batch_size(), block_size), block_size, 0,
            stream>>>(view, batch.batch_size(), q);
        detail::check(cudaGetLastError(), "neutral configuration kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_random_threads_, random_configuration_kernel<T>);
        random_configuration_kernel<<<detail::blocks_for(batch.batch_size(), block_size),
            block_size, 0, stream>>>(view, batch.batch_size(), seed, unbounded_range, q);
        detail::check(cudaGetLastError(), "random configuration kernel launch");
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
        const int block_size = configuration_block_size(
            batch, batch.automatic_configuration_valid_threads_, configuration_validity_kernel<T>);
        configuration_validity_kernel<<<detail::blocks_for(batch.batch_size(), block_size),
            block_size, 0, stream>>>(view, batch.batch_size(), q, tolerance, output);
        detail::check(cudaGetLastError(), "configuration validity kernel launch");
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

} // namespace articulus::cuda
