#pragma once

// clang-format off
/** @file configuration.hpp @brief Packed CPU SIMD manifold configuration operations. */
// clang-format on

#include <articulus/algorithm/simd/detail/configuration_context.hpp>

namespace articulus::simd
{

    template <class T, int Width = native_width_v<T>>
    void integrate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        T dt, T* q_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_finite(dt, "integration timestep");
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, v, q_next, true);
#endif
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, q, v, nullptr,
                nullptr, q_next, nullptr, packed_robot };
            articulus::detail::algorithm_core::integrate_configuration(context, Pack<T, Width>(dt));
        });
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
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, nullptr, v, packed_robot };
            articulus::detail::algorithm_core::difference_configuration(context);
        });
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
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, q_interpolated, nullptr, packed_robot };
            articulus::detail::algorithm_core::interpolate_configuration(
                context, Pack<T, Width>(alpha));
        });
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
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, nullptr, nullptr, packed_robot };
            Pack<T, Width> value
                = articulus::detail::algorithm_core::distance_configuration(context);
            detail::store_coordinate<T, Width>(
                value, output, 0, workspace.batch_size(), packed_robot * Width);
        });
    }

    template <class T, int Width = native_width_v<T>>
    void zero(const Model<T>& model, Workspace<T, Width>& workspace, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
#endif
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                nullptr, nullptr, q, nullptr, packed_robot };
            articulus::detail::algorithm_core::zero_configuration(context);
        });
        workspace.invalidate_body_state();
    }

    template <class T, int Width = native_width_v<T>>
    void neutral(const Model<T>& model, Workspace<T, Width>& workspace, T* q)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_model_workspace(model, workspace);
        detail::validate_buffers(workspace, q, static_cast<const T*>(nullptr), q, false);
#endif
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                nullptr, nullptr, q, nullptr, packed_robot };
            articulus::detail::algorithm_core::neutral_configuration(context);
        });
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
        // The generator is one stateful object, so robots are sampled serially in
        // order; each joint is sampled into a small stack array and scattered.
        const int batch_size = workspace.batch_size();
        const ModelView<T> model_view = model.view();
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::detail::sample_random_configuration(
                model_view, generator, unbounded_range, [&](int qi, const T* values, int count) {
                    for (int coordinate = 0; coordinate < count; ++coordinate) {
                        q[static_cast<std::size_t>(qi + coordinate) * batch_size + environment]
                            = values[coordinate];
                    }
                });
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
        const int batch_size = workspace.batch_size();
        const ModelView<T> model_view = model.view();
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            const int base = packed_robot * Width;
            for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                const int environment = base + lane;
                output[environment]
                    = articulus::detail::is_configuration_valid_strided(model_view, q + environment,
                          static_cast<std::size_t>(batch_size), tolerance)
                    ? 1
                    : 0;
            }
        });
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

    // `simd::robot_major` runs `integrate`, `difference` and `interpolate` on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // one robot's contiguous row at a time through the scalar maps.
    namespace robot_major
    {

        template <class T, int Width>
        void integrate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, T* q_next)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(dt, "integration timestep");
            detail::validate_model_workspace(model, workspace);
            detail::validate_buffers(workspace, q, v, q_next, true);
#endif
            const ModelView<T> view = model.view();
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            detail::for_each_configuration_robot(workspace, [&](int robot) {
                articulus::integrate(view, q + robot * nq, v + robot * nv, dt, q_next + robot * nq);
            });
            workspace.invalidate_body_state();
        }

        template <class T, int Width>
        void difference(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, T* v)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::validate_model_workspace(model, workspace);
            detail::validate_input_buffers(workspace, q_from, q_to, v,
                static_cast<std::size_t>(model.nv()) * workspace.batch_size());
#endif
            const ModelView<T> view = model.view();
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            detail::for_each_configuration_robot(workspace, [&](int robot) {
                articulus::difference(view, q_from + robot * nq, q_to + robot * nq, v + robot * nv);
            });
        }

        template <class T, int Width>
        void interpolate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, T alpha, T* q_interpolated)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(alpha, "interpolation parameter");
            detail::validate_model_workspace(model, workspace);
            detail::validate_input_buffers(workspace, q_from, q_to, q_interpolated,
                static_cast<std::size_t>(model.nq()) * workspace.batch_size());
#endif
            const ModelView<T> view = model.view();
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            detail::for_each_configuration_robot(workspace, [&](int robot) {
                articulus::interpolate(view, q_from + robot * nq, q_to + robot * nq, alpha,
                    q_interpolated + robot * nq);
            });
            workspace.invalidate_body_state();
        }

    } // namespace robot_major

} // namespace articulus::simd
