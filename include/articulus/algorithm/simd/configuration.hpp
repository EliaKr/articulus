#pragma once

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
        const int batch_size = workspace.batch_size();
        const int first_tail = batch_size - batch_size % Width;
        workspace.parallel_for(first_tail / Width, [&](int packed_robot) {
            detail::ConfigurationContext<T, Width> context { model, workspace, q, v, nullptr,
                nullptr, q_next, nullptr, packed_robot };
            articulus::detail::algorithm_core::integrate_configuration(context, Pack<T, Width>(dt));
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
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, nullptr, v, packed_robot };
            articulus::detail::algorithm_core::difference_configuration(context);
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
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, q_interpolated, nullptr, packed_robot };
            articulus::detail::algorithm_core::interpolate_configuration(
                context, Pack<T, Width>(alpha));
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
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                q_from, q_to, nullptr, nullptr, packed_robot };
            Pack<T, Width> value
                = articulus::detail::algorithm_core::distance_configuration(context);
            value.store(output + packed_robot * Width);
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
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                nullptr, nullptr, q, nullptr, packed_robot };
            articulus::detail::algorithm_core::zero_configuration(context);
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
            detail::ConfigurationContext<T, Width> context { model, workspace, nullptr, nullptr,
                nullptr, nullptr, q, nullptr, packed_robot };
            articulus::detail::algorithm_core::neutral_configuration(context);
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
