#pragma once

#include <articulus/algorithm/detail/core/energy.hpp>

// The tangents of core/energy.hpp.
namespace articulus::detail::algorithm_core {

    // y += g(q) and dy += its tangent along dq.
    template <class Context>
    ARTICULUS_HD void generalized_gravity_jvp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* dq, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        add_world_map_transpose(context, root_acceleration, y);
        add_world_rate_transpose(context, dq, root_acceleration, dy);
    }

    // energy[0] = V(q) and denergy[j] = g(q) . dq_j for j in [0, count). `q_bar_scratch` must be
    // zeroed for this robot prior to calling and has `nv` entries.
    template <class Context>
    ARTICULUS_HD void potential_energy_jvp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* dq, typename Context::scalar_type* energy,
        typename Context::scalar_type* denergy, typename Context::scalar_type* q_bar_scratch,
        int count = 1)
    {
        using scalar_type = typename Context::scalar_type;
        potential_energy(context, root_acceleration, energy, q_bar_scratch);
        if (denergy == nullptr) {
            return;
        }
        const int nv = context.model.nv;
        const int env = context.environment;
        const scalar_type* g = q_bar_scratch + static_cast<std::size_t>(env) * nv;
        for (int j = 0; j < count; ++j) {
            scalar_type acc{};
            if (dq != nullptr) {
                const scalar_type* dq_j
                    = dq + (static_cast<std::size_t>(env) * count + j) * nv;
                for (int k = 0; k < nv; ++k) {
                    acc += g[k] * dq_j[k];
                }
            }
            denergy[static_cast<std::size_t>(env) * count + j] = acc;
        }
    }

    // energy[0] = T(q, v) and denergy[j] = dT/dq . dq_j + dT/dv . dv_j for j in [0, count).
    // `q_bar_scratch` and `v_bar_scratch` must be zeroed for this robot prior to calling.
    template <class Context>
    ARTICULUS_HD void kinetic_energy_jvp(Context& context, const typename Context::scalar_type* v,
        const typename Context::scalar_type* dq, const typename Context::scalar_type* dv,
        typename Context::scalar_type* energy, typename Context::scalar_type* denergy,
        typename Context::scalar_type* q_bar_scratch, typename Context::scalar_type* v_bar_scratch,
        int count = 1)
    {
        using scalar_type = typename Context::scalar_type;
        kinetic_energy(context, v, energy, q_bar_scratch, v_bar_scratch);
        if (denergy == nullptr) {
            return;
        }
        const int nv = context.model.nv;
        const int env = context.environment;
        const scalar_type* q_bar = q_bar_scratch + static_cast<std::size_t>(env) * nv;
        const scalar_type* v_bar = v_bar_scratch + static_cast<std::size_t>(env) * nv;
        for (int j = 0; j < count; ++j) {
            scalar_type acc{};
            const std::size_t base = (static_cast<std::size_t>(env) * count + j) * nv;
            if (dq != nullptr) {
                const scalar_type* dq_j = dq + base;
                for (int k = 0; k < nv; ++k) {
                    acc += q_bar[k] * dq_j[k];
                }
            }
            if (dv != nullptr) {
                const scalar_type* dv_j = dv + base;
                for (int k = 0; k < nv; ++k) {
                    acc += v_bar[k] * dv_j[k];
                }
            }
            denergy[static_cast<std::size_t>(env) * count + j] = acc;
        }
    }

} // namespace articulus::detail::algorithm_core
