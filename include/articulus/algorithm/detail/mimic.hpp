#pragma once

#include <articulus/config.hpp>
#include <articulus/model/model.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace articulus::detail
{

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE bool is_mimic(const ModelView<T>& model, int body)
    {
        return model.nmimic > 0 && model.mimic_source[body] >= 0;
    }

    // q_body = multiplier * q_source + offset, read from the public q layout.
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE T mimic_position(
        const ModelView<T>& model, int body, const T* q)
    {
        return model.mimic_multiplier[body] * q[model.q_index[model.mimic_source[body]]]
            + model.mimic_offset[body];
    }

    // qdot_body = multiplier * qdot_source; the same map applies to accelerations.
    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE T mimic_rate(
        const ModelView<T>& model, int body, const T* rate)
    {
        return model.mimic_multiplier[body] * rate[model.v_index[model.mimic_source[body]]];
    }

    // A context opts in with `static constexpr bool has_mimic = true`. Backends select the
    // instantiation once per call (`_impl<HasMimic>` functions and a `nmimic > 0` test), so
    // models without mimic joints run code that never tests for them; the CUDA kernels shared
    // by both kinds of model instead test `model.nmimic` at run time (uniform across a warp).
    template <class Context, class = void> struct context_supports_mimic : std::false_type
    {
    };

    template <class Context>
    struct context_supports_mimic<Context, std::void_t<decltype(Context::has_mimic)>>
        : std::bool_constant<Context::has_mimic>
    {
    };

    // Contexts that accumulate CRBA pairs onto mapped public coordinates
    // (`static constexpr bool maps_pairs = true`, see core/crba.hpp crba_world).
    template <class Context, class = void> struct context_maps_pairs : std::false_type
    {
    };

    template <class Context>
    struct context_maps_pairs<Context, std::void_t<decltype(Context::maps_pairs)>>
        : std::bool_constant<Context::maps_pairs>
    {
    };

} // namespace articulus::detail
