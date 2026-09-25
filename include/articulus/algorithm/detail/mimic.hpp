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

    // Algorithms that are not mimic-aware yet must refuse such a model rather
    // than silently treat the dependent joint as fixed.
    template <class T> void require_no_mimic(const ModelView<T>& model, const char* algorithm)
    {
        if (model.nmimic > 0) {
            throw std::logic_error(std::string(algorithm)
                + " does not support mimic joints yet (Model::add_mimic_body)");
        }
    }

    template <class T> void require_no_mimic(const Model<T>& model, const char* algorithm)
    {
        require_no_mimic(model.view(), algorithm);
    }

    // A context opts in with `static constexpr bool has_mimic = true`. The
    // mimic branches then exist only in the instantiation selected by
    // with_mimic_dispatch, so models without mimic joints run code that never
    // tests for them.
    template <class Context, class = void> struct context_supports_mimic : std::false_type
    {
    };

    template <class Context>
    struct context_supports_mimic<Context, std::void_t<decltype(Context::has_mimic)>>
        : std::bool_constant<Context::has_mimic>
    {
    };

    // Chooses the HasMimic instantiation once per call (not per body). `f`
    // receives std::true_type or std::false_type.
    template <class T, class F> void with_mimic_dispatch(const ModelView<T>& model, F&& f)
    {
        if (model.nmimic > 0) {
            f(std::true_type { });
        } else {
            f(std::false_type { });
        }
    }

} // namespace articulus::detail
