#pragma once

#include <articulus/config.hpp>
#include <articulus/model/model.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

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

    // A body's Xup, Xtree g(q), at its own coordinates or (for a mimic body) the implied one. The
    // common URDF joints skip the out-of-line std::visit call; the general visitor stays for the
    // others so that their code does not inflate the hot loops' instruction footprint.
    template <bool HasMimic, class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> joint_transform(
        const ModelView<T>& model, const T* q, int body)
    {
        if constexpr (HasMimic) {
            if (is_mimic(model, body)) {
                T mimic_q[7] { };
                mimic_q[0] = mimic_position(model, body, q);
                return model.joint_models[body].compose_transform(model.Xtree[body], mimic_q);
            }
        }
        const int qi = model.q_index[body];
        if (qi < 0) {
            return model.Xtree[body];
        }
        const auto& joint_model = model.joint_models[body];
        const T* joint_q = q + qi;
        if (std::holds_alternative<RevoluteJoint<T>>(joint_model.model)) {
            return std::get<RevoluteJoint<T>>(joint_model.model)
                .compose(model.Xtree[body], joint_q);
        }
        if (std::holds_alternative<ContinuousRotationJoint<T>>(joint_model.model)) {
            return std::get<ContinuousRotationJoint<T>>(joint_model.model)
                .compose(model.Xtree[body], joint_q);
        }
        if (std::holds_alternative<PrismaticJoint<T>>(joint_model.model)) {
            return SpatialTransform<T>::compose_joint(
                model.Xtree[body], std::get<PrismaticJoint<T>>(joint_model.model).pose(joint_q));
        }
        return joint_model.compose_transform(model.Xtree[body], joint_q);
    }

} // namespace articulus::detail
