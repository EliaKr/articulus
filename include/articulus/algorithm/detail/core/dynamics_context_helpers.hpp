#pragma once

// clang-format off
/**
 * @file dynamics_context_helpers.hpp
 * @brief Backend-agnostic `ARTICULUS_HD` helper templates shared across the scalar, SIMD, and
 * CUDA `DynamicsContext` implementations.
 */
// clang-format on

#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/config.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/motion.hpp>

namespace articulus::detail::algorithm_core
{

    template <class Value>
    ARTICULUS_HD inline bool unchecked_factor_joint_matrix(
        const Value* matrix, int dimension, Value* factor)
    {
        return articulus::detail::cholesky_factor(
            matrix, dimension, factor, [](Value value) { return math::sqrt(value); },
            [](Value) { return true; });
    }

    // Factor a 1..6 joint-space inertia block `matrix` (stride 6) with both a subtree tolerance
    // and a relative-to-max-entry tolerance so ill-conditioned blocks fail cleanly.
    template <class T>
    ARTICULUS_HD inline bool checked_factor_joint_matrix(
        const T* matrix, int dimension, T* factor, T subtree_tolerance)
    {
        T scale = T(0);
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                const T entry = matrix[row * 6 + column];
                const T magnitude = entry < T(0) ? -entry : entry;
                if (magnitude > scale) {
                    scale = magnitude;
                }
            }
        }
        const T relative = math::constants<T>::epsilon * scale * T(128);
        const T tolerance = relative > subtree_tolerance ? relative : subtree_tolerance;
        return articulus::detail::cholesky_factor(
            matrix, dimension, factor, [](T value) { return math::sqrt(value); },
            [tolerance](T value) { return value > tolerance; });
    }

    template <class T, int N = 0, class Get, class Set>
    ARTICULUS_HD inline bool unchecked_factor_joint_matrix_in_place(
        int dimension, Get&& get, Set&& set)
    {
        return articulus::detail::cholesky_factor_in_place<N, T>(
            dimension, get, set, [](T value) { return math::sqrt(value); }, [](T) { return true; });
    }

    // In-place checked Cholesky matching checked_factor_joint_matrix (lower triangle of symmetric D
    // is already stored at `get(row, col)` for `col <= row`).
    template <class T, int N = 0, class Get, class Set>
    ARTICULUS_HD inline bool checked_factor_joint_matrix_in_place(
        int runtime_dimension, Get&& get, Set&& set, T subtree_tolerance)
    {
        const int dimension = N > 0 ? N : runtime_dimension;
        T scale = T(0);
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column <= row; ++column) {
                const T entry = get(row, column);
                const T magnitude = entry < T(0) ? -entry : entry;
                if (magnitude > scale) {
                    scale = magnitude;
                }
            }
        }
        const T relative = math::constants<T>::epsilon * scale * T(128);
        const T tolerance = relative > subtree_tolerance ? relative : subtree_tolerance;
        return articulus::detail::cholesky_factor_in_place<N, T>(
            dimension, get, set, [](T value) { return math::sqrt(value); },
            [tolerance](T value) { return value > tolerance; });
    }

    template <class T> ARTICULUS_HD inline bool cluster_pivot_positive(T value)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        return value > T(0);
#else
        (void)value;
        return true;
#endif
    }

    template <bool HasMimic>
    ARTICULUS_HD inline int jacobian_coordinate_of(
        const int* mimic_source, const int* v_index, int body, int column)
    {
        if constexpr (HasMimic) {
            const int source = mimic_source[body];
            if (source >= 0) {
                return v_index[source];
            }
        }
        return v_index[body] + column;
    }

    template <bool HasMimic, class Value, class T>
    ARTICULUS_HD inline Value jacobian_weight_of(
        const int* mimic_source, const T* mimic_multiplier, int body)
    {
        if constexpr (HasMimic) {
            if (mimic_source[body] >= 0) {
                return Value(mimic_multiplier[body]);
            }
        }
        (void)body;
        return Value(T(1));
    }

    template <bool HasMimic, class T, class InputReader>
    ARTICULUS_HD inline SpatialMotion<T> joint_motion_of(
        const ModelView<T>& model, int body, const T* input, InputReader&& read_coord)
    {
        SpatialMotion<T> result;
        if constexpr (HasMimic) {
            const int source = model.mimic_source[body];
            if (source >= 0) {
                return model.joint_subspaces[body * 6]
                    * (model.mimic_multiplier[body] * read_coord(input, model.v_index[source]));
            }
        }
        const int vi = model.v_index[body];
        if (vi >= 0) {
            const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
            for (int column = 0; column < model.joint_nv[body]; ++column) {
                result += subspaces[column] * read_coord(input, vi + column);
            }
        }
        return result;
    }

    template <class T, class InputReader>
    ARTICULUS_HD inline T joint_dynamics_torque_of(const ModelView<T>& model, int body, int column,
        int env, const T* v_input, const T* a_input, InputReader&& read_coord)
    {
        const int vi = model.v_index[body] + column;
        return (a_input != nullptr ? model.joint_armature(vi, env) * read_coord(a_input, vi) : T(0))
            + (v_input != nullptr ? model.joint_passive_torque(vi, env, read_coord(v_input, vi))
                                  : T(0));
    }

    template <class T, class InputReader>
    ARTICULUS_HD inline T joint_dynamics_torque_tangent_of(const ModelView<T>& model, int body,
        int column, int env, const T* dv_input, const T* da_input, T passive_slope,
        InputReader&& read_coord)
    {
        const int vi = model.v_index[body] + column;
        return (da_input != nullptr ? model.joint_armature(vi, env) * read_coord(da_input, vi)
                                    : T(0))
            + (dv_input != nullptr ? passive_slope * read_coord(dv_input, vi) : T(0));
    }

} // namespace articulus::detail::algorithm_core
