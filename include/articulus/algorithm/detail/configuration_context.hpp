#pragma once

#include <articulus/algorithm/detail/core/configuration.hpp>
#include <articulus/algorithm/workspace.hpp>

#include <limits>

namespace articulus::detail
{

    template <class T> struct ConfigurationContext
    {
        using value_type = T;

        ModelView<T> model;
        const T* q { };
        const T* v { };
        const T* q_from { };
        const T* q_to { };
        T* q_output { };
        T* v_output { };

        ARTICULUS_HD int joint_count() const { return model.njoints; }
        ARTICULUS_HD int q_index(int joint) const { return model.q_index[joint]; }
        ARTICULUS_HD T sqrt_value(T value) const { return math::sqrt(value); }

        ARTICULUS_HD void integrate_joint(int joint, T dt) const
        {
            const int qi = model.q_index[joint];
            T joint_q[7] { };
            T joint_v[6] { };
            T joint_q_next[7] { };
            load_configuration(q, qi, model.joint_nq[joint], joint_q);
            load_tangent(v, model.v_index[joint], model.joint_nv[joint], joint_v);
            model.joint_models[joint].integrate(joint_q, joint_v, dt, joint_q_next);
            store_configuration(q_output, qi, model.joint_nq[joint], joint_q_next);
        }

        ARTICULUS_HD void interpolate_joint(int joint, T alpha) const
        {
            const int qi = model.q_index[joint];
            T from[7] { };
            T to[7] { };
            T tangent[6] { };
            T interpolated[7] { };
            load_configuration(q_from, qi, model.joint_nq[joint], from);
            load_configuration(q_to, qi, model.joint_nq[joint], to);
            model.joint_models[joint].difference(from, to, tangent);
            model.joint_models[joint].integrate(from, tangent, alpha, interpolated);
            store_configuration(q_output, qi, model.joint_nq[joint], interpolated);
        }

        ARTICULUS_HD void difference_joint(int joint) const
        {
            const int qi = model.q_index[joint];
            T from[7] { };
            T to[7] { };
            T tangent[6] { };
            load_configuration(q_from, qi, model.joint_nq[joint], from);
            load_configuration(q_to, qi, model.joint_nq[joint], to);
            model.joint_models[joint].difference(from, to, tangent);
            store_tangent(v_output, model.v_index[joint], model.joint_nv[joint], tangent);
        }

        ARTICULUS_HD T joint_distance_squared(int joint) const
        {
            const int qi = model.q_index[joint];
            T from[7] { };
            T to[7] { };
            T tangent[6] { };
            T squared_distance { };
            load_configuration(q_from, qi, model.joint_nq[joint], from);
            load_configuration(q_to, qi, model.joint_nq[joint], to);
            model.joint_models[joint].difference(from, to, tangent);
            for (int coordinate = 0; coordinate < model.joint_nv[joint]; ++coordinate) {
                squared_distance += tangent[coordinate] * tangent[coordinate];
            }
            return squared_distance;
        }

        ARTICULUS_HD void zero_joint(int joint) const
        {
            T joint_q[7] { };
            model.joint_models[joint].neutral_configuration(joint_q);
            store_configuration(q_output, model.q_index[joint], model.joint_nq[joint], joint_q);
        }

        ARTICULUS_HD void neutral_joint(int joint) const
        {
            const int qi = model.q_index[joint];
            T joint_q[7] { };
            model.joint_models[joint].neutral_configuration(joint_q);
            if (model.joint_nq[joint] == 1) {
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
            store_configuration(q_output, qi, model.joint_nq[joint], joint_q);
        }

    private:
        ARTICULUS_HD void load_configuration(
            const T* source, int coordinate, int count, T* destination) const
        {
            for (int i = 0; i < count; ++i) {
                destination[i] = source[coordinate + i];
            }
        }

        ARTICULUS_HD void load_tangent(
            const T* source, int coordinate, int count, T* destination) const
        {
            for (int i = 0; i < count; ++i) {
                destination[i] = source[coordinate + i];
            }
        }

        ARTICULUS_HD void store_configuration(
            T* destination, int coordinate, int count, const T* source) const
        {
            for (int i = 0; i < count; ++i) {
                destination[coordinate + i] = source[i];
            }
        }

        ARTICULUS_HD void store_tangent(
            T* destination, int coordinate, int count, const T* source) const
        {
            for (int i = 0; i < count; ++i) {
                destination[coordinate + i] = source[i];
            }
        }
    };

} // namespace articulus::detail
