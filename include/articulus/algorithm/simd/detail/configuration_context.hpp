#pragma once

#include <articulus/algorithm/detail/core/configuration.hpp>
#include <articulus/algorithm/simd/detail/configuration.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width> struct ConfigurationContext
    {
        using value_type = Pack<T, Width>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* q { };
        const T* v { };
        const T* q_from { };
        const T* q_to { };
        T* q_output { };
        T* v_output { };
        int packed_robot { };

        int joint_count() const { return model.num_bodies(); }
        int q_index(int joint) const { return model.q_index()[joint]; }
        value_type sqrt_value(value_type value) const { return math::sqrt(value); }

        void integrate_joint(int joint, value_type dt) const
        {
            const int qi = model.q_index()[joint];
            const int base = packed_robot * Width;
            value_type joint_q[7] { };
            value_type joint_v[6] { };
            value_type joint_q_next[7] { };
            const auto& joint_model = model.joint_models()[joint];
            load_joint(q, qi, workspace.batch_size(), base, joint_q, joint_model.nq());
            load_joint(
                v, model.v_index()[joint], workspace.batch_size(), base, joint_v, joint_model.nv());
            std::visit(
                [&](const auto& value) {
                    articulus::simd::detail::integrate_joint(
                        value, joint_q, joint_v, dt, joint_q_next);
                },
                joint_model.model);
            store_joint(q_output, qi, workspace.batch_size(), base, joint_q_next, joint_model.nq());
        }

        void interpolate_joint(int joint, value_type alpha) const
        {
            const int qi = model.q_index()[joint];
            const int base = packed_robot * Width;
            value_type from[7] { };
            value_type to[7] { };
            value_type tangent[6] { };
            value_type interpolated[7] { };
            const auto& joint_model = model.joint_models()[joint];
            load_joint(q_from, qi, workspace.batch_size(), base, from, joint_model.nq());
            load_joint(q_to, qi, workspace.batch_size(), base, to, joint_model.nq());
            std::visit(
                [&](const auto& value) {
                    articulus::simd::detail::difference_joint(value, from, to, tangent);
                    articulus::simd::detail::integrate_joint(
                        value, from, tangent, alpha, interpolated);
                },
                joint_model.model);
            store_joint(q_output, qi, workspace.batch_size(), base, interpolated, joint_model.nq());
        }

        void difference_joint(int joint) const
        {
            const int qi = model.q_index()[joint];
            const int base = packed_robot * Width;
            value_type from[7] { };
            value_type to[7] { };
            value_type tangent[6] { };
            const auto& joint_model = model.joint_models()[joint];
            load_joint(q_from, qi, workspace.batch_size(), base, from, joint_model.nq());
            load_joint(q_to, qi, workspace.batch_size(), base, to, joint_model.nq());
            std::visit(
                [&](const auto& value) {
                    articulus::simd::detail::difference_joint(value, from, to, tangent);
                },
                joint_model.model);
            store_joint(v_output, model.v_index()[joint], workspace.batch_size(), base, tangent,
                joint_model.nv());
        }

        value_type joint_distance_squared(int joint) const
        {
            const int qi = model.q_index()[joint];
            const int base = packed_robot * Width;
            value_type from[7] { };
            value_type to[7] { };
            value_type tangent[6] { };
            value_type squared_distance { };
            const auto& joint_model = model.joint_models()[joint];
            load_joint(q_from, qi, workspace.batch_size(), base, from, joint_model.nq());
            load_joint(q_to, qi, workspace.batch_size(), base, to, joint_model.nq());
            std::visit(
                [&](const auto& value) {
                    articulus::simd::detail::difference_joint(value, from, to, tangent);
                    for (int coordinate = 0; coordinate < value.nv(); ++coordinate) {
                        squared_distance += tangent[coordinate] * tangent[coordinate];
                    }
                },
                joint_model.model);
            return squared_distance;
        }

        void zero_joint(int joint) const
        {
            const int base = packed_robot * Width;
            value_type output[7] { };
            const auto& joint_model = model.joint_models()[joint];
            std::visit(
                [&](const auto& value) {
                    initialize_joint(value, static_cast<const T*>(nullptr),
                        static_cast<const T*>(nullptr), false, output);
                },
                joint_model.model);
            store_joint(q_output, model.q_index()[joint], workspace.batch_size(), base, output,
                joint_model.nq());
        }

        void neutral_joint(int joint) const
        {
            const int base = packed_robot * Width;
            value_type output[7] { };
            const auto& joint_model = model.joint_models()[joint];
            std::visit(
                [&](const auto& value) {
                    initialize_joint(value, model.lower_q_limits().data() + model.q_index()[joint],
                        model.upper_q_limits().data() + model.q_index()[joint], true, output);
                },
                joint_model.model);
            store_joint(q_output, model.q_index()[joint], workspace.batch_size(), base, output,
                joint_model.nq());
        }
    };

} // namespace articulus::simd::detail
