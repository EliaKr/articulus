#pragma once

#include <articulus/articulus.hpp>

#include <cmath>
#include <string>

namespace articulus::benchmarks
{

    template <class T> Model<T> make_chain_model()
    {
        Model<T> model;
        model.add_root();
        for (int body = 0; body < 7; ++body) {
            const Vec3<T> axis
                = body % 2 == 0 ? Vec3<T> { T(0), T(0), T(1) } : Vec3<T> { T(0), T(1), T(0) };
            const SpatialInertia<T> inertia = SpatialInertia<T>::from_com(
                T(1), { T(0.15), T(0), T(0) }, Mat3<T>::identity() * T(0.01));
            model.add_body("link" + std::to_string(body), body, JointModel<T>::revolute(axis),
                SE3<T> { SO3<T>::identity(), { T(0.3), T(0), T(0) } }, inertia);
        }
        model.set_gravity({ T(0), T(0), T(-9.81) });
        return model;
    }

    template <class T> void fill_state(const Model<T>& model, BatchState<T>& state)
    {
        for (int robot = 0; robot < state.batch_size; ++robot) {
            const T robot_scale = T(robot + 1) / T(state.batch_size + 1);
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                state.q_at(coordinate)[robot]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.7) + robot_scale);
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                state.v_at(coordinate)[robot]
                    = T(0.2) * std::cos(T(coordinate + 1) * T(0.4) - robot_scale);
                state.a_at(coordinate)[robot]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.3) + robot_scale);
                state.tau_at(coordinate)[robot]
                    = T(0.15) * std::cos(T(coordinate + 1) * T(0.2) + robot_scale);
            }
        }
    }

} // namespace articulus::benchmarks
