#pragma once

#include <articulus/articulus.hpp>

#include <string>
#include <utility>

namespace articulus::benchmarks
{

    template <class T> Model<T> make_arm_model()
    {
        Model<T> model;
        model.add_root();
        for (int body = 0; body < 7; ++body) {
            const Vec3<T> axis
                = body % 2 == 0 ? Vec3<T> { T(0), T(0), T(1) } : Vec3<T> { T(0), T(1), T(0) };
            const SpatialInertia<T> inertia = SpatialInertia<T>::from_com(
                T(1), { T(0.15), T(0), T(0) }, Mat3<T>::identity() * T(0.01));
            JointInfo<T> joint_info;
            joint_info.name = "link" + std::to_string(body);
            model.add_body("link" + std::to_string(body), body, JointModel<T>::revolute(axis),
                SE3<T> { SO3<T>::identity(), { T(0.3), T(0), T(0) } }, inertia,
                std::move(joint_info));
        }
        model.set_gravity({ T(0), T(0), T(-9.81) });
        return model;
    }

} // namespace articulus::benchmarks
