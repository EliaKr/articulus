#pragma once

#include <articulus/articulus.hpp>

#include "mixed_joint_model.hpp"

namespace articulus_test
{

    // A chain of one-DoF rotations about +X, -X, +Y, -Y, +Z, -Z, a continuous
    // rotation about -Y, and one revolute joint about a generic axis, each with a
    // non-trivial fixed transform and a valid inertia. With `tilt == 0` the first
    // seven axes lie exactly along a coordinate axis and take the specialised
    // kinematics path. A non-zero `tilt` adds a tiny off-axis component so the
    // same chain takes the general path, which makes the tilted model a reference
    // for the aligned one (they agree up to the size of the tilt).
    template <class T> articulus::Model<T> make_principal_axis_model(T tilt = T(0))
    {
        using articulus::Vec3;
        const auto tilted = [tilt](const Vec3<T>& axis) {
            return Vec3<T> { axis.x == T(0) ? tilt : axis.x, axis.y == T(0) ? -tilt : axis.y,
                axis.z == T(0) ? tilt : axis.z };
        };
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        const Vec3<T> axes[7] = { { T(1), T(0), T(0) }, { T(-1), T(0), T(0) }, { T(0), T(1), T(0) },
            { T(0), T(-1), T(0) }, { T(0), T(0), T(1) }, { T(0), T(0), T(-1) },
            { T(0), T(-1), T(0) } };
        for (int body = 0; body < 8; ++body) {
            const T step = T(body + 1);
            const articulus::SE3<T> Xtree { articulus::SO3<T>(
                                                articulus::Mat3<T>::rotation_y(T(0.11) * step)
                                                * articulus::Mat3<T>::rotation_z(T(-0.07) * step)),
                { T(0.2) * T(body % 3) - T(0.1), T(0.1) * step - T(0.3), T(0.15) } };
            const auto inertia = make_mixed_inertia<T>(T(1) + T(0.1) * T(body));
            if (body == 6) {
                parent = model.add_body("continuous", parent,
                    articulus::JointModel<T>::continuous_rotation(tilted(axes[6])), Xtree, inertia);
            } else if (body == 7) {
                parent = model.add_body("generic", parent,
                    articulus::JointModel<T>::revolute({ T(0.3), T(-0.5), T(0.8) }), Xtree,
                    inertia);
            } else {
                parent = model.add_body("revolute" + std::to_string(body), parent,
                    articulus::JointModel<T>::revolute(tilted(axes[body])), Xtree, inertia);
            }
        }
        model.add_frame("tool", parent,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(0.3))),
                { T(0.1), T(-0.05), T(0.2) } });
        return model;
    }

} // namespace articulus_test
