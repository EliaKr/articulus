#pragma once

#include <articulus/articulus.hpp>

namespace articulus_test
{

    template <class T> articulus::SpatialInertia<T> make_mixed_inertia(T scale)
    {
        return { T(1) * scale, { T(0.03), T(-0.02), T(0.04) },
            { T(0.2) * scale, T(0), T(0), T(0), T(0.25) * scale, T(0), T(0), T(0),
                T(0.3) * scale } };
    }

    // A chain of 1-, 3- and 6-DoF bodies (bounded revolute, SO(2), SE(2), SO(3),
    // SE(3)) with frames on the root and on the last body. Every scratch buffer
    // that depends on the joint dimension and every configuration kernel is
    // exercised, and all inertias are valid so ABA succeeds.
    template <class T> articulus::Model<T> make_mixed_joint_model()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        articulus::JointInfo<T> bounded;
        bounded.limits.has_position_limits = true;
        bounded.limits.position_lower = T(-0.5);
        bounded.limits.position_upper = T(0.75);
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>::identity(), { T(0.2), T(0.1), T(-0.05) } },
            make_mixed_inertia<T>(T(1)), bounded);
        parent = model.add_body("so2", parent, articulus::JointModel<T>::so2(),
            { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0.05) } },
            make_mixed_inertia<T>(T(0.9)));
        parent = model.add_body("se2", parent, articulus::JointModel<T>::se2(),
            { articulus::SO3<T>::identity(), { T(0), T(0.1), T(0.05) } },
            make_mixed_inertia<T>(T(1.1)));
        parent = model.add_body("so3", parent, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>::identity(), { T(-0.1), T(0.3), T(0.15) } },
            make_mixed_inertia<T>(T(0.8)));
        parent = model.add_body("se3", parent, articulus::JointModel<T>::se3(),
            { articulus::SO3<T>::identity(), { T(0.15), T(0.05), T(0.25) } },
            make_mixed_inertia<T>(T(1.5)));
        model.add_frame(
            "root_marker", 0, { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0) } });
        model.add_frame("tool", parent, { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0) } });
        return model;
    }

} // namespace articulus_test
