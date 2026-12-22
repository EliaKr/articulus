#pragma once

// Models whose joint-space inertia is not positive definite while every body passes the
// construction checks (finite, symmetric, non-negative mass): an indefinite rotational inertia.

#include <articulus/articulus.hpp>

#include <vector>

namespace articulus_test::indefinite
{

    // Unit mass at the body origin with rotational inertia diag(1, 1, -1).
    template <class T> articulus::SpatialInertia<T> indefinite_inertia()
    {
        return articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) },
            articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1)));
    }

    // A leader revolute joint about z and a mimic follower of it, both with the indefinite
    // inertia: neither has a coordinate of its own, so the only pivot is the mimic cluster's
    // (negative), eliminated at the leader by the clustered ABA's Cholesky.
    template <class T> articulus::Model<T> negative_mimic_cluster()
    {
        articulus::Model<T> model;
        model.add_root();
        const int leader
            = model.add_body("leader", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
                articulus::SE3<T>::identity(), indefinite_inertia<T>(), { }, false);
        model.add_mimic_body("follower", leader,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T>(articulus::SO3<T>::identity(), { T(0), T(0), T(0.1) }), leader, T(1),
            T(0), indefinite_inertia<T>(), { }, false);
        return model;
    }

    // A spherical joint with the indefinite inertia and a point contact on its z axis: the
    // contact's penalty adds stiffness only to the x and y rotations, so the factorization of the
    // constrained ABA sees the negative zz pivot.
    template <class T> articulus::Model<T> indefinite_contact_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const int body = model.add_body("ball", 0, articulus::JointModel<T>::so3(),
            articulus::SE3<T>::identity(), indefinite_inertia<T>(), { }, false);
        model.add_frame("contact", body,
            articulus::SE3<T>(articulus::SO3<T>::identity(), { T(0), T(0), T(0.1) }));
        return model;
    }

    inline std::vector<articulus::Contact> indefinite_contacts()
    {
        return { articulus::Contact {
            0, articulus::ContactKind::Point, articulus::ReferenceFrame::World } };
    }

} // namespace articulus_test::indefinite
