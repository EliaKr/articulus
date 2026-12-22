#pragma once

// Small hand-built models shared by several test families. A builder used by a single file
// stays local to it.

#include <articulus/articulus.hpp>

#include <array>

namespace articulus_test::models
{

    // A valid spatial inertia whose mass and rotational inertia scale with `scale`.
    template <class T> articulus::SpatialInertia<T> scaled_inertia(T scale)
    {
        return { T(1) * scale, { T(0.03), T(-0.02), T(0.04) },
            { T(0.2) * scale, T(0), T(0), T(0), T(0.25) * scale, T(0), T(0), T(0),
                T(0.3) * scale } };
    }

    // One body per joint family (bounded revolute, prismatic, continuous, SO(2), SO(3), SE(2),
    // SE(3)), massless, with a frame on the root and one on the last body: exercises every
    // configuration and kinematics kernel. Not usable for ABA (no inertia).
    template <class T> articulus::Model<T> joint_family_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        articulus::JointInfo<T> bounded_revolute;
        bounded_revolute.limits.has_position_limits = true;
        bounded_revolute.limits.position_lower = T(-0.5);
        bounded_revolute.limits.position_upper = T(0.75);
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T> { }, bounded_revolute);
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(0), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body("continuous", parent,
            articulus::JointModel<T>::continuous_rotation({ T(0), T(1), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body(
            "so2", parent, articulus::JointModel<T>::so2(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "so3", parent, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "se2", parent, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        const int se3 = model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        model.add_frame("root_marker", 0,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                { T(0.2), T(-0.1), T(0.3) } });
        model.add_frame("tool", se3,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.35))),
                { T(-0.15), T(0.25), T(0.1) } });
        return model;
    }

    // A revolute-prismatic-SO(3)-SE(3) chain with offset joint placements and valid inertias.
    template <class T> articulus::Model<T> dynamics_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(0.2), T(0.1), T(-0.05) } },
            scaled_inertia<T>(T(1)));
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(1), T(0) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.15))),
                { T(0.4), T(-0.1), T(0.2) } },
            scaled_inertia<T>(T(1.2)));
        parent = model.add_body("so3", parent, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.2))),
                { T(-0.1), T(0.3), T(0.15) } },
            scaled_inertia<T>(T(0.8)));
        model.add_body("se3", parent, articulus::JointModel<T>::se3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(-0.25))),
                { T(0.15), T(0.05), T(0.25) } },
            scaled_inertia<T>(T(1.5)));
        model = model.with_gravity({ T(0.4), T(-0.2), T(-9.7) });
        return model;
    }

    // A free-floating base carrying one revolute hinge, with a tilted gravity vector.
    // Mass welded to the universe, as a merged fixed base link leaves it. It is not part of the
    // moving robot, so the center of mass must ignore it.
    template <class T> articulus::Model<T> with_massive_root(const articulus::Model<T>& model)
    {
        return model.with_inertia(0,
            articulus::SpatialInertia<T>::from_com(T(5.0), { T(0.3), T(0.1), T(0.2) },
                { T(0.1), T(0), T(0), T(0), T(0.1), T(0), T(0), T(0), T(0.1) }));
    }

    template <class T> articulus::Model<T> floating_hinge()
    {
        articulus::Model<T> model;
        const auto base_inertia
            = articulus::SpatialInertia<T>::from_com(T(4.0), { T(0.08), T(-0.04), T(0.12) },
                { T(0.7), T(0.01), T(0.02), T(0.01), T(0.8), T(0.03), T(0.02), T(0.03), T(0.9) });
        const int base = model.add_free_floating_base("base", base_inertia);
        model.add_body("hinge", base, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>::identity(), { T(0.35), T(0), T(0.15) } },
            scaled_inertia<T>(T(1.2)));
        model = model.with_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    // A revolute hinge carrying a spherical joint and a floating (SE(3)) body, plus a sibling
    // branch with a fixed body mid-chain, and a tilted gravity: backward passes see more than one
    // child per body and a zero-DoF body between moving ones.
    template <class T> articulus::Model<T> branching_tree()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(2.0), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.05) }), { T(0.4), T(0.1), T(0) } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(-0.15), T(0.1), T(0.2) }), { T(0.2), T(-0.1), T(0.3) } },
            inertia);
        const int side = model.add_body("side", hinge,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.2), T(0), T(-0.1) }), { T(-0.2), T(0.1), T(0.1) } },
            inertia);
        const int fixed = model.add_body("fixed", side, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(0.2), T(0) } }, inertia);
        model.add_body("tip", fixed, articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0.2), T(0.1) } }, inertia);
        model = model.with_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

    // The main branch of `branching_tree` alone: hinge, spherical joint, floating body.
    template <class T> articulus::Model<T> hinge_ball_free_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(2.0), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.05) }), { T(0.4), T(0.1), T(0) } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(-0.15), T(0.1), T(0.2) }), { T(0.2), T(-0.1), T(0.3) } },
            inertia);
        model = model.with_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

    // `hinge_ball_free_chain` with a `tool` frame on the floating body and a `base_sensor` frame
    // on the root.
    template <class T> articulus::Model<T> hinge_ball_free_chain_with_frames()
    {
        articulus::Model<T> model = hinge_ball_free_chain<T>();
        model.add_frame("tool", 3,
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.0), T(0.2), T(-0.1) }), { T(0.25), T(0.0), T(0.1) } });
        model.add_frame("base_sensor", 0,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.0), T(0.0), T(0.5) } });
        return model;
    }

    // A fixed (q, v, a) of `hinge_ball_free_chain`.
    template <class T> struct HingeBallFreeState
    {
        std::array<T, 12> q;
        std::array<T, 10> v;
        std::array<T, 10> a;
    };

    template <class T> HingeBallFreeState<T> hinge_ball_free_state()
    {
        const auto ball_rotation = articulus::Quaternion<T>::exp({ T(0.2), T(-0.1), T(0.3) });
        const auto free_rotation = articulus::Quaternion<T>::exp({ T(-0.1), T(0.15), T(0.05) });
        return { { T(0.4), ball_rotation.w, ball_rotation.x, ball_rotation.y, ball_rotation.z,
                     free_rotation.w, free_rotation.x, free_rotation.y, free_rotation.z, T(0.3),
                     T(-0.2), T(0.1) },
            { T(0.6), T(-0.4), T(0.2), T(0.3), T(-0.1), T(0.5), T(-0.2), T(0.4), T(0.7), T(-0.3) },
            { T(-0.2), T(0.3), T(-0.1), T(0.4), T(-0.5), T(0.2), T(0.1), T(-0.3), T(0.6),
                T(-0.4) } };
    }

    // The smallest model with a frame: one massless revolute joint and a `tool` frame on it.
    template <class T> articulus::Model<T> revolute_with_tool()
    {
        articulus::Model<T> model;
        model.add_root();
        const int body = model.add_body("joint", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity());
        model.add_frame("tool", body);
        return model;
    }

    // A 3-link revolute chain with a 1e4:1 torso-to-finger mass ratio, eccentric COMs, and
    // off-diagonal COM inertias (used to stress float32 ABA/RNEA conditioning at non-zero speed).
    template <class T> articulus::Model<T> high_mass_ratio_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        const int torso = model.add_body("torso", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(100), { T(0.08), T(-0.05), T(0.12) },
                articulus::Mat3<T>(
                    T(8), T(0.3), T(-0.2), T(0.3), T(9), T(0.25), T(-0.2), T(0.25), T(10))));
        const int arm
            = model.add_body("arm", torso, articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
                articulus::SE3<T> { articulus::SO3<T>::exp({ T(0.1), T(-0.05), T(0.08) }),
                    { T(0.45), T(0.1), T(0.05) } },
                articulus::SpatialInertia<T>::from_com(T(1), { T(0.15), T(0.04), T(-0.03) },
                    articulus::Mat3<T>(T(0.03), T(0.002), T(-0.001), T(0.002), T(0.035), T(0.0015),
                        T(-0.001), T(0.0015), T(0.04))));
        model.add_body("finger", arm, articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(-0.07), T(0.12), T(-0.04) }),
                { T(0.3), T(-0.02), T(0.04) } },
            articulus::SpatialInertia<T>::from_com(T(0.01), { T(0.03), T(-0.01), T(0.015) },
                articulus::Mat3<T>(T(4e-5), T(2e-6), T(-1e-6), T(2e-6), T(4.5e-5), T(1.5e-6),
                    T(-1e-6), T(1.5e-6), T(5e-5))));
        model = model.with_gravity({ T(0.3), T(-0.5), T(-9.8) });
        return model;
    }

} // namespace articulus_test::models
