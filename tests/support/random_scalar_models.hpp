#pragma once

// Seeded random helpers and small double-precision models shared by the scalar algorithm,
// derivative, JVP/VJP, Lie-group and model tests.

#include <articulus/articulus.hpp>

#include <cstdint>
#include <random>
#include <vector>

namespace articulus_test
{

    struct Random
    {
        explicit Random(std::uint64_t seed) : generator(seed) { }

        double uniform(double low, double high)
        {
            return std::uniform_real_distribution<double>(low, high)(generator);
        }

        articulus::Vec3<double> vector(double low, double high)
        {
            return { uniform(low, high), uniform(low, high), uniform(low, high) };
        }

        articulus::Vec2<double> vector2(double low, double high)
        {
            return { uniform(low, high), uniform(low, high) };
        }

        articulus::Vec3<double> axis()
        {
            articulus::Vec3<double> value;
            do {
                value = vector(-1.0, 1.0);
            } while (
                value.squared_norm() < articulus::math::constants<double>::small_angle_squared);
            return value.normalized();
        }

        articulus::SO3<double> rotation(
            double maximum_angle = articulus::math::constants<double>::pi
                - articulus::math::constants<double>::finite_difference_step)
        {
            return articulus::SO3<double>::exp(axis() * uniform(-maximum_angle, maximum_angle));
        }

        std::mt19937_64 generator;
    };

    inline articulus::Model<double> make_scalar_chain()
    {
        using T = double;
        Random random(0x19e4c2a7ULL);
        articulus::Model<T> model;
        model.add_root("root");
        for (int i = 0; i < 7; ++i) {
            const articulus::Vec3<T> axis = random.axis();
            const articulus::SE3<T> placement { random.rotation(0.7), random.vector(-0.8, 0.8) };
            const articulus::Mat3<T> inertia_com { 1.0 + 0.1 * i, 0.02, 0.01, 0.02, 1.2 + 0.1 * i,
                0.03, 0.01, 0.03, 1.4 + 0.1 * i };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.8 + 0.2 * i, random.vector(-0.2, 0.2), inertia_com);
            const auto joint = i % 2 == 0 ? articulus::JointModel<T>::revolute(axis)
                                          : articulus::JointModel<T>::prismatic(axis);
            model.add_body("body" + std::to_string(i), i, joint, placement, inertia);
        }
        model.add_frame(
            "tip", 7, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        model.add_frame(
            "root_sensor", 0, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        return model;
    }

    // A branching tree (one body with two children), unlike make_scalar_chain()'s
    // pure serial chain. inverse_mass_matrix() needs this: M(q) is exactly
    // zero for two joints that are neither ancestor nor descendant of each
    // other (e.g. two siblings), but its inverse generally is not - a plain
    // chain can never exercise that fill-in, since every pair of joints in a
    // chain already is an ancestor/descendant pair.
    inline articulus::Model<double> make_scalar_branch()
    {
        using T = double;
        Random random(0x2b6f7c31ULL);
        articulus::Model<T> model;
        model.add_root("root");
        const auto add = [&](const char* name, int parent, bool prismatic) {
            const articulus::Vec3<T> axis = random.axis();
            const articulus::SE3<T> placement { random.rotation(0.7), random.vector(-0.8, 0.8) };
            const articulus::Mat3<T> inertia_com { 1.0, 0.02, 0.01, 0.02, 1.2, 0.03, 0.01, 0.03,
                1.4 };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.9, random.vector(-0.2, 0.2), inertia_com);
            const auto joint = prismatic ? articulus::JointModel<T>::prismatic(axis)
                                         : articulus::JointModel<T>::revolute(axis);
            return model.add_body(name, parent, joint, placement, inertia);
        };
        const int a = add("a", 0, false);
        const int b = add("b", a, true);
        add("c", a, false);
        const int d = add("d", b, false);
        add("e", b, true);
        add("f", d, false);
        return model;
    }

    inline double potential_energy(const articulus::Model<double>& model,
        articulus::Workspace<double>& workspace, const std::vector<double>& q)
    {
        articulus::forward_kinematics(model, workspace, q.data());
        double energy = 0.0;
        for (int body = 0; body < model.num_bodies(); ++body) {
            const auto& inertia = model.inertia()[body];
            energy -= inertia.mass * model.gravity().dot(workspace.pose[body].act(inertia.center));
        }
        return energy;
    }

    // A small model mixing revolute, prismatic, SO(3), and SE(3) joints plus
    // one mimic body, to stress rnea_jvp() beyond make_scalar_chain()'s pure
    // 1-DoF serial case: the multi-DoF joints exercise the general
    // right-trivialized perturbation identity, and the mimic body exercises
    // joint_motion()'s mimic-aware subspace contraction on dq/dv/da, not
    // just on v/a.
    inline articulus::Model<double> make_jvp_test_model()
    {
        using T = double;
        using articulus::JointModel;
        using articulus::Mat3;
        using articulus::SE3;
        using articulus::SpatialInertia;
        Random random(0x4a1f7e2dULL);
        const auto place
            = [&] { return SE3<T> { random.rotation(0.6), random.vector(-0.5, 0.5) }; };
        const auto link = [&](T mass) {
            return SpatialInertia<T>::from_com(mass, random.vector(-0.2, 0.2),
                Mat3<T> { 0.3, 0.01, 0.0, 0.01, 0.35, 0.02, 0.0, 0.02, 0.4 });
        };
        articulus::Model<T> model;
        model.add_root("root");
        const int j1
            = model.add_body("j1", 0, JointModel<T>::revolute(random.axis()), place(), link(1.0));
        const int j2
            = model.add_body("j2", j1, JointModel<T>::prismatic(random.axis()), place(), link(0.9));
        const int j3 = model.add_body("j3", j2, JointModel<T>::so3(), place(), link(0.8));
        const int j4 = model.add_body("j4", j3, JointModel<T>::se3(), place(), link(0.7));
        model.add_mimic_body(
            "m1", j4, JointModel<T>::revolute(random.axis()), place(), j1, 0.6, -0.1, link(0.3));
        model.add_body("j5", j4, JointModel<T>::revolute(random.axis()), place(), link(0.5));
        model = model.with_gravity({ 0.5, -1.0, -9.6 });
        return model;
    }

    // Same joint mix as make_jvp_test_model() (revolute, prismatic, SO(3),
    // SE(3)) but no mimic body: aba_jvp() does not support mimic joints yet
    // (mimic ABA is a structurally different cluster recursion), so its own
    // tests need a model it will actually accept.
    inline articulus::Model<double> make_jvp_test_model_no_mimic()
    {
        using T = double;
        using articulus::JointModel;
        using articulus::Mat3;
        using articulus::SE3;
        using articulus::SpatialInertia;
        Random random(0x6b8e3c45ULL);
        const auto place
            = [&] { return SE3<T> { random.rotation(0.6), random.vector(-0.5, 0.5) }; };
        const auto link = [&](T mass) {
            return SpatialInertia<T>::from_com(mass, random.vector(-0.2, 0.2),
                Mat3<T> { 0.3, 0.01, 0.0, 0.01, 0.35, 0.02, 0.0, 0.02, 0.4 });
        };
        articulus::Model<T> model;
        model.add_root("root");
        const int j1
            = model.add_body("j1", 0, JointModel<T>::revolute(random.axis()), place(), link(1.0));
        const int j2
            = model.add_body("j2", j1, JointModel<T>::prismatic(random.axis()), place(), link(0.9));
        const int j3 = model.add_body("j3", j2, JointModel<T>::so3(), place(), link(0.8));
        const int j4 = model.add_body("j4", j3, JointModel<T>::se3(), place(), link(0.7));
        model.add_body("j5", j4, JointModel<T>::revolute(random.axis()), place(), link(0.5));
        model = model.with_gravity({ 0.5, -1.0, -9.6 });
        return model;
    }

} // namespace articulus_test
