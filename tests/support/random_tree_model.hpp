#pragma once

#include <articulus/articulus.hpp>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace articulus_test::random_tree
{

    using T = double;
    using articulus::JointModel;
    using articulus::Mat3;
    using articulus::Model;
    using articulus::SE3;
    using articulus::SO3;
    using articulus::SpatialInertia;
    using articulus::Vec3;

    inline SE3<T> place(T x, T y, T z)
    {
        return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } };
    }

    inline SpatialInertia<T> link(T m, T cx, T cy)
    {
        return SpatialInertia<T>::from_com(m, { cx, cy, 0.05 }, Mat3<T>::identity() * 0.02);
    }

    // A randomly generated tree, built once constrained and once with independent
    // joints. Sources may be any earlier scalar body (regular or mimic, which
    // makes chains), need not be ancestors, and multi-DoF joints sit anywhere.
    struct RandomNode {
        int parent;
        int kind; // 0 revolute, 1 prismatic, 2 continuous, 3 so3, 4 se3, 5 se2
        Vec3<T> axis;
        SE3<T> pose;
        T mass, cx, cy;
        int source; // -1: regular joint
        T multiplier, offset;
    };

    struct RandomTree {
        bool floating;
        std::vector<RandomNode> nodes;
    };

    inline RandomTree make_random_tree(unsigned seed, bool floating, int count)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<T> u(-1.0, 1.0);
        RandomTree tree{floating, {}};
        const int first = floating ? 2 : 1; // body index of the first generated node
        std::vector<int> scalar_bodies;
        for (int i = 0; i < count; ++i) {
            RandomNode node{};
            const int body = first + i;
            node.parent = floating ? 1 + static_cast<int>(rng() % static_cast<unsigned>(body - 1))
                                   : static_cast<int>(rng() % static_cast<unsigned>(body));
            Vec3<T> axis{u(rng), u(rng), u(rng) + 1.5};
            const T norm = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
            node.axis = {axis.x / norm, axis.y / norm, axis.z / norm};
            node.pose = place(0.3 * u(rng), 0.3 * u(rng), 0.3 * u(rng));
            node.mass = 0.5 + 0.4 * (u(rng) + 1.0);
            node.cx = 0.1 * u(rng);
            node.cy = 0.1 * u(rng);
            node.source = -1;
            node.multiplier = 1;
            node.offset = 0;
            const bool mimic = !scalar_bodies.empty() && u(rng) > 0.15;
            if (mimic) {
                node.kind = static_cast<int>(rng() % 3);
                node.source = scalar_bodies[rng() % scalar_bodies.size()];
                node.multiplier = (u(rng) > 0 ? 1 : -1) * (0.4 + 0.6 * std::abs(u(rng)));
                node.offset = 0.3 * u(rng);
            }
            else {
                node.kind = static_cast<int>(rng() % 6);
            }
            if (node.kind <= 2) {
                scalar_bodies.push_back(body);
            }
            tree.nodes.push_back(node);
        }
        return tree;
    }

    inline JointModel<T> random_joint(const RandomNode& node)
    {
        switch (node.kind) {
        case 0:
            return JointModel<T>::revolute(node.axis);
        case 1:
            return JointModel<T>::prismatic(node.axis);
        case 2:
            return JointModel<T>::continuous_rotation(node.axis);
        case 3:
            return JointModel<T>::so3();
        case 4:
            return JointModel<T>::se3();
        default:
            return JointModel<T>::se2();
        }
    }

    inline Model<T> build_random(const RandomTree& tree, bool constrained)
    {
        Model<T> model;
        if (tree.floating) {
            model.add_free_floating_base("base", link(2.0, 0.05, 0.0));
        }
        else {
            model.add_root();
        }
        int index = 0;
        for (const auto& node : tree.nodes) {
            const std::string name = "n" + std::to_string(index++);
            const auto inertia = link(node.mass, node.cx, node.cy);
            if (constrained && node.source >= 0) {
                model.add_mimic_body(name, node.parent, random_joint(node), node.pose, node.source,
                    node.multiplier, node.offset, inertia);
            }
            else {
                model.add_body(name, node.parent, random_joint(node), node.pose, inertia);
            }
        }
        model.add_frame("tool", model.num_bodies() - 1, place(0.1, 0.0, 0.0));
        return model;
    }


} // namespace articulus_test::random_tree
