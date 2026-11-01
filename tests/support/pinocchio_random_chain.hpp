#pragma once

// Random scalar chain (revolute/prismatic mix plus a tip frame) built in both
// Articulus and Pinocchio, shared by the Pinocchio comparison tests.

#include <articulus/articulus.hpp>

#include <pinocchio/multibody.hpp>
#include <pinocchio/spatial.hpp>

#include <array>
#include <random>
#include <string>
#include <vector>

namespace articulus_test::pinocchio_chain
{

    inline Eigen::Matrix3d to_eigen(const articulus::Mat3<double>& matrix)
    {
        Eigen::Matrix3d result;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                result(row, column) = matrix(row, column);
            }
        }
        return result;
    }

    inline Eigen::Vector3d to_eigen(const articulus::Vec3<double>& vector)
    {
        return { vector.x, vector.y, vector.z };
    }

    struct RandomChain
    {
        articulus::Model<double> model;
        pinocchio::Model pin_model;
        // Entry i is body i + 1 in Articulus.
        std::vector<pinocchio::JointIndex> pin_joints;
        std::vector<bool> revolute;
        int tip_frame { -1 };
        pinocchio::FrameIndex pin_tip_frame { 0 };
    };

    inline RandomChain make_random_chain(std::mt19937_64& generator)
    {
        using T = double;
        RandomChain chain;
        articulus::Model<T>& model = chain.model;
        pinocchio::Model& pin_model = chain.pin_model;
        model.add_root("root");
        model = model.with_gravity({ 0.8, -1.7, -9.3 });
        pin_model.gravity.linear() = Eigen::Vector3d(0.8, -1.7, -9.3);

        const std::array<articulus::Vec3<T>, 3> axes = {
            articulus::Vec3<T> { 1.0, 0.0, 0.0 },
            articulus::Vec3<T> { 0.0, 1.0, 0.0 },
            articulus::Vec3<T> { 0.0, 0.0, 1.0 },
        };
        std::uniform_real_distribution<T> angle_distribution(-0.8, 0.8);
        std::uniform_real_distribution<T> translation_distribution(-0.7, 0.7);

        pinocchio::JointIndex pin_parent = 0;
        for (int i = 0; i < 8; ++i) {
            const int axis_index = i % 3;
            const bool is_revolute = i % 3 != 2;
            const articulus::Vec3<T> axis = axes[axis_index];
            const articulus::SE3<T> placement {
                articulus::SO3<T>::exp({ angle_distribution(generator),
                    angle_distribution(generator), angle_distribution(generator) }),
                { translation_distribution(generator), translation_distribution(generator),
                    translation_distribution(generator) }
            };
            const articulus::Mat3<T> inertia_com { 0.8 + 0.1 * i, 0.02, 0.01, 0.02, 1.0 + 0.1 * i,
                0.03, 0.01, 0.03, 1.2 + 0.1 * i };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.7 + 0.15 * i, { 0.1 * i, -0.03 * i, 0.02 * i }, inertia_com);
            if (is_revolute) {
                model.add_body("body" + std::to_string(i), i,
                    articulus::JointModel<T>::revolute(axis), placement, inertia);
            } else {
                model.add_body("body" + std::to_string(i), i,
                    articulus::JointModel<T>::prismatic(axis), placement, inertia);
            }

            pinocchio::JointIndex pin_joint;
            if (is_revolute) {
                if (axis_index == 0) {
                    pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelRX(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                } else if (axis_index == 1) {
                    pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelRY(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                } else {
                    pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelRZ(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                }
            } else if (axis_index == 0) {
                pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelPX(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            } else if (axis_index == 1) {
                pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelPY(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            } else {
                pin_joint = pin_model.addJoint(pin_parent, pinocchio::JointModelPZ(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            }
            pin_model.appendBodyToJoint(pin_joint,
                pinocchio::Inertia(0.7 + 0.15 * i, Eigen::Vector3d(0.1 * i, -0.03 * i, 0.02 * i),
                    to_eigen(inertia_com)));
            chain.pin_joints.push_back(pin_joint);
            chain.revolute.push_back(is_revolute);
            pin_parent = pin_joint;
        }

        const articulus::SE3<T> tip_placement { articulus::SO3<T>::exp({ 0.1, -0.15, 0.2 }),
            { 0.3, -0.2, 0.4 } };
        chain.tip_frame = model.add_frame("tip", 8, tip_placement);
        chain.pin_tip_frame = pin_model.addFrame(pinocchio::Frame("tip", pin_parent,
            pinocchio::SE3(
                to_eigen(tip_placement.rotation.matrix()), to_eigen(tip_placement.translation)),
            pinocchio::OP_FRAME));

        return chain;
    }

    // Iteration 0 is the zero configuration, iteration 1 sits next to the
    // revolute wrap-around, later iterations are random.
    inline void fill_random_state(const RandomChain& chain, int iteration,
        std::mt19937_64& generator, std::vector<double>& q, std::vector<double>& v,
        std::vector<double>& a)
    {
        std::uniform_real_distribution<double> state_distribution(-2.0, 2.0);
        for (int i = 0; i < chain.model.nq(); ++i) {
            if (iteration == 0) {
                q[i] = 0.0;
            } else if (iteration == 1 && chain.revolute[i]) {
                q[i] = i % 2 == 0 ? articulus::math::constants<double>::pi
                        - articulus::math::constants<double>::finite_difference_step
                                  : -articulus::math::constants<double>::pi
                        + articulus::math::constants<double>::finite_difference_step;
            } else {
                q[i] = state_distribution(generator);
            }
            v[i] = state_distribution(generator);
            a[i] = state_distribution(generator);
        }
    }

} // namespace articulus_test::pinocchio_chain
