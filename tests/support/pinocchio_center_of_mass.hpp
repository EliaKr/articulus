#pragma once

// Pinocchio comparison helpers for the center of mass and for the body/frame Jacobian time
// derivatives, shared by the random-chain, Go2 and asset tests.

#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/frames-derivatives.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/multibody.hpp>

#include <array>
#include <string>
#include <vector>

#include "assertions.hpp"

namespace articulus_test::pinocchio_com
{

    struct BodyPair
    {
        int body;
        pinocchio::JointIndex pin_joint;
    };

    struct FramePair
    {
        int frame;
        pinocchio::FrameIndex pin_frame;
    };

    // A mimic joint that Pinocchio treats as an independent joint: its full-model column
    // (times the multiplier) folds into the source's column of the reduced Articulus model.
    struct MimicColumn
    {
        int pin_column;
        int source_column; // Articulus velocity index of the source
        double multiplier;
    };

    // `column_map[k]` is the Pinocchio velocity index of Articulus coordinate `k` (they differ
    // for a floating base, whose twist is ordered linear-first in Pinocchio); empty = identity.
    struct Comparison
    {
        const articulus::Model<double>& model;
        const pinocchio::Model& pin_model;
        std::vector<BodyPair> bodies;
        std::vector<FramePair> frames;
        std::vector<int> column_map;
        std::vector<MimicColumn> mimics;
        double tolerance { 1e-8 };
    };

    inline int pin_column(const Comparison& c, int column)
    {
        return c.column_map.empty() ? column : c.column_map[static_cast<std::size_t>(column)];
    }

    // Reduce a Pinocchio matrix of the independent-joint model to the mimic-constrained one.
    inline Eigen::MatrixXd fold_mimics(const Comparison& c, Eigen::MatrixXd matrix)
    {
        for (const MimicColumn& mimic : c.mimics) {
            matrix.col(pin_column(c, mimic.source_column))
                += mimic.multiplier * matrix.col(mimic.pin_column);
        }
        return matrix;
    }

    // The column map of a model whose first body is a 6-DoF floating base (angular first in
    // Articulus, linear first in Pinocchio) followed by scalar joints in the same order.
    inline std::vector<int> floating_base_column_map(int nv)
    {
        std::vector<int> map(static_cast<std::size_t>(nv));
        for (int k = 0; k < nv; ++k) {
            map[static_cast<std::size_t>(k)] = k < 3 ? k + 3 : (k < 6 ? k - 3 : k);
        }
        return map;
    }

    // Pinocchio 6 x nv matrix (linear rows first) against an Articulus column-major 6 x nv block.
    inline void expect_matrix_near(const Comparison& c, const std::vector<double>& actual,
        const Eigen::MatrixXd& unfolded, const std::string& message)
    {
        const Eigen::MatrixXd expected = fold_mimics(c, unfolded);
        const int nv = c.model.nv();
        for (int column = 0; column < nv; ++column) {
            const int other = pin_column(c, column);
            for (int row = 0; row < 3; ++row) {
                expect_near(actual[static_cast<std::size_t>(6 * column + row)],
                    expected(3 + row, other), c.tolerance, message);
                expect_near(actual[static_cast<std::size_t>(6 * column + 3 + row)],
                    expected(row, other), c.tolerance, message);
            }
        }
    }

    inline void compare_center_of_mass(const Comparison& c, const std::vector<double>& q,
        const std::vector<double>& v, const std::vector<double>& a, const Eigen::VectorXd& pin_q,
        const Eigen::VectorXd& pin_v, const Eigen::VectorXd& pin_a, const std::string& label)
    {
        const int nv = c.model.nv();
        articulus::Workspace<double> workspace(c.model);
        pinocchio::Data data(c.pin_model);

        // Mass and COM state.
        expect_near(articulus::total_mass(c.model), pinocchio::computeTotalMass(c.pin_model), 1e-12,
            label + " total mass differs from Pinocchio");
        articulus::Vec3<double> com, vcom, acom;
        articulus::center_of_mass(
            c.model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
        pinocchio::centerOfMass(c.pin_model, data, pin_q, pin_v, pin_a);
        for (int i = 0; i < 3; ++i) {
            expect_near(com[i], data.com[0][i], c.tolerance, label + " COM differs from Pinocchio");
            expect_near(vcom[i], data.vcom[0][i], c.tolerance,
                label + " COM velocity differs from Pinocchio");
            expect_near(acom[i], data.acom[0][i], c.tolerance,
                label + " COM acceleration differs from Pinocchio");
        }

        // COM Jacobian and its derivative (the centroidal map's linear rows are M * Jcom).
        std::vector<double> jacobian(3 * static_cast<std::size_t>(nv)), derivative(jacobian.size());
        articulus::center_of_mass_jacobian(c.model, workspace, q.data(), jacobian.data());
        const Eigen::MatrixXd pin_jacobian = fold_mimics(
            c, Eigen::MatrixXd(pinocchio::jacobianCenterOfMass(c.pin_model, data, pin_q)));
        pinocchio::computeCentroidalMapTimeVariation(c.pin_model, data, pin_q, pin_v);
        const Eigen::MatrixXd pin_derivative = fold_mimics(c, Eigen::MatrixXd(data.dAg));
        const double mass = pinocchio::computeTotalMass(c.pin_model);
        articulus::center_of_mass_jacobian_time_derivative(
            c.model, workspace, q.data(), v.data(), derivative.data());
        for (int column = 0; column < nv; ++column) {
            for (int row = 0; row < 3; ++row) {
                const int other = pin_column(c, column);
                expect_near(jacobian[static_cast<std::size_t>(3 * column + row)],
                    pin_jacobian(row, other), c.tolerance,
                    label + " COM Jacobian differs from Pinocchio");
                expect_near(derivative[static_cast<std::size_t>(3 * column + row)],
                    pin_derivative(row, other) / mass, c.tolerance,
                    label + " COM Jacobian derivative differs from Pinocchio");
            }
        }
    }

    inline void compare_jacobian_derivatives(const Comparison& c, const std::vector<double>& q,
        const std::vector<double>& v, const Eigen::VectorXd& pin_q, const Eigen::VectorXd& pin_v,
        const std::string& label)
    {
        using articulus::ReferenceFrame;
        const int nv = c.model.nv();
        articulus::Workspace<double> workspace(c.model);
        pinocchio::Data data(c.pin_model);

        struct Pair
        {
            ReferenceFrame reference;
            pinocchio::ReferenceFrame pin_reference;
            const char* name;
        };
        const std::array<Pair, 3> pairs = { { { ReferenceFrame::Local, pinocchio::LOCAL, "local" },
            { ReferenceFrame::LocalWorldAligned, pinocchio::LOCAL_WORLD_ALIGNED,
                "local-world-aligned" },
            { ReferenceFrame::World, pinocchio::WORLD, "world" } } };
        pinocchio::computeJointJacobiansTimeVariation(c.pin_model, data, pin_q, pin_v);
        pinocchio::computeForwardKinematicsDerivatives(
            c.pin_model, data, pin_q, pin_v, Eigen::VectorXd::Zero(c.pin_model.nv));
        pinocchio::updateFramePlacements(c.pin_model, data);
        std::vector<double> block(6 * static_cast<std::size_t>(nv));
        std::vector<double> dv_dq(6 * static_cast<std::size_t>(nv));
        std::vector<double> dv_dv(6 * static_cast<std::size_t>(nv));
        for (const Pair& pair : pairs) {
            for (const BodyPair& body : c.bodies) {
                Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                pinocchio::getJointJacobianTimeVariation(
                    c.pin_model, data, body.pin_joint, pair.pin_reference, expected);
                articulus::body_jacobian_time_derivative(c.model, workspace, q.data(), v.data(),
                    body.body, block.data(), pair.reference);
                expect_matrix_near(c, block, expected,
                    label + " " + pair.name + " body Jacobian derivative differs from Pinocchio");

                Eigen::MatrixXd pin_dv_dq = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                Eigen::MatrixXd pin_dv_dv = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                pinocchio::getJointVelocityDerivatives(
                    c.pin_model, data, body.pin_joint, pair.pin_reference, pin_dv_dq, pin_dv_dv);
                // Pinocchio's LOCAL_WORLD_ALIGNED velocity derivative holds the frame origin fixed
                // in space; the total derivative of the moving frame's world-aligned linear
                // velocity adds omega x (dp/dq) = omega x J_lin.
                if (pair.reference == ReferenceFrame::LocalWorldAligned) {
                    const Eigen::Vector3d omega = data.ov[body.pin_joint].angular();
                    for (Eigen::Index col = 0; col < pin_dv_dq.cols(); ++col) {
                        pin_dv_dq.template block<3, 1>(0, col)
                            += omega.cross(pin_dv_dv.template block<3, 1>(0, col));
                    }
                }
                articulus::body_velocity_derivatives(c.model, workspace, q.data(), v.data(),
                    body.body, dv_dq.data(), dv_dv.data(), pair.reference);
                expect_matrix_near(c, dv_dq, pin_dv_dq,
                    label + " " + pair.name + " body dV/dq differs from Pinocchio");
                expect_matrix_near(c, dv_dv, pin_dv_dv,
                    label + " " + pair.name + " body dV/dv differs from Pinocchio");
            }
            for (const FramePair& frame : c.frames) {
                Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                pinocchio::getFrameJacobianTimeVariation(
                    c.pin_model, data, frame.pin_frame, pair.pin_reference, expected);
                articulus::frame_jacobian_time_derivative(c.model, workspace, q.data(), v.data(),
                    frame.frame, block.data(), pair.reference);
                expect_matrix_near(c, block, expected,
                    label + " " + pair.name + " frame Jacobian derivative differs from Pinocchio");

                Eigen::MatrixXd pin_dv_dq = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                Eigen::MatrixXd pin_dv_dv = Eigen::MatrixXd::Zero(6, c.pin_model.nv);
                pinocchio::getFrameVelocityDerivatives(
                    c.pin_model, data, frame.pin_frame, pair.pin_reference, pin_dv_dq, pin_dv_dv);
                if (pair.reference == ReferenceFrame::LocalWorldAligned) {
                    const Eigen::Vector3d omega
                        = data.ov[c.pin_model.frames[frame.pin_frame].parentJoint].angular();
                    for (Eigen::Index col = 0; col < pin_dv_dq.cols(); ++col) {
                        pin_dv_dq.template block<3, 1>(0, col)
                            += omega.cross(pin_dv_dv.template block<3, 1>(0, col));
                    }
                }
                articulus::frame_velocity_derivatives(c.model, workspace, q.data(), v.data(),
                    frame.frame, dv_dq.data(), dv_dv.data(), pair.reference);
                expect_matrix_near(c, dv_dq, pin_dv_dq,
                    label + " " + pair.name + " frame dV/dq differs from Pinocchio");
                expect_matrix_near(c, dv_dv, pin_dv_dv,
                    label + " " + pair.name + " frame dV/dv differs from Pinocchio");
            }
        }
    }

} // namespace articulus_test::pinocchio_com
