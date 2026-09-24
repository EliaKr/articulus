#pragma once

#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <Eigen/Core>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#endif

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
namespace articulus::benchmarks
{

    // Same checksum as checksum_entries() for a Pinocchio result. Pinocchio's M and Minv are
    // only valid in the upper triangle, so symmetric_checksum mirrors it first.
    inline double checksum_entries(const Eigen::MatrixXd& matrix)
    {
        double sum = 0.0;
        for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
            for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
                const double x = matrix(row, column);
                sum += x + x * x;
            }
        }
        return sum;
    }

    inline double symmetric_checksum(const Eigen::MatrixXd& upper)
    {
        Eigen::MatrixXd full = upper;
        full.triangularView<Eigen::StrictlyLower>() = upper.transpose();
        return checksum_entries(full);
    }

    inline pinocchio::Model make_pinocchio_arm_model()
    {
        pinocchio::Model model;
        model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        pinocchio::JointIndex parent = 0;
        for (int body = 0; body < 7; ++body) {
            const Eigen::Vector3d translation(0.3, 0.0, 0.0);
            const pinocchio::SE3 placement(Eigen::Matrix3d::Identity(), translation);
            if (body % 2 == 0) {
                parent = model.addJoint(
                    parent, pinocchio::JointModelRZ(), placement, "link" + std::to_string(body));
            } else {
                parent = model.addJoint(
                    parent, pinocchio::JointModelRY(), placement, "link" + std::to_string(body));
            }
            model.appendBodyToJoint(parent,
                pinocchio::Inertia(
                    1.0, Eigen::Vector3d(0.15, 0.0, 0.0), Eigen::Matrix3d::Identity() * 0.01),
                pinocchio::SE3::Identity());
        }
        return model;
    }

    inline pinocchio::Model make_pinocchio_urdf_model(
        const std::string& path, bool free_floating_base = false)
    {
        pinocchio::Model model;
        if (free_floating_base) {
            pinocchio::urdf::buildModel(path, pinocchio::JointModelFreeFlyer(), model);
        } else {
            pinocchio::urdf::buildModel(path, model);
        }
        model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        return model;
    }

    template <class T>
    void copy_state_to_pinocchio(const Model<T>& model, const pinocchio::Model& pin_model,
        const BatchState<T>& source, Eigen::VectorXd& q, Eigen::VectorXd& v, Eigen::VectorXd& a,
        Eigen::VectorXd& tau)
    {
        q.setZero();
        v.setZero();
        a.setZero();
        tau.setZero();
        bool has_joint_names = false;
        for (int body = 1; body < model.num_bodies(); ++body) {
            has_joint_names = has_joint_names || !model.joint_info()[body].name.empty();
        }
        if (!has_joint_names) {
            for (int coordinate = 0; coordinate < source.nq; ++coordinate) {
                q[coordinate] = static_cast<double>(source.q_at(coordinate)[0]);
            }
            for (int coordinate = 0; coordinate < source.nv; ++coordinate) {
                v[coordinate] = static_cast<double>(source.v_at(coordinate)[0]);
                a[coordinate] = static_cast<double>(source.a_at(coordinate)[0]);
                tau[coordinate] = static_cast<double>(source.tau_at(coordinate)[0]);
            }
            return;
        }

        for (int body = 1; body < model.num_bodies(); ++body) {
            const int qi = model.q_index()[body];
            const int vi = model.v_index()[body];
            if (model.joint_info()[body].name.empty()) {
                continue;
            }
            const pinocchio::JointIndex pin_joint
                = pin_model.getJointId(model.joint_info()[body].name);
            if (pin_joint >= static_cast<pinocchio::JointIndex>(pin_model.njoints)) {
                continue;
            }
            if (qi >= 0) {
                const int dimension = model.joint_models()[body].nq();
                if (body == 1 && dimension == 7 && model.joint_models()[body].nv() == 6) {
                    q[pin_model.idx_qs[pin_joint] + 0]
                        = static_cast<double>(source.q_at(qi + 4)[0]);
                    q[pin_model.idx_qs[pin_joint] + 1]
                        = static_cast<double>(source.q_at(qi + 5)[0]);
                    q[pin_model.idx_qs[pin_joint] + 2]
                        = static_cast<double>(source.q_at(qi + 6)[0]);
                    q[pin_model.idx_qs[pin_joint] + 3]
                        = static_cast<double>(source.q_at(qi + 1)[0]);
                    q[pin_model.idx_qs[pin_joint] + 4]
                        = static_cast<double>(source.q_at(qi + 2)[0]);
                    q[pin_model.idx_qs[pin_joint] + 5]
                        = static_cast<double>(source.q_at(qi + 3)[0]);
                    q[pin_model.idx_qs[pin_joint] + 6]
                        = static_cast<double>(source.q_at(qi + 0)[0]);
                } else {
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        q[pin_model.idx_qs[pin_joint] + coordinate]
                            = static_cast<double>(source.q_at(qi + coordinate)[0]);
                    }
                }
            }
            if (vi >= 0) {
                const int dimension = model.joint_models()[body].nv();
                if (body == 1 && dimension == 6) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate) {
                        v[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.v_at(vi + 3 + coordinate)[0]);
                        a[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.a_at(vi + 3 + coordinate)[0]);
                        tau[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.tau_at(vi + 3 + coordinate)[0]);
                        v[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.v_at(vi + coordinate)[0]);
                        a[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.a_at(vi + coordinate)[0]);
                        tau[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.tau_at(vi + coordinate)[0]);
                    }
                } else {
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        v[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.v_at(vi + coordinate)[0]);
                        a[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.a_at(vi + coordinate)[0]);
                        tau[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.tau_at(vi + coordinate)[0]);
                    }
                }
            }
        }
    }

    inline void check_pinocchio_dimensions(const Model<double>& articulus_model,
        const pinocchio::Model& pinocchio_model, const char* label)
    {
        if (pinocchio_model.nq != articulus_model.nq()
            || pinocchio_model.nv != articulus_model.nv()) {
            throw std::runtime_error(
                std::string(label) + " Pinocchio and Articulus dimensions differ");
        }
    }

    inline int pinocchio_velocity_index(
        const Model<double>& model, const pinocchio::Model& pin_model, int articulus_index)
    {
        for (int body = 1; body < model.num_bodies(); ++body) {
            const int vi = model.v_index()[body];
            const int dimension = model.joint_models()[body].nv();
            if (vi < 0 || articulus_index < vi || articulus_index >= vi + dimension) {
                continue;
            }
            if (model.joint_info()[body].name.empty()) {
                return articulus_index;
            }
            const pinocchio::JointIndex pin_joint
                = pin_model.getJointId(model.joint_info()[body].name);
            const int offset = articulus_index - vi;
            if (body == 1 && dimension == 6) {
                return pin_model.idx_vs[pin_joint] + (offset < 3 ? offset + 3 : offset - 3);
            }
            return pin_model.idx_vs[pin_joint] + offset;
        }
        return articulus_index;
    }

} // namespace articulus::benchmarks
#endif
