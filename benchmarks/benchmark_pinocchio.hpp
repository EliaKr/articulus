#pragma once

#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <Eigen/Core>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#endif

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
namespace articulus::benchmarks
{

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

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
    inline pinocchio::Model make_pinocchio_go2_model()
    {
        pinocchio::Model model;
        pinocchio::urdf::buildModel(std::string(ARTICULUS_BENCHMARK_GO2_URDF_PATH), model);
        model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        return model;
    }
#endif

    template <class T>
    void copy_state_to_pinocchio(const BatchState<T>& source, Eigen::VectorXd& q,
        Eigen::VectorXd& v, Eigen::VectorXd& a, Eigen::VectorXd& tau)
    {
        for (int coordinate = 0; coordinate < source.nq; ++coordinate) {
            q[coordinate] = static_cast<double>(source.q_at(coordinate)[0]);
        }
        for (int coordinate = 0; coordinate < source.nv; ++coordinate) {
            v[coordinate] = static_cast<double>(source.v_at(coordinate)[0]);
            a[coordinate] = static_cast<double>(source.a_at(coordinate)[0]);
            tau[coordinate] = static_cast<double>(source.tau_at(coordinate)[0]);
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

} // namespace articulus::benchmarks
#endif
