#pragma once

// Shared FK/FV/FA/RNEA/CRBA comparison against Pinocchio's *real* (DOF-folding) mimic-joint
// support, used whenever Pinocchio's model is already in the same reduced coordinates as
// Articulus's constrained model (built either via `pinocchio::buildMimicModel` from a parsed
// asset, or directly via `pinocchio::JointModelMimic` for a hand-built model). This is simpler
// than `pinocchio_com::Comparison`/`fold_mimics`: there is no independent-joint expansion or
// output folding to do, because both models already share one coordinate per mimic cluster.

#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "assertions.hpp"

namespace articulus_test::pinocchio_mimic
{

    struct JointMap
    {
        int body;
        pinocchio::JointIndex pin_joint;
    };

    inline void expect_pose_near(const articulus::SE3<double>& actual,
        const pinocchio::SE3& expected, double tolerance, const std::string& message)
    {
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                expect_near(actual.rotation.matrix()(row, column), expected.rotation()(row, column),
                    tolerance, message);
            }
            expect_near(actual.translation[row], expected.translation()[row], tolerance, message);
        }
    }

    // `model` and `pin_model` must already share the same reduced (q, v) coordinates: one
    // per independent joint, zero for every mimic joint. `mapping` pairs every Articulus body
    // that has a same-named Pinocchio joint (independent or mimic) with that joint's index.
    inline void compare_mimic_dynamics(const articulus::Model<double>& model,
        const pinocchio::Model& pin_model, const std::vector<JointMap>& mapping, std::uint64_t seed,
        const std::string& label)
    {
        articulus::Workspace<double> workspace(model);
        const int nv = model.nv();
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv));
        std::vector<double> a(static_cast<std::size_t>(nv));
        std::vector<double> tau(static_cast<std::size_t>(nv));
        std::vector<double> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<articulus::SE3<double>> poses(static_cast<std::size_t>(model.num_bodies()));
        std::vector<articulus::SpatialMotion<double>> velocities(
            static_cast<std::size_t>(model.num_bodies()));
        std::vector<articulus::SpatialMotion<double>> accelerations(
            static_cast<std::size_t>(model.num_bodies()));
        Eigen::VectorXd pin_q(pin_model.nq);
        Eigen::VectorXd pin_v(pin_model.nv);
        Eigen::VectorXd pin_a(pin_model.nv);
        std::mt19937_64 generator(seed);
        std::uniform_real_distribution<double> tangent_distribution(-1.5, 1.5);

        for (int iteration = 0; iteration < 6; ++iteration) {
            // A fresh Data every iteration, not one reused across configurations: Pinocchio's
            // CRBA leaves stale composite-inertia state behind in a reused Data for a body
            // downstream of a real JointModelMimic -- confirmed by comparing a fresh-Data-per-
            // iteration run (agrees with Articulus every time) against a Data reused across
            // iterations (drifts further off with each call, only at entries coupling the mimic
            // source to a body in the mimic joint's own subtree). Panda's leaf-only mimic finger
            // never surfaces this, since it has no subtree to go stale.
            pinocchio::Data pin_data(pin_model);
            if (iteration == 0) {
                articulus::neutral(model, q.data());
            } else {
                articulus::random_configuration(model, generator, q.data(), 0.75);
            }
            for (double& value : v) {
                value = iteration == 0 ? 0.0 : tangent_distribution(generator);
            }
            for (double& value : a) {
                value = iteration == 0 ? 0.0 : tangent_distribution(generator);
            }

            pin_q.setZero();
            pin_v.setZero();
            pin_a.setZero();
            for (const JointMap& joint : mapping) {
                const int qi = model.q_index()[joint.body];
                const int vi = model.v_index()[joint.body];
                if (qi >= 0) {
                    const int dimension = model.joint_models()[joint.body].nq();
                    for (int c = 0; c < dimension; ++c) {
                        pin_q[pin_model.idx_qs[joint.pin_joint] + c]
                            = q[static_cast<std::size_t>(qi + c)];
                    }
                }
                if (vi >= 0) {
                    const int dimension = model.joint_models()[joint.body].nv();
                    for (int c = 0; c < dimension; ++c) {
                        pin_v[pin_model.idx_vs[joint.pin_joint] + c]
                            = v[static_cast<std::size_t>(vi + c)];
                        pin_a[pin_model.idx_vs[joint.pin_joint] + c]
                            = a[static_cast<std::size_t>(vi + c)];
                    }
                }
            }

            // FK, FV, FA are per-body quantities, valid for every mapped body (including mimic
            // bodies, whose implied pose/velocity/acceleration Articulus resolves from the
            // source, and bodies further downstream of a mimic body). Both models are natively
            // in the same reduced coordinates here, so there is no state expansion or output
            // folding to do.
            articulus::forward_kinematics(model, workspace, q.data(), poses.data());
            articulus::forward_velocities(model, workspace, q.data(), v.data(), velocities.data());
            articulus::forward_accelerations(
                model, workspace, q.data(), v.data(), a.data(), accelerations.data());
            pinocchio::forwardKinematics(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                expect_pose_near(poses[static_cast<std::size_t>(joint.body)],
                    pin_data.oMi[joint.pin_joint], 2e-9,
                    label + " mimic FK differs from Pinocchio");
                const auto& v_actual = velocities[static_cast<std::size_t>(joint.body)];
                const auto& v_expected = pin_data.v[joint.pin_joint];
                const auto& a_actual = accelerations[static_cast<std::size_t>(joint.body)];
                const auto& a_expected = pin_data.a[joint.pin_joint];
                for (int i = 0; i < 3; ++i) {
                    expect_near(v_actual.angular[i], v_expected.angular()[i], 1e-8,
                        label + " mimic FV angular differs from Pinocchio");
                    expect_near(v_actual.linear[i], v_expected.linear()[i], 1e-8,
                        label + " mimic FV linear differs from Pinocchio");
                    expect_near(a_actual.angular[i], a_expected.angular()[i], 1e-6,
                        label + " mimic FA angular differs from Pinocchio");
                    expect_near(a_actual.linear[i], a_expected.linear()[i], 1e-6,
                        label + " mimic FA linear differs from Pinocchio");
                }
            }

            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                const int vi = model.v_index()[joint.body];
                if (vi < 0) {
                    continue;
                }
                const int dimension = model.joint_models()[joint.body].nv();
                for (int c = 0; c < dimension; ++c) {
                    expect_near(tau[static_cast<std::size_t>(vi + c)],
                        pin_tau[pin_model.idx_vs[joint.pin_joint] + c], 2e-6,
                        label + " mimic RNEA differs from Pinocchio");
                }
            }

            articulus::crba(model, workspace, q.data(), M.data());
            Eigen::MatrixXd pin_M = pinocchio::crba(pin_model, pin_data, pin_q);
            pin_M.triangularView<Eigen::StrictlyLower>()
                = pin_M.transpose().triangularView<Eigen::StrictlyLower>();
            for (const JointMap& row : mapping) {
                const int vr = model.v_index()[row.body];
                if (vr < 0) {
                    continue;
                }
                const int nr = model.joint_models()[row.body].nv();
                for (const JointMap& column : mapping) {
                    const int vc = model.v_index()[column.body];
                    if (vc < 0) {
                        continue;
                    }
                    const int nc = model.joint_models()[column.body].nv();
                    for (int r = 0; r < nr; ++r) {
                        for (int c = 0; c < nc; ++c) {
                            expect_near(M[static_cast<std::size_t>((vr + r) * nv + (vc + c))],
                                pin_M(pin_model.idx_vs[row.pin_joint] + r,
                                    pin_model.idx_vs[column.pin_joint] + c),
                                2e-6, label + " mimic CRBA differs from Pinocchio");
                        }
                    }
                }
            }

            // ABA is intentionally not compared here: Pinocchio's ABA (Articulated Body
            // Algorithm) does not support mimic joints. `JointModelMimicTpl::calc_aba`
            // (pinocchio/src/multibody/joint/joint-mimic.hxx) is an unimplemented stub that
            // silently skips the mimic joint's contribution to the recursion instead of computing
            // it correctly; the `assert(false)` that is meant to flag this is compiled out in a
            // Release/NDEBUG build, which is how this repository (and Pinocchio's own default
            // build type) builds, so nothing raises at runtime either. Confirmed empirically on a
            // small hand-built mimic chain: Pinocchio's ABA output does not round-trip through
            // RNEA back to the applied torque on the mimic-coupled coordinate, while Articulus's
            // ABA does. RNEA and CRBA above, which Pinocchio does support for mimic joints, cover
            // the corresponding correctness check instead.
        }
    }

} // namespace articulus_test::pinocchio_mimic
