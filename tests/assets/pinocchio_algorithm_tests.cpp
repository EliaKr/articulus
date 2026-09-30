#include <articulus/articulus.hpp>

#include <Eigen/Core>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/pinocchio_center_of_mass.hpp"

namespace articulus_test::assets_pinocchio
{
    struct UrdfAsset
    {
        const char* name;
        const char* relative_path;
    };

    constexpr std::array<UrdfAsset, 5> assets = {
        UrdfAsset { "a1", "a1/a1.urdf" },
        UrdfAsset { "g1", "g1/g1_23dof.urdf" },
        UrdfAsset { "go2", "go2/go2.urdf" },
        UrdfAsset { "panda", "panda/panda.urdf" },
        UrdfAsset { "talos", "talos/talos.urdf" },
    };

    std::string asset_path(const UrdfAsset& asset)
    {
        return std::string(ARTICULUS_ASSET_URDF_DIR) + "/" + asset.relative_path;
    }

    std::string read_file(const std::string& path)
    {
        std::ifstream stream(path);
        if (!stream) {
            throw std::runtime_error("could not open asset: " + path);
        }
        std::ostringstream contents;
        contents << stream.rdbuf();
        return contents.str();
    }

    void expect_pose_near(const articulus::SE3<double>& actual, const pinocchio::SE3& expected,
        double tolerance, const std::string& message)
    {
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                expect_near(actual.rotation.matrix()(row, column), expected.rotation()(row, column),
                    tolerance, message);
            }
            expect_near(actual.translation[row], expected.translation()[row], tolerance, message);
        }
    }

    struct JointMap
    {
        int body;
        pinocchio::JointIndex pin_joint;
    };

    void test_asset(const UrdfAsset& asset)
    {
        const std::string path = asset_path(asset);
        const std::string xml = read_file(path);
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = false;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        options.allow_mimic_joints = true;
        articulus::Model<double> model = articulus::urdf::load_file(path, options);

        pinocchio::Model pin_model;
        pinocchio::urdf::buildModelFromXML(xml, pin_model);
        model.set_gravity({ 0.0, 0.0, -9.81 });
        pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        expect(model.nq() == pin_model.nq && model.nv() == pin_model.nv,
            std::string(asset.name) + " dimensions differ");

        std::vector<JointMap> mapping;
        mapping.reserve(static_cast<std::size_t>(model.num_bodies()));
        for (int body = 1; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] < 0) {
                continue;
            }
            const std::string& name = model.joint_info()[body].name;
            const pinocchio::JointIndex pin_joint = pin_model.getJointId(name);
            expect(pin_joint != 0,
                std::string(asset.name) + " joint is missing in Pinocchio: " + name);
            mapping.push_back({ body, pin_joint });
        }

        articulus::Workspace<double> workspace(model);
        pinocchio::Data pin_data(pin_model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()));
        std::vector<double> a(static_cast<std::size_t>(model.nv()));
        std::vector<double> tau(static_cast<std::size_t>(model.nv()));
        std::vector<double> aba_a(static_cast<std::size_t>(model.nv()));
        std::vector<articulus::SE3<double>> poses(static_cast<std::size_t>(model.num_bodies()));
        Eigen::VectorXd pin_q(pin_model.nq);
        Eigen::VectorXd pin_v(pin_model.nv);
        Eigen::VectorXd pin_a(pin_model.nv);
        std::mt19937_64 generator(0x7d2b3e41ULL);
        std::uniform_real_distribution<double> tangent_distribution(-2.0, 2.0);

        for (int iteration = 0; iteration < 8; ++iteration) {
            if (iteration == 0) {
                articulus::neutral(model, q.data());
            } else {
                articulus::random_configuration(model, generator, q.data(), 0.75);
            }
            expect(articulus::is_configuration_valid(model, q.data()),
                std::string(asset.name) + " generated an invalid configuration");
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
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        pin_q[pin_model.idx_qs[joint.pin_joint] + coordinate] = q[qi + coordinate];
                    }
                }
                if (vi >= 0) {
                    const int dimension = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        pin_v[pin_model.idx_vs[joint.pin_joint] + coordinate] = v[vi + coordinate];
                        pin_a[pin_model.idx_vs[joint.pin_joint] + coordinate] = a[vi + coordinate];
                    }
                }
            }

            articulus::forward_kinematics(model, workspace, q.data(), poses.data());
            pinocchio::forwardKinematics(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                try {
                    expect_pose_near(poses[joint.body], pin_data.oMi[joint.pin_joint], 2e-9,
                        std::string(asset.name) + " FK differs from Pinocchio");
                } catch (const std::exception& error) {
                    const auto& actual = poses[joint.body];
                    const auto& expected = pin_data.oMi[joint.pin_joint];
                    throw std::runtime_error(std::string(asset.name) + " body "
                        + model.joint_info()[joint.body].name + ": " + error.what() + " actual t=["
                        + std::to_string(actual.translation.x) + ", "
                        + std::to_string(actual.translation.y) + ", "
                        + std::to_string(actual.translation.z) + "] expected t=["
                        + std::to_string(expected.translation()[0]) + ", "
                        + std::to_string(expected.translation()[1]) + ", "
                        + std::to_string(expected.translation()[2]) + "]");
                }
            }

            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                const int vi = model.v_index()[joint.body];
                if (vi >= 0) {
                    const int dimension = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        expect_near(tau[vi + coordinate],
                            pin_tau[pin_model.idx_vs[joint.pin_joint] + coordinate], 2e-7,
                            std::string(asset.name) + " RNEA differs from Pinocchio");
                    }
                }
            }

            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            const Eigen::VectorXd pin_aba_a
                = pinocchio::aba(pin_model, pin_data, pin_q, pin_v, pin_tau);
            for (const JointMap& joint : mapping) {
                const int vi = model.v_index()[joint.body];
                if (vi >= 0) {
                    const int dimension = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        expect_near(aba_a[vi + coordinate],
                            pin_aba_a[pin_model.idx_vs[joint.pin_joint] + coordinate], 2e-6,
                            std::string(asset.name) + " ABA differs from Pinocchio");
                    }
                }
            }
        }
    }

    void test_free_floating_asset(const UrdfAsset& asset)
    {
        const std::string path = asset_path(asset);
        const std::string xml = read_file(path);
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = false;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        options.allow_mimic_joints = true;
        options.free_floating_base = true;
        articulus::Model<double> model = articulus::urdf::load_file(path, options);

        pinocchio::Model pin_model;
        pinocchio::urdf::buildModelFromXML(
            xml, pinocchio::JointModelFreeFlyer(), pin_model, false, false);
        model.set_gravity({ 0.0, 0.0, -9.81 });
        pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        expect(model.nq() == pin_model.nq && model.nv() == pin_model.nv,
            std::string(asset.name) + " free-floating dimensions differ: Articulus ("
                + std::to_string(model.nq()) + ", " + std::to_string(model.nv())
                + ") vs Pinocchio (" + std::to_string(pin_model.nq) + ", "
                + std::to_string(pin_model.nv) + ")");
        expect(model.nq() >= 7 && model.nv() >= 6,
            std::string(asset.name) + " free-floating model has no base coordinates");

        struct JointMap
        {
            int body;
            pinocchio::JointIndex pin_joint;
        };
        std::vector<JointMap> mapping;
        mapping.reserve(static_cast<std::size_t>(model.num_bodies()));
        for (int body = 1; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] < 0) {
                continue;
            }
            const std::string& name = model.joint_info()[body].name;
            const pinocchio::JointIndex pin_joint = pin_model.getJointId(name);
            expect(pin_joint != 0,
                std::string(asset.name) + " free-floating joint is missing in Pinocchio: " + name);
            mapping.push_back({ body, pin_joint });
        }

        articulus::Workspace<double> workspace(model);
        pinocchio::Data pin_data(pin_model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()));
        std::vector<double> a(static_cast<std::size_t>(model.nv()));
        std::vector<double> tau(static_cast<std::size_t>(model.nv()));
        std::vector<double> aba_a(static_cast<std::size_t>(model.nv()));
        std::vector<articulus::SE3<double>> poses(static_cast<std::size_t>(model.num_bodies()));
        Eigen::VectorXd pin_q(pin_model.nq);
        Eigen::VectorXd pin_v(pin_model.nv);
        Eigen::VectorXd pin_a(pin_model.nv);
        std::mt19937_64 generator(0x3c4d5e6fULL);
        std::uniform_real_distribution<double> tangent_distribution(-0.4, 0.4);

        for (int iteration = 0; iteration < 4; ++iteration) {
            if (iteration == 0) {
                articulus::neutral(model, q.data());
            } else {
                articulus::random_configuration(model, generator, q.data(), 0.5);
            }
            expect(articulus::is_configuration_valid(model, q.data()),
                std::string(asset.name) + " free-floating configuration is invalid");
            for (double& value : v) {
                value = tangent_distribution(generator);
            }
            for (double& value : a) {
                value = tangent_distribution(generator);
            }

            pin_q.setZero();
            pin_v.setZero();
            pin_a.setZero();
            for (const JointMap& joint : mapping) {
                const int qi = model.q_index()[joint.body];
                const int vi = model.v_index()[joint.body];
                if (joint.body == 1 && model.joint_models()[joint.body].nv() == 6) {
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 0] = q[qi + 4];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 1] = q[qi + 5];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 2] = q[qi + 6];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 3] = q[qi + 1];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 4] = q[qi + 2];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 5] = q[qi + 3];
                    pin_q[pin_model.idx_qs[joint.pin_joint] + 6] = q[qi + 0];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 0] = v[vi + 3];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 1] = v[vi + 4];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 2] = v[vi + 5];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 3] = v[vi + 0];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 4] = v[vi + 1];
                    pin_v[pin_model.idx_vs[joint.pin_joint] + 5] = v[vi + 2];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 0] = a[vi + 3];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 1] = a[vi + 4];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 2] = a[vi + 5];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 3] = a[vi + 0];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 4] = a[vi + 1];
                    pin_a[pin_model.idx_vs[joint.pin_joint] + 5] = a[vi + 2];
                } else {
                    const int pin_qi = pin_model.idx_qs[joint.pin_joint];
                    const int pin_vi = pin_model.idx_vs[joint.pin_joint];
                    const int nq = model.joint_models()[joint.body].nq();
                    const int nv = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < nq; ++coordinate) {
                        pin_q[pin_qi + coordinate] = q[qi + coordinate];
                    }
                    for (int coordinate = 0; coordinate < nv; ++coordinate) {
                        pin_v[pin_vi + coordinate] = v[vi + coordinate];
                        pin_a[pin_vi + coordinate] = a[vi + coordinate];
                    }
                }
            }

            articulus::forward_kinematics(model, workspace, q.data(), poses.data());
            pinocchio::forwardKinematics(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                expect_pose_near(poses[joint.body], pin_data.oMi[joint.pin_joint], 3e-9,
                    std::string(asset.name) + " free-floating FK differs from Pinocchio");
            }

            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                const int vi = model.v_index()[joint.body];
                const int pin_vi = pin_model.idx_vs[joint.pin_joint];
                if (joint.body == 1 && model.joint_models()[joint.body].nv() == 6) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate) {
                        expect_near(tau[vi + coordinate], pin_tau[pin_vi + 3 + coordinate], 3e-7,
                            std::string(asset.name)
                                + " free-floating angular RNEA differs from Pinocchio");
                        expect_near(tau[vi + 3 + coordinate], pin_tau[pin_vi + coordinate], 3e-7,
                            std::string(asset.name)
                                + " free-floating linear RNEA differs from Pinocchio");
                    }
                } else {
                    const int nv = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < nv; ++coordinate) {
                        expect_near(tau[vi + coordinate], pin_tau[pin_vi + coordinate], 3e-7,
                            std::string(asset.name) + " free-floating RNEA differs from Pinocchio");
                    }
                }
            }

            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            const Eigen::VectorXd pin_aba_a
                = pinocchio::aba(pin_model, pin_data, pin_q, pin_v, pin_tau);
            for (const JointMap& joint : mapping) {
                const int vi = model.v_index()[joint.body];
                const int pin_vi = pin_model.idx_vs[joint.pin_joint];
                if (joint.body == 1 && model.joint_models()[joint.body].nv() == 6) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate) {
                        expect_near(aba_a[vi + coordinate], pin_aba_a[pin_vi + 3 + coordinate],
                            3e-6,
                            std::string(asset.name)
                                + " free-floating angular ABA differs from Pinocchio");
                        expect_near(aba_a[vi + 3 + coordinate], pin_aba_a[pin_vi + coordinate],
                            3e-6,
                            std::string(asset.name)
                                + " free-floating linear ABA differs from Pinocchio");
                    }
                } else {
                    const int nv = model.joint_models()[joint.body].nv();
                    for (int coordinate = 0; coordinate < nv; ++coordinate) {
                        expect_near(aba_a[vi + coordinate], pin_aba_a[pin_vi + coordinate], 3e-6,
                            std::string(asset.name) + " free-floating ABA differs from Pinocchio");
                    }
                }
            }
        }
    }

    int mimic_joints_compared = 0;

    // Calls `check(comparison, q, v, a, pin_q, pin_v, pin_a, label)` on random states of an
    // asset, with the mimic joints constrained in Articulus and (floating) a free-flyer base.
    // Pinocchio keeps mimic joints independent, so its state is the expanded one and its
    // matrices are folded onto the sources (Comparison::mimics). Fixed joints are merged: mass
    // welded to the fixed universe is not part of the moving robot in Pinocchio, while an
    // unmerged Articulus body keeps counting.
    template <class Check>
    void for_each_expanded_state(const UrdfAsset& asset, bool floating, Check check)
    {
        const std::string path = asset_path(asset);
        const std::string xml = read_file(path);
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        options.constrain_mimic_joints = true;
        options.free_floating_base = floating;
        const articulus::Model<double> model = articulus::urdf::load_file(path, options);
        pinocchio::Model pin_model;
        if (floating) {
            pinocchio::urdf::buildModelFromXML(
                xml, pinocchio::JointModelFreeFlyer(), pin_model, false, false);
        } else {
            pinocchio::urdf::buildModelFromXML(xml, pin_model);
        }
        const std::string label = std::string(asset.name) + (floating ? " floating" : " fixed");
        // Pinocchio keeps mimic joints as independent joints.
        expect(model.nq() + model.num_mimic_joints() == pin_model.nq
                && model.nv() + model.num_mimic_joints() == pin_model.nv,
            label + " dimensions");
        mimic_joints_compared += model.num_mimic_joints();

        pinocchio_com::Comparison comparison { model, pin_model, { }, { },
            std::vector<int>(static_cast<std::size_t>(model.nv())), { }, 1e-8 };
        std::vector<JointMap> mapping;
        std::vector<std::pair<pinocchio::JointIndex, articulus::MimicJoint<double>>> mimic_pins;
        for (int body = 1; body < model.num_bodies(); ++body) {
            const std::string& name = model.joint_info()[body].name;
            if (!pin_model.existJointName(name)) {
                continue;
            }
            const pinocchio::JointIndex joint = pin_model.getJointId(name);
            comparison.bodies.push_back({ body, joint });
            if (model.v_index()[body] < 0) {
                for (const auto& mimic : model.mimic_joints()) {
                    if (mimic.body == body) {
                        comparison.mimics.push_back({ static_cast<int>(pin_model.idx_vs[joint]),
                            model.v_index()[mimic.source_body], mimic.multiplier });
                        mimic_pins.push_back({ joint, mimic });
                    }
                }
            } else {
                mapping.push_back({ body, joint });
                const int vi = model.v_index()[body];
                const int dimension = model.joint_models()[body].nv();
                const bool base = floating && body == 1 && dimension == 6;
                for (int c = 0; c < dimension; ++c) {
                    const int offset = base ? (c < 3 ? c + 3 : c - 3) : c;
                    comparison.column_map[static_cast<std::size_t>(vi + c)]
                        = pin_model.idx_vs[joint] + offset;
                }
            }
        }

        std::mt19937_64 generator(0x1f83d9abULL);
        std::uniform_real_distribution<double> tangent(-1.0, 1.0);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()));
        std::vector<double> a(static_cast<std::size_t>(model.nv()));
        Eigen::VectorXd pin_q(pin_model.nq), pin_v(pin_model.nv), pin_a(pin_model.nv);
        for (int iteration = 0; iteration < 6; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 0.75);
            for (int i = 0; i < model.nv(); ++i) {
                v[static_cast<std::size_t>(i)] = tangent(generator);
                a[static_cast<std::size_t>(i)] = tangent(generator);
            }
            pin_q.setZero();
            pin_v.setZero();
            pin_a.setZero();
            for (const JointMap& joint : mapping) {
                const int qi = model.q_index()[joint.body];
                const int vi = model.v_index()[joint.body];
                const int pin_qi = pin_model.idx_qs[joint.pin_joint];
                const int nq = model.joint_models()[joint.body].nq();
                const int nv = model.joint_models()[joint.body].nv();
                if (floating && joint.body == 1 && nv == 6) {
                    // (w, x, y, z, t) -> (t, x, y, z, w) and (angular, linear) -> (linear,
                    // angular).
                    for (int c = 0; c < 3; ++c) {
                        pin_q[pin_qi + c] = q[static_cast<std::size_t>(qi + 4 + c)];
                        pin_q[pin_qi + 3 + c] = q[static_cast<std::size_t>(qi + 1 + c)];
                    }
                    pin_q[pin_qi + 6] = q[static_cast<std::size_t>(qi)];
                } else {
                    for (int c = 0; c < nq; ++c) {
                        pin_q[pin_qi + c] = q[static_cast<std::size_t>(qi + c)];
                    }
                }
                for (int c = 0; c < nv; ++c) {
                    const int other = comparison.column_map[static_cast<std::size_t>(vi + c)];
                    pin_v[other] = v[static_cast<std::size_t>(vi + c)];
                    pin_a[other] = a[static_cast<std::size_t>(vi + c)];
                }
            }
            // The independent-joint Pinocchio model sits at the expanded mimic state.
            for (const auto& [joint, mimic] : mimic_pins) {
                const int source_q = model.q_index()[mimic.source_body];
                const int source_v = model.v_index()[mimic.source_body];
                pin_q[pin_model.idx_qs[joint]]
                    = mimic.multiplier * q[static_cast<std::size_t>(source_q)] + mimic.offset;
                pin_v[pin_model.idx_vs[joint]]
                    = mimic.multiplier * v[static_cast<std::size_t>(source_v)];
                pin_a[pin_model.idx_vs[joint]]
                    = mimic.multiplier * a[static_cast<std::size_t>(source_v)];
            }
            check(
                comparison, q, v, a, pin_q, pin_v, pin_a, label + " " + std::to_string(iteration));
        }
    }

    void test_asset_center_of_mass(const UrdfAsset& asset, bool floating)
    {
        for_each_expanded_state(asset, floating,
            [](const pinocchio_com::Comparison& comparison, const std::vector<double>& q,
                const std::vector<double>& v, const std::vector<double>& a,
                const Eigen::VectorXd& pin_q, const Eigen::VectorXd& pin_v,
                const Eigen::VectorXd& pin_a, const std::string& label) {
                pinocchio_com::compare_center_of_mass(
                    comparison, q, v, a, pin_q, pin_v, pin_a, label);
            });
    }

    void test_asset_jacobian_derivatives(const UrdfAsset& asset, bool floating)
    {
        for_each_expanded_state(asset, floating,
            [](const pinocchio_com::Comparison& comparison, const std::vector<double>& q,
                const std::vector<double>& v, const std::vector<double>&,
                const Eigen::VectorXd& pin_q, const Eigen::VectorXd& pin_v, const Eigen::VectorXd&,
                const std::string& label) {
                pinocchio_com::compare_jacobian_derivatives(comparison, q, v, pin_q, pin_v, label);
            });
    }

    // Compares Articulus's constrained (DOF-folded) mimic joints against Pinocchio's own real
    // mimic-joint support: `pinocchio::buildMimicModel` actually folds the mimic joint's DOF
    // away, unlike Pinocchio's URDF parser (which, by default, keeps a `<mimic>`-tagged joint as
    // an ordinary independent coordinate -- see `test_asset` above). The two reduced models then
    // share the same (q, v, a) directly, with no state expansion or output folding needed, unlike
    // `for_each_expanded_state`. Covers FK, FV, FA, RNEA and CRBA; ABA is deliberately excluded,
    // see the comment at the end of the loop below.
    void test_asset_mimic_dynamics(const UrdfAsset& asset)
    {
        const std::string path = asset_path(asset);
        const std::string xml = read_file(path);
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        options.constrain_mimic_joints = true;
        articulus::Model<double> model = articulus::urdf::load_file(path, options);
        if (model.num_mimic_joints() == 0) {
            return;
        }

        pinocchio::Model pin_indep;
        pinocchio::urdf::buildModelFromXML(xml, pin_indep);

        std::vector<pinocchio::JointIndex> mimicked, mimicking;
        std::vector<double> scaling, offset;
        for (const auto& mimic : model.mimic_joints()) {
            mimicking.push_back(pin_indep.getJointId(model.joint_info()[mimic.body].name));
            mimicked.push_back(pin_indep.getJointId(model.joint_info()[mimic.source_body].name));
            scaling.push_back(mimic.multiplier);
            offset.push_back(mimic.offset);
        }

        pinocchio::Model pin_model;
        pinocchio::buildMimicModel(pin_indep, mimicked, mimicking, scaling, offset, pin_model);
        model.set_gravity({ 0.0, 0.0, -9.81 });
        pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        expect(model.nq() == pin_model.nq && model.nv() == pin_model.nv,
            std::string(asset.name) + " mimic dimensions differ");
        mimic_joints_compared += model.num_mimic_joints();

        std::vector<JointMap> mapping;
        mapping.reserve(static_cast<std::size_t>(model.num_bodies()));
        for (int body = 1; body < model.num_bodies(); ++body) {
            const std::string& name = model.joint_info()[body].name;
            if (!pin_model.existJointName(name)) {
                continue;
            }
            mapping.push_back({ body, pin_model.getJointId(name) });
        }

        articulus::Workspace<double> workspace(model);
        pinocchio::Data pin_data(pin_model);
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
        std::mt19937_64 generator(0x5a17b0feULL);
        std::uniform_real_distribution<double> tangent_distribution(-1.5, 1.5);

        for (int iteration = 0; iteration < 6; ++iteration) {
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
            // source). Both models are natively in the same reduced coordinates here, so unlike
            // `for_each_expanded_state` there is no state expansion or output folding to do.
            articulus::forward_kinematics(model, workspace, q.data(), poses.data());
            articulus::forward_velocities(model, workspace, q.data(), v.data(), velocities.data());
            articulus::forward_accelerations(
                model, workspace, q.data(), v.data(), a.data(), accelerations.data());
            pinocchio::forwardKinematics(pin_model, pin_data, pin_q, pin_v, pin_a);
            for (const JointMap& joint : mapping) {
                expect_pose_near(poses[static_cast<std::size_t>(joint.body)],
                    pin_data.oMi[joint.pin_joint], 2e-9,
                    std::string(asset.name) + " mimic FK differs from Pinocchio");
                const auto& v_actual = velocities[static_cast<std::size_t>(joint.body)];
                const auto& v_expected = pin_data.v[joint.pin_joint];
                const auto& a_actual = accelerations[static_cast<std::size_t>(joint.body)];
                const auto& a_expected = pin_data.a[joint.pin_joint];
                for (int i = 0; i < 3; ++i) {
                    expect_near(v_actual.angular[i], v_expected.angular()[i], 1e-8,
                        std::string(asset.name) + " mimic FV angular differs from Pinocchio");
                    expect_near(v_actual.linear[i], v_expected.linear()[i], 1e-8,
                        std::string(asset.name) + " mimic FV linear differs from Pinocchio");
                    expect_near(a_actual.angular[i], a_expected.angular()[i], 1e-6,
                        std::string(asset.name) + " mimic FA angular differs from Pinocchio");
                    expect_near(a_actual.linear[i], a_expected.linear()[i], 1e-6,
                        std::string(asset.name) + " mimic FA linear differs from Pinocchio");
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
                        std::string(asset.name) + " mimic RNEA differs from Pinocchio");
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
                                2e-6,
                                std::string(asset.name) + " mimic CRBA differs from Pinocchio");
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

    void run()
    {
        for (const auto& asset : assets) {
            test_asset(asset);
            test_free_floating_asset(asset);
            test_asset_center_of_mass(asset, false);
            test_asset_center_of_mass(asset, true);
            test_asset_jacobian_derivatives(asset, false);
            test_asset_jacobian_derivatives(asset, true);
            // Pinocchio's real (DOF-folding) mimic-joint support requires a mimicked joint's own
            // index to be lower than every joint that mimics it (`buildMimicModel` throws
            // "index_mimicking is greater than index_mimicked" otherwise). Talos's gripper
            // fingertip joints mimic a joint that Pinocchio ends up placing after them in the
            // model's joint order, so Pinocchio itself cannot build a real mimic model for talos
            // -- this is a Pinocchio limitation on this asset's topology, not an Articulus one.
            if (std::string(asset.name) != "talos") {
                test_asset_mimic_dynamics(asset);
            }
        }
        expect(mimic_joints_compared > 0, "no mimic joint was compared with Pinocchio");
    }

} // namespace articulus_test::assets_pinocchio
