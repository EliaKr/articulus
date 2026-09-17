#include <articulus/articulus.hpp>

#include <Eigen/Core>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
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

namespace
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

    void expect(bool condition, const std::string& message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void expect_near(double actual, double expected, double tolerance, const std::string& message)
    {
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
            throw std::runtime_error(message);
        }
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

} // namespace

int main()
{
    try {
        for (const auto& asset : assets) {
            test_asset(asset);
            test_free_floating_asset(asset);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus robot asset Pinocchio tests passed\n";
    return EXIT_SUCCESS;
}
