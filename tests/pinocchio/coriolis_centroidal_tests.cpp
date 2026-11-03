#include "../support/pinocchio_center_of_mass.hpp"
#include "../support/pinocchio_manifold_joints.hpp"
#include "../support/pinocchio_random_chain.hpp"

#include "../support/go2_fixture.hpp"
#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/centroidal-derivatives.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/energy.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/multibody/joint.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_coriolis_centroidal
{

    using Matrix = Eigen::MatrixXd;

    namespace
    {

        Eigen::VectorXd to_vector(const std::vector<double>& values)
        {
            return Eigen::Map<const Eigen::VectorXd>(
                values.data(), static_cast<Eigen::Index>(values.size()));
        }

        // Pinocchio stores linear first; every 6-vector here is angular first.
        Eigen::VectorXd angular_first(const pinocchio::Force& force)
        {
            Eigen::VectorXd result(6);
            result << force.angular(), force.linear();
            return result;
        }

        Matrix angular_first(const Matrix& matrix)
        {
            Matrix result(6, matrix.cols());
            result.topRows<3>() = matrix.bottomRows<3>();
            result.bottomRows<3>() = matrix.topRows<3>();
            return result;
        }

        void expect_matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
            const std::string& message)
        {
            expect(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
                message + ": shapes differ");
            for (Eigen::Index row = 0; row < actual.rows(); ++row) {
                for (Eigen::Index column = 0; column < actual.cols(); ++column) {
                    expect_near(actual(row, column), expected(row, column), tolerance,
                        message + " (" + std::to_string(row) + ", " + std::to_string(column) + ")");
                }
            }
        }

        // `gear` maps the Articulus velocity to Pinocchio's: a permutation for a free joint, and
        // for a mimic joint, which Pinocchio keeps independent here, the multiplier in the source's
        // column. Pinocchio's state is the expanded one, and its matrices fold through `gear`.
        void compare(const articulus::Model<double>& model, const pinocchio::Model& pin_model,
            const Matrix& gear, const std::vector<double>& q, const std::vector<double>& v,
            const std::vector<double>& a, const Eigen::VectorXd& pin_q,
            const Eigen::VectorXd& pin_v, const Eigen::VectorXd& pin_a, double tolerance,
            const std::string& label)
        {
            const int nv = model.nv();
            const std::size_t n = static_cast<std::size_t>(nv);
            articulus::Workspace<double> workspace(model);
            articulus::JvpWorkspace<double> jvp(model);
            articulus::DerivativeWorkspace<double> derivatives(model);
            pinocchio::Data data(pin_model);

            std::vector<double> h(n);
            articulus::nonlinear_effects(model, workspace, q.data(), v.data(), h.data());
            expect_matrix_near(to_vector(h),
                gear.transpose() * pinocchio::nonLinearEffects(pin_model, data, pin_q, pin_v),
                tolerance, label + " nonlinear effects");

            std::vector<double> C(n * n);
            articulus::coriolis_matrix(model, workspace, derivatives, q.data(), v.data(), C.data());
            const Matrix pin_C = pinocchio::computeCoriolisMatrix(pin_model, data, pin_q, pin_v);
            const Matrix folded_C = gear.transpose() * pin_C * gear;
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    expect_near(C[static_cast<std::size_t>(row * nv + column)],
                        folded_C(row, column), tolerance, label + " Coriolis matrix");
                }
            }

            std::vector<double> momentum(6), rate(6);
            articulus::centroidal_momentum(model, workspace, q.data(), v.data(), momentum.data());
            expect_matrix_near(to_vector(momentum),
                angular_first(pinocchio::computeCentroidalMomentum(pin_model, data, pin_q, pin_v)),
                tolerance, label + " centroidal momentum");
            articulus::centroidal_momentum_time_variation(
                model, workspace, q.data(), v.data(), a.data(), momentum.data(), rate.data());
            const pinocchio::Force pin_rate = pinocchio::computeCentroidalMomentumTimeVariation(
                pin_model, data, pin_q, pin_v, pin_a);
            expect_matrix_near(to_vector(rate), angular_first(pin_rate), tolerance,
                label + " centroidal momentum time variation");
            expect_matrix_near(to_vector(momentum), angular_first(data.hg), tolerance,
                label + " centroidal momentum of the time variation");

            const auto as_map = [&](const std::vector<double>& values) {
                return Matrix(Eigen::Map<const Matrix>(values.data(), 6, nv));
            };
            std::vector<double> map(n * 6), map_rate(n * 6), inertia(36);
            articulus::centroidal_map(model, workspace, q.data(), map.data());
            expect_matrix_near(as_map(map),
                angular_first(Matrix(pinocchio::computeCentroidalMap(pin_model, data, pin_q)))
                    * gear,
                tolerance, label + " centroidal map");
            articulus::centroidal_map(
                model, workspace, q.data(), v.data(), map.data(), inertia.data(), momentum.data());
            pinocchio::ccrba(pin_model, data, pin_q, pin_v);
            expect_matrix_near(as_map(map), angular_first(Matrix(data.Ag)) * gear, tolerance,
                label + " ccrba map");
            expect_matrix_near(
                to_vector(momentum), angular_first(data.hg), tolerance, label + " ccrba momentum");
            Matrix pin_inertia = Matrix::Zero(6, 6);
            pin_inertia.topLeftCorner<3, 3>() = data.Ig.inertia().matrix();
            pin_inertia.bottomRightCorner<3, 3>().setIdentity();
            pin_inertia.bottomRightCorner<3, 3>() *= data.Ig.mass();
            expect_matrix_near(Eigen::Map<const Matrix>(inertia.data(), 6, 6), pin_inertia,
                tolerance, label + " ccrba inertia");

            articulus::centroidal_map_time_variation(
                model, workspace, q.data(), v.data(), map_rate.data());
            pinocchio::computeCentroidalMapTimeVariation(pin_model, data, pin_q, pin_v);
            expect_matrix_near(as_map(map_rate), angular_first(Matrix(data.dAg)) * gear, tolerance,
                label + " centroidal map time variation");
            articulus::centroidal_map_time_variation(model, workspace, q.data(), v.data(),
                map.data(), map_rate.data(), inertia.data(), momentum.data());
            pinocchio::dccrba(pin_model, data, pin_q, pin_v);
            expect_matrix_near(as_map(map), angular_first(Matrix(data.Ag)) * gear, tolerance,
                label + " dccrba map");
            expect_matrix_near(as_map(map_rate), angular_first(Matrix(data.dAg)) * gear, tolerance,
                label + " dccrba rate");

            std::vector<double> dh_dq(n * 6), dhdot_dq(n * 6), dhdot_dv(n * 6), dhdot_da(n * 6);
            articulus::centroidal_dynamics_derivatives(model, workspace, q.data(), v.data(),
                a.data(), dh_dq.data(), dhdot_dq.data(), dhdot_dv.data(), dhdot_da.data());
            Matrix pin_dh_dq(6, pin_model.nv), pin_dhdot_dq(6, pin_model.nv),
                pin_dhdot_dv(6, pin_model.nv), pin_dhdot_da(6, pin_model.nv);
            pinocchio::computeCentroidalDynamicsDerivatives(pin_model, data, pin_q, pin_v, pin_a,
                pin_dh_dq, pin_dhdot_dq, pin_dhdot_dv, pin_dhdot_da);
            expect_matrix_near(as_map(dhdot_dv), angular_first(pin_dhdot_dv) * gear, tolerance,
                label + " dhdot_dv");
            expect_matrix_near(as_map(dhdot_da), angular_first(pin_dhdot_da) * gear, tolerance,
                label + " dhdot_da");
            expect_matrix_near(
                as_map(dh_dq), angular_first(pin_dh_dq) * gear, tolerance, label + " dh_dq");
            expect_matrix_near(as_map(dhdot_dq), angular_first(pin_dhdot_dq) * gear, tolerance,
                label + " dhdot_dq");

            std::vector<double> g(n), dg(n);
            std::vector<double> dq(v);
            articulus::generalized_gravity_jvp(
                model, workspace, q.data(), dq.data(), g.data(), dg.data());
            expect_matrix_near(to_vector(g),
                gear.transpose() * pinocchio::computeGeneralizedGravity(pin_model, data, pin_q),
                tolerance, label + " generalized gravity");
            Matrix pin_dg = Matrix::Zero(pin_model.nv, pin_model.nv);
            pinocchio::computeGeneralizedGravityDerivatives(pin_model, data, pin_q, pin_dg);
            expect_matrix_near(to_vector(dg), gear.transpose() * pin_dg * gear * to_vector(dq),
                tolerance, label + " generalized gravity tangent");
            expect_near(articulus::potential_energy(model, workspace, q.data()),
                pinocchio::computePotentialEnergy(pin_model, data, pin_q), tolerance,
                label + " potential energy");
            expect_near(articulus::kinetic_energy(model, workspace, q.data(), v.data()),
                pinocchio::computeKineticEnergy(pin_model, data, pin_q, pin_v), tolerance,
                label + " kinetic energy");
        }

    } // namespace

    void test_random_chain()
    {
        std::mt19937_64 generator(0x7a1c55ULL);
        const pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const int nv = chain.model.nv();
        std::vector<double> q(static_cast<std::size_t>(chain.model.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
        for (int iteration = 0; iteration < 16; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            compare(chain.model, chain.pin_model, Matrix::Identity(nv, nv), q, v, a, to_vector(q),
                to_vector(v), to_vector(a), 2e-8, "random chain " + std::to_string(iteration));
        }
    }

    void test_go2()
    {
        std::ifstream stream(go2_urdf_path());
        std::ostringstream contents;
        contents << stream.rdbuf();
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        const articulus::Model<double> model = articulus::urdf::load_file(go2_urdf_path(), options);
        pinocchio::Model pin_model;
        pinocchio::urdf::buildModelFromXML(contents.str(), pin_model);
        const int nv = model.nv();
        std::mt19937_64 generator(0x3c6ef372ULL);
        std::uniform_real_distribution<double> u(-2.0, 2.0);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
        for (int iteration = 0; iteration < 8; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 0.75);
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = u(generator);
                a[static_cast<std::size_t>(i)] = u(generator);
            }
            compare(model, pin_model, Matrix::Identity(nv, nv), q, v, a, to_vector(q), to_vector(v),
                to_vector(a), 2e-8, "Go2 " + std::to_string(iteration));
        }
    }

    // A spherical joint carrying a free body, whose tangent Pinocchio orders linear first.
    void test_manifold_joints()
    {
        const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
        Matrix gear = Matrix::Zero(9, 9);
        gear.topLeftCorner<3, 3>().setIdentity();
        gear.block<3, 3>(3, 6).setIdentity();
        gear.block<3, 3>(6, 3).setIdentity();
        compare(c.model, c.pin_model, gear, std::vector<double>(c.q.begin(), c.q.end()),
            std::vector<double>(c.v.begin(), c.v.end()),
            std::vector<double>(c.a.begin(), c.a.end()), c.pin_q, c.pin_v, c.pin_a, 1e-9,
            "manifold joints");
    }

    // A mimic hip with a subtree below it. Pinocchio's Coriolis and centroidal algorithms do not
    // take its own mimic joint, so its model keeps the joint independent, at the expanded state.
    void test_mimic()
    {
        const double multiplier = 0.7;
        const double offset = 0.1;
        const auto link = [](double mass) {
            return articulus::SpatialInertia<double>::from_com(
                mass, { 0.02, -0.01, -0.05 }, articulus::Mat3<double>::identity() * 0.01);
        };
        const auto pin_link = [](double mass) {
            return pinocchio::Inertia(
                mass, Eigen::Vector3d(0.02, -0.01, -0.05), 0.01 * Eigen::Matrix3d::Identity());
        };
        const auto place = [](double x, double y, double z) {
            return articulus::SE3<double> { articulus::SO3<double>::identity(), { x, y, z } };
        };
        const auto pin_place = [](double x, double y, double z) {
            return pinocchio::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(x, y, z));
        };
        articulus::Model<double> model;
        pinocchio::Model pin_model;
        model.add_root();
        const articulus::Vec3<double> axis_z { 0, 0, 1 }, axis_y { 0, 1, 0 };
        const pinocchio::JointModelRevoluteUnaligned pin_z(Eigen::Vector3d::UnitZ());
        const pinocchio::JointModelRevoluteUnaligned pin_y(Eigen::Vector3d::UnitY());
        const auto add = [&](const char* name, int parent, pinocchio::JointIndex pin_parent,
                             const articulus::Vec3<double>& axis,
                             const pinocchio::JointModelRevoluteUnaligned& pin_axis, double x,
                             double y, double z, double mass) {
            const int body = model.add_body(name, parent,
                articulus::JointModel<double>::revolute(axis), place(x, y, z), link(mass));
            const pinocchio::JointIndex pin_joint
                = pin_model.addJoint(pin_parent, pin_axis, pin_place(x, y, z), name);
            pin_model.appendBodyToJoint(pin_joint, pin_link(mass));
            return std::pair<int, pinocchio::JointIndex> { body, pin_joint };
        };
        const auto [torso, pin_torso] = add("torso", 0, 0, axis_z, pin_z, 0, 0, 0, 8.0);
        const auto [left, pin_left]
            = add("left", torso, pin_torso, axis_y, pin_y, 0, 0.1, -0.4, 2.0);
        add("left_knee", left, pin_left, axis_y, pin_y, 0, 0, -0.35, 1.5);
        const int right
            = model.add_mimic_body("right", torso, articulus::JointModel<double>::revolute(axis_y),
                place(0, -0.1, -0.4), left, multiplier, offset, link(2.0));
        const pinocchio::JointIndex pin_right
            = pin_model.addJoint(pin_torso, pin_y, pin_place(0, -0.1, -0.4), "right");
        pin_model.appendBodyToJoint(pin_right, pin_link(2.0));
        add("right_knee", right, pin_right, axis_y, pin_y, 0, 0, -0.35, 1.5);

        // Coordinates: torso, left, left_knee, right_knee; Pinocchio adds right as the fourth.
        Matrix gear = Matrix::Zero(5, 4);
        gear(0, 0) = 1.0;
        gear(1, 1) = 1.0;
        gear(2, 2) = 1.0;
        gear(3, 1) = multiplier;
        gear(4, 3) = 1.0;

        std::mt19937_64 generator(0x1f83d9abULL);
        std::uniform_real_distribution<double> u(-1.5, 1.5);
        for (int iteration = 0; iteration < 8; ++iteration) {
            std::vector<double> q(4), v(4), a(4);
            for (int i = 0; i < 4; ++i) {
                q[static_cast<std::size_t>(i)] = u(generator);
                v[static_cast<std::size_t>(i)] = u(generator);
                a[static_cast<std::size_t>(i)] = u(generator);
            }
            Eigen::VectorXd pin_q(5);
            pin_q << q[0], q[1], q[2], multiplier * q[1] + offset, q[3];
            const Eigen::VectorXd pin_v = gear * to_vector(v);
            const Eigen::VectorXd pin_a = gear * to_vector(a);
            compare(model, pin_model, gear, q, v, a, pin_q, pin_v, pin_a, 1e-9,
                "mimic " + std::to_string(iteration));
        }
    }

    TestCases cases()
    {
        return {
            { "random_chain", [] { test_random_chain(); } },
            { "go2", [] { test_go2(); } },
            { "manifold_joints", [] { test_manifold_joints(); } },
            { "mimic", [] { test_mimic(); } },
        };
    }

} // namespace articulus_test::pinocchio_coriolis_centroidal
