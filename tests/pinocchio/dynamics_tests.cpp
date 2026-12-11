#include "../support/pinocchio_go2.hpp"
#include "../support/pinocchio_manifold_joints.hpp"
#include "../support/pinocchio_random_chain.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/regressor.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <string>

#include <random>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_dynamics
{
    void test_random_scalar_chain_dynamics()
    {
        using T = double;
        std::mt19937_64 generator(0x4c9f8d21ULL);
        const pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const articulus::Model<T>& articulus_model = chain.model;
        const pinocchio::Model& pinocchio_model = chain.pin_model;

        expect(articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "random scalar model dimensions differ from Pinocchio");
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
        std::vector<T> q(articulus_model.nq());
        std::vector<T> v(articulus_model.nv());
        std::vector<T> a(articulus_model.nv());
        std::vector<T> tau(articulus_model.nv());
        std::vector<T> aba_a(articulus_model.nv());

        for (int iteration = 0; iteration < 64; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(), tau.data());

            Eigen::VectorXd pin_q(articulus_model.nq());
            Eigen::VectorXd pin_v(articulus_model.nv());
            Eigen::VectorXd pin_a(articulus_model.nv());
            for (int i = 0; i < articulus_model.nq(); ++i) {
                pin_q[i] = q[i];
                pin_v[i] = v[i];
                pin_a[i] = a[i];
            }

            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);
            for (int i = 0; i < articulus_model.nv(); ++i) {
                expect_near(tau[i], pin_tau[i], 3e-9, "random scalar RNEA differs from Pinocchio");
            }

            const Eigen::VectorXd pin_aba_a
                = pinocchio::aba(pinocchio_model, data, pin_q, pin_v, pin_tau);
            articulus::aba(
                articulus_model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(
                    aba_a[coordinate], pin_aba_a[coordinate], 3e-9, "ABA differs from Pinocchio");
            }
        }
    }

    // Go2 RNEA and ABA against Pinocchio, without and with external forces on the actuated links.
    void test_go2_dynamics()
    {
        using T = double;
        const pinocchio_go2::Models models = pinocchio_go2::load_models();
        const auto& articulus_model = models.model;
        const auto& pinocchio_model = models.pin_model;
        pinocchio::Data pinocchio_data(pinocchio_model);
        articulus::Workspace<T> workspace(articulus_model);
        std::vector<T> tau(articulus_model.nv());
        std::vector<T> aba_a(articulus_model.nv());
        std::vector<T> external_tau(articulus_model.nv());
        const std::vector<pinocchio_go2::State> states = pinocchio_go2::make_states(models);
        for (int iteration = 0; iteration < static_cast<int>(states.size()); ++iteration) {
            const pinocchio_go2::State& state = states[static_cast<std::size_t>(iteration)];
            const auto& q = state.q;
            const auto& v = state.v;
            const auto& a = state.a;
            std::vector<articulus::SpatialForce<T>> external_forces(articulus_model.num_bodies());
            std::vector<pinocchio::Force> pin_external(
                static_cast<std::size_t>(pinocchio_model.njoints), pinocchio::Force::Zero());
            for (std::size_t i = 0; i < articulus_test::go2_actuated_links.size(); ++i) {
                const char* link = articulus_test::go2_actuated_links[i];
                const int body = articulus_model.body_index(link);
                const pinocchio::JointIndex pin_joint
                    = pinocchio_model.getJointId(std::string(link) + "_joint");
                const articulus::SpatialForce<T> force {
                    { 0.002 * static_cast<T>(i) * (iteration + 1), -0.01 * state.q_values[i % 12],
                        0.015 * v[i % v.size()] },
                    { -0.02 * a[i % 12], 0.01 * static_cast<T>(iteration),
                        0.005 * static_cast<T>(i) },
                };
                external_forces[body] = force;
                pin_external[pin_joint] = pinocchio::Force(pinocchio_chain::to_eigen(force.force),
                    pinocchio_chain::to_eigen(force.torque));
            }

            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(), tau.data());
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pinocchio_model, pinocchio_data, pinocchio_go2::map(state.pin_q),
                    pinocchio_go2::map(state.pin_v), pinocchio_go2::map(state.pin_a));
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(
                    tau[coordinate], pin_tau[coordinate], 5e-9, "Go2 RNEA differs from Pinocchio");
            }
            const Eigen::VectorXd pin_aba_a = pinocchio::aba(pinocchio_model, pinocchio_data,
                pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v), pin_tau);
            articulus::aba(
                articulus_model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(aba_a[coordinate], pin_aba_a[coordinate], 5e-8,
                    "Go2 ABA differs from Pinocchio");
            }

            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(),
                external_forces.data(), external_tau.data());
            const Eigen::VectorXd pin_external_tau_vector
                = pinocchio::rnea(pinocchio_model, pinocchio_data, pinocchio_go2::map(state.pin_q),
                    pinocchio_go2::map(state.pin_v), pinocchio_go2::map(state.pin_a), pin_external);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(external_tau[coordinate], pin_external_tau_vector[coordinate], 5e-9,
                    "Go2 external-force RNEA differs from Pinocchio");
            }
            const Eigen::VectorXd pin_external_a
                = pinocchio::aba(pinocchio_model, pinocchio_data, pinocchio_go2::map(state.pin_q),
                    pinocchio_go2::map(state.pin_v), pin_external_tau_vector, pin_external);
            articulus::aba(articulus_model, workspace, q.data(), v.data(), external_tau.data(),
                external_forces.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(aba_a[coordinate], pin_external_a[coordinate], 5e-8,
                    "Go2 external-force ABA differs from Pinocchio");
            }
        }
    }

    // RNEA, and ABA on its torques, on the spherical/free model.
    void test_manifold_joints_dynamics()
    {
        using T = double;
        const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
        const auto& articulus_model = c.model;
        const auto& pinocchio_model = c.pin_model;
        const T* q = c.q.data();
        const T* v = c.v.data();
        const T* a = c.a.data();
        const auto& pin_q = c.pin_q;
        const auto& pin_v = c.pin_v;
        const auto& pin_a = c.pin_a;
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
        const auto articulus_v_from_pinocchio = pinocchio_manifold::v_from_pinocchio;
        T articulus_tau[9] { };
        articulus::rnea(articulus_model, workspace, q, v, a, articulus_tau);
        const Eigen::VectorXd pin_tau = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);

        for (int i = 0; i < 3; ++i) {
            expect_near(
                articulus_tau[i], pin_tau[i], 1e-9, "spherical RNEA differs from Pinocchio");
        }
        for (int i = 0; i < 6; ++i) {
            const int articulus_index = i + 3;
            expect_near(articulus_tau[articulus_index], i < 3 ? pin_tau[i + 6] : pin_tau[i], 1e-9,
                "free-joint RNEA differs from Pinocchio");
        }

        std::array<T, 9> aba_accelerations { };
        articulus::aba(articulus_model, workspace, q, v, articulus_tau, aba_accelerations.data());
        const Eigen::VectorXd pin_aba_accelerations
            = pinocchio::aba(pinocchio_model, data, pin_q, pin_v, pin_tau);
        const auto articulus_aba_accelerations = articulus_v_from_pinocchio(pin_aba_accelerations);
        for (int coordinate = 0; coordinate < 9; ++coordinate) {
            expect_near(aba_accelerations[coordinate], articulus_aba_accelerations[coordinate],
                1e-10, "manifold ABA differs from Pinocchio");
        }
    }

    void test_joint_torque_regressor_pinocchio()
    {
        using T = double;
        // 1. Random scalar chain (fixed base: body 0 is root, bodies 1..nb-1 match Pinocchio
        //    joints 1..njoints-1).
        {
            std::mt19937_64 generator(0x9a3c2f17ULL);
            const pinocchio_chain::RandomChain chain
                = pinocchio_chain::make_random_chain(generator);
            const articulus::Model<T>& model = chain.model;
            const pinocchio::Model& pin_model = chain.pin_model;
            articulus::Workspace<T> workspace(model);
            pinocchio::Data data(pin_model);
            const int nv = model.nv();
            const int nb = model.num_bodies();
            expect(nb == pin_model.njoints, "body count matches Pinocchio njoints");
            std::vector<T> q(model.nq()), v(nv), a(nv);
            std::vector<T> Y(static_cast<std::size_t>(nv) * nb * 10, 123.0);

            for (int iteration = 0; iteration < 16; ++iteration) {
                pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
                articulus::joint_torque_regressor(
                    model, workspace, q.data(), v.data(), a.data(), Y.data());
                Eigen::VectorXd pin_q(model.nq()), pin_v(nv), pin_a(nv);
                for (int i = 0; i < model.nq(); ++i)
                    pin_q[i] = q[i];
                for (int i = 0; i < nv; ++i) {
                    pin_v[i] = v[i];
                    pin_a[i] = a[i];
                }
                const Eigen::MatrixXd pin_Y
                    = pinocchio::computeJointTorqueRegressor(pin_model, data, pin_q, pin_v, pin_a);
                for (int r = 0; r < nv; ++r) {
                    for (int p = 0; p < 10; ++p) {
                        expect_near(Y[static_cast<std::size_t>(r) * nb * 10 + p], 0.0, 1e-15,
                            "fixed root regressor block is zero");
                    }
                    for (int b = 1; b < nb; ++b) {
                        for (int p = 0; p < 10; ++p) {
                            expect_near(Y[static_cast<std::size_t>(r) * nb * 10 + b * 10 + p],
                                pin_Y(r, (b - 1) * 10 + p), 1e-9,
                                "random chain joint_torque_regressor differs from Pinocchio");
                        }
                    }
                }
            }
        }

        // 2. Spherical + Free manifold model (checks row mapping for angular-first vs linear-first
        //    free joint AND body-local 10-param convention).
        {
            const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
            const auto& model = c.model;
            const auto& pin_model = c.pin_model;
            const int nv = model.nv();
            const int nb = model.num_bodies();
            articulus::Workspace<T> workspace(model);
            pinocchio::Data data(pin_model);
            std::vector<T> Y(static_cast<std::size_t>(nv) * nb * 10, -42.0);
            articulus::joint_torque_regressor(
                model, workspace, c.q.data(), c.v.data(), c.a.data(), Y.data());
            const Eigen::MatrixXd pin_Y = pinocchio::computeJointTorqueRegressor(
                pin_model, data, c.pin_q, c.pin_v, c.pin_a);
            for (int b = 1; b < nb; ++b) {
                for (int p = 0; p < 10; ++p) {
                    for (int r = 0; r < 3; ++r) {
                        expect_near(Y[static_cast<std::size_t>(r) * nb * 10 + b * 10 + p],
                            pin_Y(r, (b - 1) * 10 + p), 1e-9,
                            "spherical joint_torque_regressor differs from Pinocchio");
                    }
                    for (int i = 0; i < 6; ++i) {
                        const int arti_r = i + 3;
                        const int pin_r = i < 3 ? i + 6 : i;
                        expect_near(Y[static_cast<std::size_t>(arti_r) * nb * 10 + b * 10 + p],
                            pin_Y(pin_r, (b - 1) * 10 + p), 1e-9,
                            "free joint_torque_regressor differs from Pinocchio");
                    }
                }
            }
        }

        // 3. Go2 quadruped (actuated links mapped by joint name).
        {
            const pinocchio_go2::Models models = pinocchio_go2::load_models();
            const auto& model = models.model;
            const auto& pin_model = models.pin_model;
            const int nv = model.nv();
            const int nb = model.num_bodies();
            articulus::Workspace<T> workspace(model);
            pinocchio::Data data(pin_model);
            const std::vector<pinocchio_go2::State> states = pinocchio_go2::make_states(models);
            std::vector<T> Y(static_cast<std::size_t>(nv) * nb * 10, 0.0);
            for (const auto& state : states) {
                articulus::joint_torque_regressor(
                    model, workspace, state.q.data(), state.v.data(), state.a.data(), Y.data());
                const Eigen::MatrixXd pin_Y = pinocchio::computeJointTorqueRegressor(pin_model,
                    data, pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v),
                    pinocchio_go2::map(state.pin_a));
                for (const char* link : articulus_test::go2_actuated_links) {
                    const int body = model.body_index(link);
                    const pinocchio::JointIndex pin_joint
                        = pin_model.getJointId(std::string(link) + "_joint");
                    for (int r = 0; r < nv; ++r) {
                        for (int p = 0; p < 10; ++p) {
                            expect_near(Y[static_cast<std::size_t>(r) * nb * 10 + body * 10 + p],
                                pin_Y(r, static_cast<Eigen::Index>(pin_joint - 1) * 10 + p), 1e-8,
                                "Go2 joint_torque_regressor differs from Pinocchio");
                        }
                    }
                }
            }
        }
    }

    TestCases cases()
    {
        return {
            { "random_scalar_chain_dynamics", [] { test_random_scalar_chain_dynamics(); } },
            { "go2_dynamics", [] { test_go2_dynamics(); } },
            { "manifold_joints_dynamics", [] { test_manifold_joints_dynamics(); } },
            { "joint_torque_regressor_pinocchio", [] { test_joint_torque_regressor_pinocchio(); } },
        };
    }

} // namespace articulus_test::pinocchio_dynamics
