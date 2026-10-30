#include "../support/pinocchio_random_chain.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>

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

    TestCases cases()
    {
        return {
            { "random_scalar_chain_dynamics", [] { test_random_scalar_chain_dynamics(); } },
        };
    }

} // namespace articulus_test::pinocchio_dynamics
