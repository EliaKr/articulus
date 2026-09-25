#include "../support/pinocchio_random_chain.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/multibody.hpp>

#include <random>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::pinocchio_configuration
{
    void test_random_scalar_chain_configuration()
    {
        using T = double;
        std::mt19937_64 generator(0x4c9f8d21ULL);
        const pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const articulus::Model<T>& articulus_model = chain.model;
        const pinocchio::Model& pinocchio_model = chain.pin_model;

        expect(articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "random scalar model dimensions differ from Pinocchio");
        std::vector<T> q(articulus_model.nq());
        std::vector<T> v(articulus_model.nv());
        std::vector<T> a(articulus_model.nv());

        for (int iteration = 0; iteration < 64; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            Eigen::VectorXd pin_q(articulus_model.nq());
            Eigen::VectorXd pin_v(articulus_model.nv());
            for (int i = 0; i < articulus_model.nq(); ++i) {
                pin_q[i] = q[i];
                pin_v[i] = v[i];
            }

            const T dt = 0.01;
            std::vector<T> next_configuration(articulus_model.nq());
            std::vector<T> configuration_difference(articulus_model.nv());
            std::vector<T> midpoint_configuration(articulus_model.nq());
            articulus::integrate(
                articulus_model, q.data(), v.data(), dt, next_configuration.data());
            const Eigen::VectorXd pin_next
                = pinocchio::integrate(pinocchio_model, pin_q, pin_v * dt);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(next_configuration[coordinate], pin_next[coordinate], 3e-12,
                    "configuration integration differs from Pinocchio");
            }
            articulus::difference(articulus_model, q.data(), next_configuration.data(),
                configuration_difference.data());
            const Eigen::VectorXd pin_difference
                = pinocchio::difference(pinocchio_model, pin_q, pin_next);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(configuration_difference[coordinate], pin_difference[coordinate], 3e-12,
                    "configuration difference differs from Pinocchio");
            }
            articulus::interpolate(articulus_model, q.data(), next_configuration.data(), T(0.5),
                midpoint_configuration.data());
            const Eigen::VectorXd pin_midpoint
                = pinocchio::interpolate(pinocchio_model, pin_q, pin_next, 0.5);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(midpoint_configuration[coordinate], pin_midpoint[coordinate], 3e-12,
                    "configuration interpolation differs from Pinocchio");
            }
            expect_near(articulus::distance(articulus_model, q.data(), next_configuration.data()),
                pinocchio::distance(pinocchio_model, pin_q, pin_next), 3e-12,
                "configuration distance differs from Pinocchio");
        }
    }

    void run() { test_random_scalar_chain_configuration(); }

} // namespace articulus_test::pinocchio_configuration
