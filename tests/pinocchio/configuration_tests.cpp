#include <articulus/articulus.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/go2_fixture.hpp"
#include "../support/pinocchio_go2.hpp"
#include "../support/pinocchio_manifold_joints.hpp"
#include "../support/pinocchio_random_chain.hpp"
#include "../support/test_runner.hpp"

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

    // Neutral, integrate, difference, interpolate and distance on the spherical/free model.
    void test_manifold_joints_configuration()
    {
        using T = double;
        const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
        const auto& articulus_model = c.model;
        const auto& pinocchio_model = c.pin_model;
        const T* q = c.q.data();
        const T* v = c.v.data();
        const auto& pin_q = c.pin_q;
        const auto& pin_v = c.pin_v;
        pinocchio::Data data(pinocchio_model);
        const auto articulus_q_from_pinocchio = pinocchio_manifold::q_from_pinocchio;
        const auto articulus_v_from_pinocchio = pinocchio_manifold::v_from_pinocchio;
        const Eigen::VectorXd pin_neutral = pinocchio::neutral(pinocchio_model);
        const auto articulus_neutral = articulus_q_from_pinocchio(pin_neutral);
        std::array<T, 11> neutral { };
        articulus::neutral(articulus_model, neutral.data());
        for (int coordinate = 0; coordinate < 11; ++coordinate) {
            expect_near(neutral[coordinate], articulus_neutral[coordinate], 1e-12,
                "manifold neutral configuration differs from Pinocchio");
        }

        constexpr T dt = 0.01;
        std::array<T, 11> integrated { };
        std::array<T, 11> midpoint { };
        std::array<T, 9> configuration_difference { };
        articulus::integrate(articulus_model, q, v, dt, integrated.data());
        const Eigen::VectorXd pin_integrated
            = pinocchio::integrate(pinocchio_model, pin_q, pin_v * dt);
        const auto articulus_integrated = articulus_q_from_pinocchio(pin_integrated);
        for (int coordinate = 0; coordinate < 11; ++coordinate) {
            expect_near(integrated[coordinate], articulus_integrated[coordinate], 1e-12,
                "manifold integration differs from Pinocchio");
        }
        articulus::difference(
            articulus_model, q, integrated.data(), configuration_difference.data());
        const Eigen::VectorXd pin_difference
            = pinocchio::difference(pinocchio_model, pin_q, pin_integrated);
        const auto articulus_difference = articulus_v_from_pinocchio(pin_difference);
        for (int coordinate = 0; coordinate < 9; ++coordinate) {
            expect_near(configuration_difference[coordinate], articulus_difference[coordinate],
                1e-12, "manifold difference differs from Pinocchio");
        }
        articulus::interpolate(articulus_model, q, integrated.data(), T(0.5), midpoint.data());
        const Eigen::VectorXd pin_midpoint
            = pinocchio::interpolate(pinocchio_model, pin_q, pin_integrated, 0.5);
        const auto articulus_midpoint = articulus_q_from_pinocchio(pin_midpoint);
        for (int coordinate = 0; coordinate < 11; ++coordinate) {
            expect_near(midpoint[coordinate], articulus_midpoint[coordinate], 1e-12,
                "manifold interpolation differs from Pinocchio");
        }
        expect_near(articulus::distance(articulus_model, q, integrated.data()),
            pinocchio::distance(pinocchio_model, pin_q, pin_integrated), 1e-12,
            "manifold distance differs from Pinocchio");
    }

    // Go2 dimensions against Pinocchio, the neutral (limit midpoint) and zero configurations, and
    // the validity of random configurations.
    void test_go2_model_and_sampling()
    {
        using T = double;
        const pinocchio_go2::Models models = pinocchio_go2::load_models();
        const auto& articulus_model = models.model;
        const auto& pinocchio_model = models.pin_model;
        expect(articulus_model.num_bodies() == 29, "Go2 Articulus body count");
        expect(articulus_model.nq() == 12 && articulus_model.nv() == 12
                && articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "Go2 model dimensions differ from Pinocchio");

        std::vector<T> random_q(articulus_model.nq());
        std::mt19937_64 generator(pinocchio_go2::seed);
        articulus::neutral(articulus_model, random_q.data());
        expect(articulus::is_configuration_valid(articulus_model, random_q.data()),
            "Go2 neutral configuration is invalid");
        for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
            const T lower = articulus_model.lower_q_limits()[coordinate];
            const T upper = articulus_model.upper_q_limits()[coordinate];
            expect_near(random_q[coordinate], lower * T(0.5) + upper * T(0.5), 1e-12,
                "Go2 neutral configuration is not at the limit midpoint");
        }
        articulus::zero(articulus_model, random_q.data());
        for (const T value : random_q) {
            expect_near(value, 0.0, 0.0, "Go2 zero configuration is not zero");
        }
        for (int iteration = 0; iteration < pinocchio_go2::sampled_configurations; ++iteration) {
            articulus::random_configuration(articulus_model, generator, random_q.data());
            expect(articulus::is_configuration_valid(articulus_model, random_q.data()),
                "Go2 random configuration is invalid");
        }
    }

    // integrate, difference, interpolate and distance on the Go2 states against Pinocchio.
    void test_go2_configuration_operations()
    {
        using T = double;
        const pinocchio_go2::Models models = pinocchio_go2::load_models();
        const auto& articulus_model = models.model;
        const auto& pinocchio_model = models.pin_model;
        std::vector<T> integrated_q(articulus_model.nq());
        std::vector<T> configuration_difference(articulus_model.nv());
        std::vector<T> midpoint_q(articulus_model.nq());
        for (const pinocchio_go2::State& state : pinocchio_go2::make_states(models)) {
            const T dt = 1e-3;
            articulus::integrate(
                articulus_model, state.q.data(), state.v.data(), dt, integrated_q.data());
            const Eigen::VectorXd pin_integrated_q = pinocchio::integrate(pinocchio_model,
                pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v) * dt);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(integrated_q[coordinate], pin_integrated_q[coordinate], 3e-12,
                    "Go2 configuration integration differs from Pinocchio");
            }
            articulus::difference(articulus_model, state.q.data(), integrated_q.data(),
                configuration_difference.data());
            const Eigen::VectorXd pin_configuration_difference = pinocchio::difference(
                pinocchio_model, pinocchio_go2::map(state.pin_q), pin_integrated_q);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(configuration_difference[coordinate],
                    pin_configuration_difference[coordinate], 3e-12,
                    "Go2 configuration difference differs from Pinocchio");
            }
            articulus::interpolate(
                articulus_model, state.q.data(), integrated_q.data(), T(0.25), midpoint_q.data());
            const Eigen::VectorXd pin_midpoint = pinocchio::interpolate(
                pinocchio_model, pinocchio_go2::map(state.pin_q), pin_integrated_q, 0.25);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(midpoint_q[coordinate], pin_midpoint[coordinate], 3e-12,
                    "Go2 configuration interpolation differs from Pinocchio");
            }
            expect_near(articulus::distance(articulus_model, state.q.data(), integrated_q.data()),
                pinocchio::distance(
                    pinocchio_model, pinocchio_go2::map(state.pin_q), pin_integrated_q),
                3e-12, "Go2 configuration distance differs from Pinocchio");
        }
    }

    TestCases cases()
    {
        return {
            { "random_scalar_chain_configuration",
                [] { test_random_scalar_chain_configuration(); } },
            { "go2_model_and_sampling", [] { test_go2_model_and_sampling(); } },
            { "go2_configuration_operations", [] { test_go2_configuration_operations(); } },
            { "manifold_joints_configuration", [] { test_manifold_joints_configuration(); } },
        };
    }

} // namespace articulus_test::pinocchio_configuration
